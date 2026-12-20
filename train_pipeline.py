"""End-to-End Local Model Training Pipeline (`train_pipeline.py`).

Runs strictly locally on CPU using verified online IST time:
1. Refreshes real 60d NSE 5m history + India VIX + Event-Reaction DNA (`data/market_data.duckdb`).
2. Refreshes 1y lagged daily regime context (`^NSEI`, `^INDIAVIX`, configured universe) + 60d 5m history (`data/cockpit.duckdb`).
3. Rebuilds the 08:30 AM Daily Bias & Stocks in Play sheet.
4. Trains walk-forward pure-NumPy MetaFilter (`models/meta_filter_latest.json`).
5. Trains 3-fold walk-forward native LightGBM Friction-Adjusted Ranker (`models/friction_lgbm.txt`).
6. Runs Phase 5 Multi-Regime Edge Lab Train/Holdout OOS sweep (`models/edge_lab_latest.json`).
7. Writes consolidated summary to `models/training_report_latest.json`.

Usage:
    D:\\AI-Model\\.venv\\Scripts\\python.exe train_pipeline.py [--skip-download]
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

from core import clock
from core.config import DATA_DIR, ROOT, load_settings, load_universe
from core.edge_lab import run_edge_lab
from core.ml_train import train_meta_filter
from core.storage import DuckStore
from engines.lgbm_ranker import train_friction_adjusted_ranker
from engines.triple_barrier_ml import train_triple_barrier_pipeline
from engines.premarket_bias import generate_premarket_bias
from feeds.backfill import backfill_yfinance_5m
from feeds.historical_loader import backfill_market_data
from feeds.regime_data import fetch_and_store_daily_context


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true", help="Reuse existing DuckDB bars and retrain immediately")
    args = ap.parse_args()

    t_start = time.perf_counter()
    assert clock.sync(), "Online IST clock unavailable — refusing to timestamp training run with local clock"
    now = clock.now_ist()
    print(f"=== TRAINING PIPELINE START ({now.strftime('%Y-%m-%d %H:%M:%S IST')}) ===", flush=True)

    settings = load_settings()
    universe = load_universe()
    symbols = [u.symbol for u in universe]
    store = DuckStore(DATA_DIR / "cockpit.duckdb")
    report: dict[str, Any] = {"ran_at_ist": now.isoformat()}

    try:
        if not args.skip_download:
            print("\n[1/7] Refreshing market_data.duckdb (5m candle-close IST + VIX + Earnings DNA)...", flush=True)
            report["market_data"] = backfill_market_data(symbols, period_5m="60d")
            print(f"      -> {report['market_data']}", flush=True)

            print("[2/7] Refreshing cockpit.duckdb 60d 5m + 1y lagged daily regime context...", flush=True)
            report["backfill_5m"] = backfill_yfinance_5m(store, symbols, period="60d").get("summary", {})
            report["daily_context"] = fetch_and_store_daily_context(store, symbols, period="1y")
            print(f"      -> 5m={report['backfill_5m']} | regime={report['daily_context'].get('latest_regime')}", flush=True)
        else:
            print("\n[1-2/7] Skipping download — reusing existing DuckDB bars.", flush=True)
            report["backfill_5m"] = store.bars_5m_summary()

        print("[3/7] Rebuilding 08:30 AM Pre-Market Bias & Stocks in Play...", flush=True)
        pb = generate_premarket_bias(symbols, top_n=12)
        report["premarket_count"] = pb["count"]
        print(f"      -> {pb['count']} stocks shortlisted", flush=True)

        print("[4/7] Training walk-forward MetaFilter (logreg vs gbstump)...", flush=True)
        mf = train_meta_filter(store, settings, universe)
        report["meta_filter"] = mf.get("metrics", {})
        if mf.get("ok"):
            mm = mf["metrics"]
            print(
                f"      -> Winner={mm['model_name']} | AUC={mm['oos_auc']} | "
                f"Unfilt PF={mm['unfiltered']['pf']} ({mm['unfiltered']['exp_r']:+.3f}R) | "
                f"Filt PF={mm['filtered']['pf']} ({mm['filtered']['exp_r']:+.3f}R, n={mm['filtered']['trades']})",
                flush=True,
            )

        print("[5/7] Training 3-fold walk-forward native LightGBM Friction-Adjusted Ranker (13 features)...", flush=True)
        rk = train_friction_adjusted_ranker(store, symbols=symbols)
        report["lgbm_ranker"] = {k: v for k, v in rk.items() if k != "params"}
        if rk.get("ok"):
            print(
                f"      -> Backend={rk['backend']} | Samples={rk['samples']} | OOF={rk['oof_samples']} | "
                f"Folds={rk['fold_aucs']} | AUC={rk['oos_auc']} | "
                f"All={rk['oos_all_avg_net_ret_pct']:+.4f}% | Top20%={rk['oos_top20_avg_net_ret_pct']:+.4f}% | "
                f"Top10%={rk['oos_top10_avg_net_ret_pct']:+.4f}%",
                flush=True,
            )
            if rk.get("feature_importance_pct"):
                top_f = list(rk["feature_importance_pct"].items())[:6]
                print("      -> Top gains: " + ", ".join(f"{k}={v}%" for k, v in top_f), flush=True)

        print("[6/7] Training dual-head triple-barrier entry and dynamic-exit model...", flush=True)
        tb = train_triple_barrier_pipeline(symbols=symbols)
        report["triple_barrier"] = tb
        print(
            f"      -> Status={tb.get('promotion_status', 'UNAVAILABLE')} | "
            f"Samples={tb.get('samples', 0)} | AUC={tb.get('oos_auc')} | "
            f"PF={tb.get('best_filtered_oos', {}).get('pf')} "
            f"ExpR={tb.get('best_filtered_oos', {}).get('exp_r')}",
            flush=True,
        )

        print("[7/7] Running Phase 5 Multi-Regime Edge Lab (60/40 Train/Holdout OOS)...", flush=True)
        el = run_edge_lab(store, settings, symbols=symbols)
        best = el["results"][0] if el.get("results") else {}
        report["edge_lab_best"] = {
            "preset_id": best.get("preset_id"),
            "train": best.get("train"),
            "oos": best.get("oos"),
            "verdict": best.get("verdict"),
        }
        print(
            f"      -> Best Train={best.get('preset_id')} | "
            f"OOS PF={best.get('oos', {}).get('pf')} | Exp={best.get('oos', {}).get('exp_r')}R | "
            f"Verdict={best.get('verdict')}",
            flush=True,
        )
    finally:
        store.close()

    elapsed = round(time.perf_counter() - t_start, 1)
    report["elapsed_sec"] = elapsed
    out_file = ROOT / "models" / "training_report_latest.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== TRAINING PIPELINE COMPLETE in {elapsed}s -> {out_file} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
