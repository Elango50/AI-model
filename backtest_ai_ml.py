"""Leakage-aware walk-forward backtest for the Triple-Barrier AI/ML strategy.

The test trades are the event-triggered ORB/VWAP setups used to train the
Triple-Barrier model. Entry/exit model heads are trained only on prior sessions.
The separate ranker and MetaFilter are intentionally excluded: their saved
artifacts are not used, avoiding in-sample predictions in this backtest.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import DATA_DIR, load_universe
from core.cost_tax_gate import CostTaxGate, load_trading_config
from engines.decision_policy import decide_exit
from engines.triple_barrier_ml import (
    TB_FEATURES,
    _HAS_LGBM,
    _fit_logreg_np,
    _predict_logreg_np,
    _train_lgb_binary,
    _train_lgb_reg,
    build_triple_barrier_dataset,
)
from feeds.scrip_master import market_db_conn
from feeds.historical_loader import MARKET_DB_PATH


ENTRY_PROB_THRESHOLD = 0.52
EXPECTED_R_THRESHOLD = 0.05


def _load_ohlc(
    db_path: Path,
    symbols: list[str],
) -> dict[tuple[str, str], pd.DataFrame]:
    with market_db_conn(db_path, read_only=True) as con:
        bars = con.execute(
            """
            SELECT trade_date, candle_close_ist, symbol, open, high, low, close
            FROM bars_5m
            WHERE symbol IN (SELECT UNNEST(?))
            ORDER BY trade_date, symbol, candle_close_ist
            """,
            [symbols],
        ).df()
    if bars.empty:
        return {}
    bars["trade_date"] = bars["trade_date"].astype(str)
    bars["candle_close_ist"] = pd.to_datetime(bars["candle_close_ist"])
    return {
        (str(td), str(sym)): grp.reset_index(drop=True)
        for (td, sym), grp in bars.groupby(["trade_date", "symbol"], sort=True)
    }


def _walk_forward_predictions(
    dataset: pd.DataFrame,
    *,
    folds: int,
    min_train_sessions: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not _HAS_LGBM:
        raise RuntimeError("LightGBM is required for this walk-forward backtest.")
    dates = sorted(dataset["trade_date"].astype(str).unique().tolist())
    if folds < 1 or min_train_sessions < 8 or len(dates) <= min_train_sessions + 1:
        raise ValueError(
            f"Need more than {min_train_sessions} sessions and folds >= 1; found {len(dates)} sessions."
        )
    validation_dates = np.array_split(np.asarray(dates[min_train_sessions + 1 :]), folds)
    x_all = dataset[TB_FEATURES].to_numpy(dtype=np.float64)
    y_all = dataset["label_win"].to_numpy(dtype=np.float64)
    r_all = dataset["net_r"].to_numpy(dtype=np.float64)
    mfe_all = dataset["mfe_r"].to_numpy(dtype=np.float64)
    mae_all = dataset["mae_r"].to_numpy(dtype=np.float64)
    date_values = dataset["trade_date"].astype(str).to_numpy()
    scores: list[pd.DataFrame] = []
    fold_reports: list[dict[str, Any]] = []

    for fold_no, block in enumerate(validation_dates, start=1):
        if not len(block):
            continue
        val_start = dates.index(str(block[0]))
        train_dates = set(dates[: max(0, val_start - 1)])
        val_dates = set(str(value) for value in block)
        train_mask = np.isin(date_values, list(train_dates))
        val_mask = np.isin(date_values, list(val_dates))
        if train_mask.sum() < 200 or val_mask.sum() == 0:
            fold_reports.append(
                {
                    "fold": fold_no,
                    "status": "SKIPPED",
                    "reason": "Insufficient training examples or empty validation block",
                    "train_samples": int(train_mask.sum()),
                }
            )
            continue
        if len(np.unique(y_all[train_mask])) < 2:
            fold_reports.append(
                {
                    "fold": fold_no,
                    "status": "SKIPPED",
                    "reason": "Training block contains only one outcome class",
                    "train_samples": int(train_mask.sum()),
                }
            )
            continue

        x_train, x_val = x_all[train_mask], x_all[val_mask]
        y_train = y_all[train_mask]
        entry_model = _train_lgb_binary(x_train, y_train)
        p_lgb = entry_model.predict(x_val)
        lr_model = _fit_logreg_np(x_train, y_train, l2=15.0)
        p_lr = _predict_logreg_np(lr_model, x_val)
        er_model = _train_lgb_reg(x_train, r_all[train_mask], objective="huber")
        mfe50_model = _train_lgb_reg(
            x_train, mfe_all[train_mask], objective="quantile", alpha=0.50
        )
        mfe75_model = _train_lgb_reg(
            x_train, mfe_all[train_mask], objective="quantile", alpha=0.75
        )
        mae80_model = _train_lgb_reg(
            x_train, mae_all[train_mask], objective="quantile", alpha=0.80
        )

        val_rows = dataset.loc[val_mask].copy().reset_index(drop=True)
        val_rows["p_win"] = 0.65 * p_lgb + 0.35 * p_lr
        val_rows["expected_r"] = er_model.predict(x_val)
        val_rows["mfe50_pred"] = mfe50_model.predict(x_val)
        val_rows["mfe75_pred"] = mfe75_model.predict(x_val)
        val_rows["mae80_pred"] = mae80_model.predict(x_val)
        val_rows["validation_fold"] = fold_no
        scores.append(val_rows)
        fold_reports.append(
            {
                "fold": fold_no,
                "status": "OK",
                "train_from": min(train_dates),
                "train_to": max(train_dates),
                "validation_from": min(val_dates),
                "validation_to": max(val_dates),
                "train_samples": int(train_mask.sum()),
                "validation_samples": int(val_mask.sum()),
            }
        )

    if not scores:
        raise RuntimeError("No valid walk-forward folds were generated; add more historical sessions.")
    return pd.concat(scores, ignore_index=True), fold_reports


def _simulate_exit(
    candidate: dict[str, Any],
    bars: pd.DataFrame,
    gate: CostTaxGate,
    *,
    hard_flat_minute: int,
) -> dict[str, Any]:
    side = str(candidate["side"])
    sign = 1.0 if side == "BUY" else -1.0
    entry = float(candidate["entry"])
    qty = int(candidate["qty"])
    initial_sl = float(candidate["sl_price"])
    sl = initial_sl
    tp = float(candidate["tp_price"])
    sl_dist = float(candidate["sl_dist"])
    risk_inr = max(float(candidate["risk_inr"]), 1.0)
    start_i = int(candidate["entry_bar_index"])
    mfe50 = float(np.clip(candidate["mfe50_pred"], 0.8, 5.0))
    mfe75 = float(np.clip(candidate["mfe75_pred"], max(mfe50, 1.2), 5.5))
    mae80 = float(np.clip(candidate["mae80_pred"], 0.65, 1.6))
    ai_mae80 = float(np.clip(mae80, 0.85, 1.35))
    entry_ts = pd.Timestamp(candidate["ts"])
    max_r = 0.0
    trail_changes = 0
    exit_px: float | None = None
    exit_ts: pd.Timestamp | None = None
    exit_i = len(bars) - 1
    exit_reason = "SESSION_END"

    for i in range(start_i + 1, len(bars)):
        bar = bars.iloc[i]
        ts = pd.Timestamp(bar["candle_close_ist"])
        opn, high, low, close = (
            float(bar["open"]),
            float(bar["high"]),
            float(bar["low"]),
            float(bar["close"]),
        )
        minute_of_day = ts.hour * 60 + ts.minute

        if side == "BUY":
            hit_sl = low <= sl
            hit_tp = high >= tp
            stop_fill = min(opn, sl) if opn <= sl else sl
        else:
            hit_sl = high >= sl
            hit_tp = low <= tp
            stop_fill = max(opn, sl) if opn >= sl else sl

        if hit_sl:
            exit_px, exit_ts, exit_reason = stop_fill, ts, "STOP_LOSS"
            exit_i = i
            break
        if hit_tp:
            exit_px, exit_ts, exit_reason = tp, ts, "TARGET"
            exit_i = i
            break
        if minute_of_day >= hard_flat_minute:
            exit_px, exit_ts, exit_reason = close, ts, "HARD_FLAT"
            exit_i = i
            break

        pnl_now = gate.compute_round_trip(side, entry, close, qty, include_slippage=False)
        r_now = pnl_now.net_pre_tax_no_slip / risk_inr
        max_r = max(max_r, r_now)
        held_minutes = max(0.0, (ts - entry_ts).total_seconds() / 60.0)
        prior_swing = (
            float(bars.iloc[i - 1]["low"])
            if side == "BUY"
            else float(bars.iloc[i - 1]["high"])
        )
        exit_decision = decide_exit(
            side=side,
            entry=entry,
            ltp=close,
            sl=sl,
            tp=tp,
            r_multiple=r_now,
            held_minutes=held_minutes,
            mfe75_r=mfe75,
            mae80_r=ai_mae80,
            cost_breakeven=gate.cost_adjusted_breakeven(side, entry, qty),
            swing_stop=prior_swing,
        )
        if exit_decision.action == "EXIT_STAGNANT":
            exit_px, exit_ts, exit_reason = close, ts, "MODEL_STAGNATION"
            exit_i = i
            break
        if exit_decision.action.startswith("TIGHTEN_"):
            proposed = float(exit_decision.proposed_sl)
            tighter = (side == "BUY" and proposed > sl) or (side == "SELL" and proposed < sl)
            if tighter:
                sl = proposed
                trail_changes += 1

    if exit_px is None:
        last = bars.iloc[-1]
        exit_px = float(last["close"])
        exit_ts = pd.Timestamp(last["candle_close_ist"])

    result_with_slippage = gate.compute_round_trip(
        side, entry, float(exit_px), qty, include_slippage=True
    )
    result_without_slippage = gate.compute_round_trip(
        side, entry, float(exit_px), qty, include_slippage=False
    )
    return {
        "exit_price": round(float(exit_px), 2),
        "exit_ts": exit_ts,
        "exit_reason": exit_reason,
        "bars_held": int(max(0, exit_i - start_i)),
        "trail_changes": trail_changes,
        "net_pnl_inr": result_with_slippage.net_pre_tax_pnl,
        "ledger_net_pnl_inr": result_without_slippage.net_pre_tax_no_slip,
        "net_r": result_with_slippage.net_pre_tax_pnl / risk_inr,
    }


def _simulate_portfolio(
    scored: pd.DataFrame,
    bars_by_session: dict[tuple[str, str], pd.DataFrame],
    gate: CostTaxGate,
    cfg: dict[str, Any],
    *,
    p_threshold: float,
    er_threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    eligible = scored[
        (scored["p_win"] >= p_threshold)
        & (scored["expected_r"] >= er_threshold)
    ].copy()
    eligible = eligible.sort_values("ts")
    daily = cfg.get("discipline", {})
    max_trades = int(daily.get("max_trades_per_day", 2))
    daily_loss_lock = float(daily.get("daily_loss_lock_inr", -1500.0))
    cooldown = timedelta(minutes=float(daily.get("cooldown_minutes", 12)))
    hard_flat = str(cfg.get("session_ist", {}).get("hard_flat", "15:00"))
    hard_flat_minute = int(hard_flat[:2]) * 60 + int(hard_flat[3:5])

    trades: list[dict[str, Any]] = []
    grouped = eligible.groupby("ts", sort=True)
    active_until: pd.Timestamp | None = None
    cooldown_until: pd.Timestamp | None = None
    daily_trades: dict[str, int] = defaultdict(int)
    daily_pnl: dict[str, float] = defaultdict(float)
    for _, same_time in grouped:
        ts = pd.Timestamp(same_time.iloc[0]["ts"])
        trade_date = str(same_time.iloc[0]["trade_date"])
        if active_until is not None and ts <= active_until:
            continue
        if cooldown_until is not None and ts < cooldown_until:
            continue
        if daily_trades[trade_date] >= max_trades or daily_pnl[trade_date] <= daily_loss_lock:
            continue

        ordered = same_time.sort_values(["expected_r", "p_win"], ascending=False)
        selected: dict[str, Any] | None = None
        for row in ordered.to_dict(orient="records"):
            key = (str(row["trade_date"]), str(row["symbol"]))
            session_bars = bars_by_session.get(key)
            if session_bars is None or int(row["entry_bar_index"]) >= len(session_bars) - 1:
                continue
            selected = row
            break
        if selected is None:
            continue

        outcome = _simulate_exit(selected, bars_by_session[key], gate, hard_flat_minute=hard_flat_minute)
        record = {
            "trade_date": trade_date,
            "symbol": str(selected["symbol"]),
            "side": str(selected["side"]),
            "setup_code": float(selected["setup_code"]),
            "entry_ts": pd.Timestamp(selected["ts"]),
            "entry_price": round(float(selected["entry"]), 2),
            "qty": int(selected["qty"]),
            "risk_inr": round(float(selected["risk_inr"]), 2),
            "p_win": round(float(selected["p_win"]), 4),
            "expected_r_pred": round(float(selected["expected_r"]), 4),
            "mfe50_pred": round(float(selected["mfe50_pred"]), 4),
            "mfe75_pred": round(float(selected["mfe75_pred"]), 4),
            "mae80_pred": round(float(selected["mae80_pred"]), 4),
            "validation_fold": int(selected["validation_fold"]),
            **outcome,
        }
        trades.append(record)
        daily_trades[trade_date] += 1
        daily_pnl[trade_date] += float(outcome["ledger_net_pnl_inr"])
        active_until = pd.Timestamp(outcome["exit_ts"])
        cooldown_until = active_until + cooldown

    result = pd.DataFrame(trades)
    return result, _summarize_trades(result, int(len(scored)), int(len(eligible)))


def _summarize_trades(trades: pd.DataFrame, candidates: int, eligible: int) -> dict[str, Any]:
    if trades.empty:
        return {
            "oos_candidates": candidates,
            "model_eligible_signals": eligible,
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_inr": 0.0,
            "expectancy_r": 0.0,
            "total_net_pnl_inr": 0.0,
            "max_drawdown_inr": 0.0,
        }
    pnls = trades["net_pnl_inr"].to_numpy(dtype=float)
    rs = trades["net_r"].to_numpy(dtype=float)
    wins = float(pnls[pnls > 0].sum())
    losses = float(abs(pnls[pnls <= 0].sum()))
    equity = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    return {
        "oos_candidates": candidates,
        "model_eligible_signals": eligible,
        "trades": int(len(trades)),
        "win_rate_pct": round(float((pnls > 0).mean() * 100.0), 2),
        "profit_factor": round(wins / losses, 3) if losses > 0 else (99.0 if wins > 0 else 0.0),
        "expectancy_inr": round(float(np.mean(pnls)), 2),
        "expectancy_r": round(float(np.mean(rs)), 4),
        "total_net_pnl_inr": round(float(np.sum(pnls)), 2),
        "max_drawdown_inr": round(float(np.max(peak - equity)), 2),
        "avg_trail_updates": round(float(trades["trail_changes"].mean()), 2),
        "exit_reasons": {
            str(reason): int(count)
            for reason, count in trades["exit_reason"].value_counts().items()
        },
    }


def run_backtest(
    *,
    db_path: Path = MARKET_DB_PATH,
    symbols: list[str] | None = None,
    folds: int = 4,
    min_train_sessions: int = 40,
    p_threshold: float = ENTRY_PROB_THRESHOLD,
    er_threshold: float = EXPECTED_R_THRESHOLD,
) -> tuple[dict[str, Any], pd.DataFrame]:
    active_symbols = symbols or [item.symbol for item in load_universe()]
    cfg = load_trading_config()
    dataset = build_triple_barrier_dataset(
        db_path=db_path,
        cfg=cfg,
        symbols=active_symbols,
        event_only=True,
    )
    if dataset.empty:
        raise RuntimeError(f"No event setups found in {db_path}; backfill real 5-minute history first.")
    if len(dataset) < 400:
        raise RuntimeError(f"Only {len(dataset)} event setups found; at least 400 are required.")

    scored, fold_reports = _walk_forward_predictions(
        dataset,
        folds=folds,
        min_train_sessions=min_train_sessions,
    )
    bars_by_session = _load_ohlc(db_path, active_symbols)
    if not bars_by_session:
        raise RuntimeError(f"No 5-minute OHLC bars found in {db_path}.")
    gate = CostTaxGate(cfg)
    trades, metrics = _simulate_portfolio(
        scored,
        bars_by_session,
        gate,
        cfg,
        p_threshold=p_threshold,
        er_threshold=er_threshold,
    )
    report = {
        "strategy": "triple_barrier_ai_ml_walk_forward",
        "mode": "research_only",
        "live_equivalent": False,
        "scope": (
            "NIFTY 100 event-triggered ORB/VWAP candidates with walk-forward "
            "Triple-Barrier entry/exit heads, simulated one-position and daily risk limits. "
            "The separate ranker/MetaFilter, NIFTY 50 index regime, broker fills, and live latency are not simulated."
        ),
        "database": str(db_path.resolve()),
        "universe": active_symbols,
        "dataset_setups": int(len(dataset)),
        "dataset_sessions": int(dataset["trade_date"].nunique()),
        "feature_cols": TB_FEATURES,
        "entry_filter": {
            "p_win_min": p_threshold,
            "expected_r_min": er_threshold,
            "note": "Fixed before evaluation; no threshold tuning on OOS predictions.",
        },
        "folds": fold_reports,
        "portfolio": metrics,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return report, trades


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=MARKET_DB_PATH, help="DuckDB with real bars_5m history")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "backtests")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--min-train-sessions", type=int, default=40)
    parser.add_argument("--p-threshold", type=float, default=ENTRY_PROB_THRESHOLD)
    parser.add_argument("--er-threshold", type=float, default=EXPECTED_R_THRESHOLD)
    args = parser.parse_args()

    try:
        report, trades = run_backtest(
            db_path=args.db,
            folds=args.folds,
            min_train_sessions=args.min_train_sessions,
            p_threshold=args.p_threshold,
            er_threshold=args.er_threshold,
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"ai_ml_backtest_{run_id}.json"
    trades_path = args.output_dir / f"ai_ml_trades_{run_id}.csv"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    trades.to_csv(trades_path, index=False)
    print(json.dumps(report["portfolio"], indent=2))
    print(f"Report: {report_path}")
    print(f"Trades: {trades_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
