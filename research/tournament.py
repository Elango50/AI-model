"""Strategy tournament: backtest every config, purged walk-forward, validate, write registry + report.

Run:  .venv\\Scripts\\python.exe -m research.tournament --refresh --years 10
"""
from __future__ import annotations

from core import clock

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .universe import swing_symbols
from .backtest import equity_stats, portfolio_series, simulate_symbol, trade_stats
from .costs import CostModel
from .data import BENCH_NAME, EXTRAS, load_daily, refresh_daily, refresh_extras
from .strategies import STRATEGIES, cfg_id, market_context, prepare
from .validation import GATE, bootstrap_mean_ci, deflated_sharpe, pbo_cscv, promotion_verdict, walk_forward

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "strategy_registry.json"
REPORT = ROOT / "reports" / "swing_tournament.md"


def run(years: int, refresh: bool, max_pos: int, notional: float) -> dict:
    uni = swing_symbols()
    if refresh:
        print("refreshing daily data:", refresh_daily(uni, years))
        print("refreshing global context:", refresh_extras(years))
    data = load_daily(uni)
    bench = data.get(BENCH_NAME)
    if bench is None:
        raise SystemExit("No NIFTY benchmark in store; run with --refresh")
    cal = bench.index
    ctx = market_context(data)
    skip = {BENCH_NAME, *EXTRAS}
    feats = {s: prepare(d, bench["close"], ctx) for s, d in data.items() if s not in skip and len(d) > 300}
    cost = CostModel.cnc(notional=notional)
    print(f"{len(feats)} symbols, {cal[0].date()}..{cal[-1].date()}, round-trip cost {cost.total_fraction()*100:.3f}%")

    cfg_trades: dict[str, pd.DataFrame] = {}
    cfg_daily: dict[str, pd.Series] = {}
    by_strategy: dict[str, list[str]] = {}
    for st in STRATEGIES:
        for p in st.grid:
            cid = cfg_id(st.name, p)
            rows: list[dict] = []
            for sym, f in feats.items():
                out = st.build(f, p, sym)
                e, x = out[0], out[1]
                lvl = out[2] if len(out) > 2 else None
                rows += simulate_symbol(sym, f, e, x, stop_atr=p["stop_atr"], rr=p.get("rr"), maxhold=p["maxhold"],
                                        cost=cost, level=lvl, buf_atr=p.get("buf_atr", 0.5),
                                        max_risk_atr=p.get("max_risk_atr"), fail_days=p.get("fail_days", 0),
                                        be_r=p.get("be_r", 0.0), trail_atr=p.get("trail_atr", 0.0))
            tdf = pd.DataFrame(rows)
            cfg_trades[cid] = tdf if not tdf.empty else pd.DataFrame(
                columns=["symbol", "entry_date", "exit_date", "net_ret", "stop_pct", "hold", "path"])
            cfg_daily[cid], _ = portfolio_series(tdf, cal, max_pos=max_pos)
            by_strategy.setdefault(st.name, []).append(cid)
        print(f"  {st.name}: {len(st.grid)} configs, {sum(len(cfg_trades[c]) for c in by_strategy[st.name])} trades")

    from . import trials as _trials
    own_trials = len(cfg_trades)
    _trials.register("swing_tournament", own_trials)
    n_trials = own_trials + _trials.others()   # cumulative: every study in the project counts toward multiple testing
    sharpes = np.array([equity_stats(s)["sharpe"] / np.sqrt(252) for s in cfg_daily.values()])
    sr_var = float(np.var(sharpes, ddof=1)) if len(sharpes) > 2 else 1e-4

    start, end = cal[0], cal[-1]
    results = {}
    for st in STRATEGIES:
        ids = by_strategy[st.name]
        oos, folds = walk_forward({c: cfg_trades[c] for c in ids}, start, end)
        if oos.empty:
            results[st.name] = {"verdict": "REJECTED", "fails": ["no walk-forward trades"], "folds": folds}
            continue
        daily, _ = portfolio_series(oos, cal, max_pos=max_pos)
        first = pd.Timestamp(folds[0]["test_from"])
        daily = daily[daily.index >= first]
        eq = equity_stats(daily)
        ts = trade_stats(oos)
        stress = trade_stats(oos, extra_cost=0.5 * cost.total_fraction())
        lo, hi = bootstrap_mean_ci(oos["net_ret"].to_numpy())
        pos_folds = [f for f in folds if f["oos_trades"] > 0]
        m = {
            "oos_trades": ts["trades"], "win_rate": ts["win_rate"], "exp_r": ts["exp_r"], "pf": ts["pf"],
            "avg_ret_pct": ts["avg_ret_pct"], "avg_hold_days": ts["avg_hold"],
            "sharpe": eq["sharpe"], "cagr": eq["cagr"], "max_dd": eq["max_dd"], "total_ret": eq["total_ret"],
            "dsr": deflated_sharpe(daily, n_trials, sr_var),
            "pbo": pbo_cscv(pd.DataFrame({c: cfg_daily[c] for c in ids})) if len(ids) >= 3 else None,
            "boot_p5_ret_pct": lo * 100, "boot_p95_ret_pct": hi * 100, "stress_exp_r": stress["exp_r"],
            "positive_fold_ratio": (sum(f["oos_avg_ret_pct"] > 0 for f in pos_folds) / len(pos_folds)) if pos_folds else 0.0,
        }
        verdict, fails = promotion_verdict(m)
        # params to use going forward: best config on ALL history to date (live use only if PROMOTED)
        best = max(ids, key=lambda c: (cfg_trades[c]["net_ret"].mean() if len(cfg_trades[c]) > 30 else -1))
        results[st.name] = {"verdict": verdict, "fails": fails, "metrics": m, "folds": folds,
                            "live_params": best, "description": st.description}
    bh = equity_stats(bench["close"].pct_change().fillna(0.0))
    reg = {"generated_at": clock.stamp(), "horizon": "swing",
           "data_range": [str(start.date()), str(end.date())], "symbols": len(feats),
           "round_trip_cost_pct": round(cost.total_fraction() * 100, 4), "gate": GATE,
           "n_trials": n_trials, "benchmark_buy_hold": bh,
           "caveats": ["Universe = CURRENT Nifty-100 constituents. Survivorship is large: the same momentum rule fell from 27% to 4.6% CAGR on point-in-time members (research/pit_momentum.py).",
                       f"n_trials is cumulative across the project ({own_trials} tournament configs + {n_trials - own_trials} from other studies).",
                       "Daily bars only; stops assumed to fill at stop price (gaps handled at open).",
                       "Long-only delivery; costs from research/costs.py - verify against your Kotak plan."],
           "strategies": results}
    REGISTRY.write_text(json.dumps(reg, indent=2, default=float), encoding="utf-8")
    write_report(reg)
    return reg


def write_report(reg: dict) -> None:
    L = [f"# Swing strategy tournament ({reg['generated_at']})", "",
         f"Data {reg['data_range'][0]} to {reg['data_range'][1]}, {reg['symbols']} symbols, "
         f"round-trip cost {reg['round_trip_cost_pct']}%, {reg['n_trials']} configs tested.",
         f"NIFTY buy&hold: CAGR {reg['benchmark_buy_hold']['cagr']:.1%}, Sharpe {reg['benchmark_buy_hold']['sharpe']:.2f}, "
         f"maxDD {reg['benchmark_buy_hold']['max_dd']:.0%}.", "",
         "| Strategy | Verdict | OOS trades | Exp R | PF | Win% | Sharpe | CAGR | MaxDD | DSR | PBO |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in reg["strategies"].items():
        m = r.get("metrics")
        if not m:
            L.append(f"| {n} | {r['verdict']} | - | - | - | - | - | - | - | - | - |")
            continue
        pbo = "n/a" if m["pbo"] is None else f"{m['pbo']:.2f}"
        L.append(f"| {n} | **{r['verdict']}** | {m['oos_trades']} | {m['exp_r']:.3f} | {m['pf']:.2f} | {m['win_rate']:.0f} | "
                 f"{m['sharpe']:.2f} | {m['cagr']:.1%} | {m['max_dd']:.0%} | {m['dsr']:.2f} | {pbo} |")
    L += ["", "## Rejection reasons"]
    for n, r in reg["strategies"].items():
        L.append(f"- **{n}**: " + ("; ".join(r["fails"]) if r["fails"] else "passed all gates"))
    L += ["", "## Caveats"] + [f"- {c}" for c in reg["caveats"]]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--max-pos", type=int, default=10)
    ap.add_argument("--notional", type=float, default=50_000.0)
    a = ap.parse_args()
    reg = run(a.years, a.refresh, a.max_pos, a.notional)
    print(REPORT.read_text(encoding="utf-8"))
