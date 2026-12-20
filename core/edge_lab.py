"""Phase 5 Multi-Regime Edge Lab: honest Train / Holdout OOS sweep over real DuckDB 5m bars.

Adds strictly lagged higher-timeframe daily context (`daily_context`: stock EMA20/50 trend,
Nifty 50 index EMA20 trend, India VIX, daily ATR%) plus orthogonal intraday hypotheses:
- HTF Daily Trend-Aligned ORB
- Nifty Index Trend-Aligned Breakouts
- Gap-and-Go Opening Drive
- Choppy-Regime VWAP Fade (mean reversion when market breadth is flat)
- Volatility-filtered (ATR% band) breakouts

Strict anti-overfitting discipline:
- Splits unique NSE trading dates chronologically: Train = first 60% | Holdout OOS = last 40%.
- Ranks strictly on Train expectancy (never peeking at Holdout).
- Next-bar open entry + slippage, conservative SL-first exit, 15:15 IST square-off,
  and full NSE MIS statutory charges (`core.risk.estimate_charges`).
- Promotion verdict PASS requires OOS: trades >= 25 AND PF > 1.05 AND exp_r > 0.0.
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import clock
from .config import AppSettings
from .indicators import enrich_bars, round_tick
from .risk import estimate_charges
from .storage import DuckStore


@dataclass
class EdgePreset:
    preset_id: str
    label: str
    setups: tuple[str, ...]
    market_direction_gate: bool
    breadth_long_min: float
    breadth_short_max: float
    min_rvol: float
    atr_stop_mult: float
    rr_target: float
    entry_start_min: int      # minutes after 09:15 IST
    entry_end_min: int        # minutes after 09:15 IST
    allow_short: bool = True
    be_at_1r: bool = False
    htf_stock_trend: bool = False     # Match daily close vs EMA20 (strictly prior day)
    htf_nifty_trend: bool = False     # Match ^NSEI close vs EMA20 (strictly prior day)
    min_daily_atr_pct: float = 0.0    # Skip dead low-volatility stocks/days
    max_vix: float = 99.0             # Skip extreme panic spikes
    fade_chop_only: bool = False      # Only VWAP fade when breadth is neutral (0.38..0.62)


PRESETS: list[EdgePreset] = [
    EdgePreset("BASE_ALL", "Baseline (All 3 setups)", ("ORB_BRK", "VWAP_PULLBACK", "MOMENTUM"), False, 0.50, 0.50, 1.15, 1.2, 1.8, 15, 330),
    EdgePreset("ORB_WIDE", "ORB + Breadth + 2.0ATR", ("ORB_BRK",), True, 0.55, 0.45, 1.25, 2.0, 2.2, 15, 255),
    EdgePreset("ORB_STRICT", "ORB Strict (RV>=2, 2.2ATR)", ("ORB_BRK",), True, 0.60, 0.40, 2.00, 2.2, 2.5, 15, 210),
    EdgePreset("ORB_SHORT_WEAK", "ORB Short-only (Br<=0.40)", ("ORB_BRK",), True, 1.01, 0.40, 1.50, 1.8, 2.2, 15, 210, True, False),
    # --- Phase 5 Higher-Timeframe & Regime-Gated Hypotheses ---
    EdgePreset("ORB_HTF_STOCK", "ORB + Stock Daily EMA20", ("ORB_BRK",), True, 0.55, 0.45, 1.35, 2.0, 2.2, 15, 240, True, False, True, False),
    EdgePreset("ORB_HTF_BOTH", "ORB + Stock & Nifty EMA20", ("ORB_BRK",), True, 0.55, 0.45, 1.35, 2.0, 2.4, 15, 240, True, False, True, True),
    EdgePreset("ORB_HTF_VOL", "ORB + HTF + ATR%>=1.8", ("ORB_BRK",), True, 0.55, 0.45, 1.40, 2.0, 2.4, 15, 240, True, False, True, False, 1.8),
    EdgePreset("ORB_HTF_SHORT", "ORB Short + HTF Downtrend", ("ORB_BRK",), True, 1.01, 0.45, 1.35, 2.0, 2.4, 15, 240, True, False, True, True),
    EdgePreset("ORB_HTF_HOLD", "ORB + HTF Hold->15:15", ("ORB_BRK",), True, 0.55, 0.45, 1.40, 2.0, 4.0, 15, 150, True, False, True, False),
    EdgePreset("ORB_VIX_CALM", "ORB + HTF + VIX<=16", ("ORB_BRK",), True, 0.55, 0.45, 1.35, 2.0, 2.2, 15, 240, True, False, True, False, 1.5, 16.0),
    EdgePreset("GAP_GO", "Gap-and-Go Opening Drive", ("GAP_GO",), True, 0.55, 0.45, 1.40, 1.8, 2.2, 15, 90, True, False, True, False),
    EdgePreset("GAP_GO_WIDE", "Gap-and-Go 2.2ATR Hold", ("GAP_GO",), True, 0.52, 0.48, 1.20, 2.2, 3.0, 15, 75, True, False, False, False),
    EdgePreset("VWAP_FADE_CHOP", "VWAP Fade (Choppy Br)", ("VWAP_FADE",), False, 0.50, 0.50, 1.20, 1.8, 1.6, 30, 270, True, False, False, False, 0.0, 99.0, True),
    EdgePreset("ORB_HYBRID_REG", "ORB(HTF) + Fade(Chop)", ("ORB_BRK", "VWAP_FADE"), True, 0.56, 0.44, 1.35, 2.0, 2.2, 15, 255, True, False, True, False, 0.0, 99.0, True),
]


def _precompute_sessions(
    df_all: pd.DataFrame,
    ctx_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[tuple[str, str, pd.DataFrame, float, float, dict[str, Any]]], dict[Any, float], list[str]]:
    df = df_all.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df["adv"] = (df["close"] >= df["prev_close"]).astype(float)
    breadth_map = df.groupby("ts")["adv"].mean().to_dict()
    dates = sorted(df["trade_date"].unique().tolist())

    sessions = []
    for (td, sym), grp in df.groupby(["trade_date", "symbol"], sort=True):
        grp = grp.sort_values("ts").reset_index(drop=True)
        if len(grp) < 12:
            continue
        enr = enrich_bars(grp, orb_bars=3)
        open_day = float(enr.iloc[0]["open"])
        prev_close = float(enr.iloc[0]["prev_close"]) or open_day
        ctx = ctx_map.get((td, sym), {})
        sessions.append((td, sym, enr, open_day, prev_close, ctx))
    return sessions, breadth_map, dates


def _metrics(r_vals: list[float], charges_r: list[float]) -> dict[str, Any]:
    n = len(r_vals)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "exp_r": 0.0, "total_r": 0.0, "max_dd_r": 0.0, "avg_cost_r": 0.0}
    arr = np.array(r_vals, dtype=float)
    wins = float(arr[arr > 0].sum())
    losses = float(abs(arr[arr <= 0].sum()))
    pf = round(wins / losses, 2) if losses > 0 else (9.99 if wins > 0 else 0.0)
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum))
    return {
        "trades": n,
        "win_rate": round(float((arr > 0).mean()) * 100.0, 1),
        "pf": pf,
        "exp_r": round(float(arr.mean()), 3),
        "total_r": round(float(arr.sum()), 2),
        "max_dd_r": round(max_dd, 2),
        "avg_cost_r": round(float(np.mean(charges_r)), 3) if charges_r else 0.0,
    }


def _eval_preset(
    preset: EdgePreset,
    sessions: list[tuple[str, str, pd.DataFrame, float, float, dict[str, Any]]],
    breadth_map: dict[Any, float],
    train_end: str,
    settings: AppSettings,
) -> dict[str, Any]:
    slip = settings.costs.slippage_bps_per_side * 1e-4
    risk_budget = settings.capital.initial_capital * (settings.capital.risk_per_trade_pct / 100.0)

    tr_r, tr_c = [], []
    oo_r, oo_c = [], []
    want_orb = "ORB_BRK" in preset.setups
    want_vwap = "VWAP_PULLBACK" in preset.setups
    want_mom = "MOMENTUM" in preset.setups
    want_gap = "GAP_GO" in preset.setups
    want_fade = "VWAP_FADE" in preset.setups

    for td, _sym, enr, open_day, prev_close, ctx in sessions:
        d_trend = int(ctx.get("trend", 0))
        n_trend = int(ctx.get("nifty_trend", 0))
        d_atr_pct = float(ctx.get("atr_pct", 2.0))
        vix = float(ctx.get("vix_close", 14.0)) if ctx.get("vix_close") is not None else 14.0

        if preset.min_daily_atr_pct > 0 and d_atr_pct < preset.min_daily_atr_pct:
            continue
        if vix > preset.max_vix:
            continue

        gap_pct = ((open_day - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
        closes = enr["close"].to_numpy(dtype=float)
        opens = enr["open"].to_numpy(dtype=float)
        highs = enr["high"].to_numpy(dtype=float)
        lows = enr["low"].to_numpy(dtype=float)
        vwaps = enr["vwap"].to_numpy(dtype=float)
        ema9s = enr["ema9"].to_numpy(dtype=float)
        ema21s = enr["ema21"].to_numpy(dtype=float)
        rsis = enr["rsi"].to_numpy(dtype=float)
        atrs = enr["atr"].to_numpy(dtype=float)
        rvols = enr["rvol"].to_numpy(dtype=float)
        orb_hs = enr["orb_high"].to_numpy(dtype=float)
        orb_ls = enr["orb_low"].to_numpy(dtype=float)
        ts_list = enr["ts"].tolist()

        n = len(closes)
        cooldown_until = -1
        is_train = td <= train_end

        def _htf_ok(s_dir: str) -> bool:
            if preset.htf_stock_trend:
                if s_dir == "BUY" and d_trend != 1:
                    return False
                if s_dir == "SELL" and d_trend != -1:
                    return False
            if preset.htf_nifty_trend:
                if s_dir == "BUY" and n_trend != 1:
                    return False
                if s_dir == "SELL" and n_trend != -1:
                    return False
            return True

        for i in range(4, n - 3):
            if i < cooldown_until:
                continue
            ts = ts_list[i]
            mins_open = (ts.hour * 60 + ts.minute) - (9 * 60 + 15)
            if mins_open < preset.entry_start_min or mins_open > preset.entry_end_min:
                continue

            rvol = rvols[i]
            c, pc = closes[i], closes[i - 1]
            vwap = vwaps[i]
            ema9, ema21 = ema9s[i], ema21s[i]
            rsi = rsis[i]
            atr = atrs[i]
            oh, ol = orb_hs[i], orb_ls[i]
            br = float(breadth_map.get(ts, 0.5))
            stop_dist = max(atr * preset.atr_stop_mult, c * 0.0028)

            side = ""
            sl = 0.0
            tp = 0.0

            # 1) ORB Breakout
            if want_orb and rvol >= preset.min_rvol:
                if c > oh and pc <= oh * 1.002 and c > vwap and ema9 > ema21 and _htf_ok("BUY"):
                    if not preset.market_direction_gate or br >= preset.breadth_long_min:
                        side, sl, tp = "BUY", round_tick(c - stop_dist), round_tick(c + stop_dist * preset.rr_target)
                elif preset.allow_short and c < ol and pc >= ol * 0.998 and c < vwap and ema9 < ema21 and _htf_ok("SELL"):
                    if not preset.market_direction_gate or br <= preset.breadth_short_max:
                        side, sl, tp = "SELL", round_tick(c + stop_dist), round_tick(c - stop_dist * preset.rr_target)

            # 2) Gap-and-Go Opening Drive
            if not side and want_gap and rvol >= preset.min_rvol:
                if gap_pct >= 0.45 and c > open_day and c > oh and c > vwap and _htf_ok("BUY"):
                    if not preset.market_direction_gate or br >= preset.breadth_long_min:
                        side, sl, tp = "BUY", round_tick(c - stop_dist), round_tick(c + stop_dist * preset.rr_target)
                elif preset.allow_short and gap_pct <= -0.45 and c < open_day and c < ol and c < vwap and _htf_ok("SELL"):
                    if not preset.market_direction_gate or br <= preset.breadth_short_max:
                        side, sl, tp = "SELL", round_tick(c + stop_dist), round_tick(c - stop_dist * preset.rr_target)

            # 3) Choppy-Regime VWAP Mean-Reversion Fade
            if not side and want_fade:
                in_chop = (0.38 <= br <= 0.62) if preset.fade_chop_only else True
                if in_chop and vwap > 0:
                    dist_pct = ((c - vwap) / vwap) * 100.0
                    # Stretched >= 0.9% away from VWAP with extreme RSI reverting back
                    if dist_pct <= -0.9 and rsi <= 30 and c > pc:
                        side, sl, tp = "BUY", round_tick(c - stop_dist), round_tick(min(vwap, c + stop_dist * preset.rr_target))
                    elif preset.allow_short and dist_pct >= 0.9 and rsi >= 70 and c < pc:
                        side, sl, tp = "SELL", round_tick(c + stop_dist), round_tick(max(vwap, c - stop_dist * preset.rr_target))

            # 4) Momentum Continuation
            if not side and want_mom and rvol >= max(1.2, preset.min_rvol):
                chg_pct = ((c - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
                if ema9 > ema21 and c > vwap and chg_pct >= 0.45 and 56 <= rsi <= 72 and c > highs[i - 1] and _htf_ok("BUY"):
                    if not preset.market_direction_gate or br >= preset.breadth_long_min:
                        side, sl, tp = "BUY", round_tick(c - stop_dist), round_tick(c + stop_dist * preset.rr_target)
                elif preset.allow_short and ema9 < ema21 and c < vwap and chg_pct <= -0.45 and 28 <= rsi <= 44 and c < lows[i - 1] and _htf_ok("SELL"):
                    if not preset.market_direction_gate or br <= preset.breadth_short_max:
                        side, sl, tp = "SELL", round_tick(c + stop_dist), round_tick(c - stop_dist * preset.rr_target)

            # 5) VWAP Pullback (baseline comparison)
            if not side and want_vwap and rvol >= max(1.0, preset.min_rvol - 0.1):
                near_l = abs(lows[i - 1] - vwaps[i - 1]) / max(vwap, 1.0) < 0.003
                near_h = abs(highs[i - 1] - vwaps[i - 1]) / max(vwap, 1.0) < 0.003
                if near_l and c > vwap and c > pc and ema9 > ema21 and 48 <= rsi <= 68:
                    sl = round_tick(min(lows[i - 1], c - stop_dist))
                    rd = max(c - sl, c * 0.0025)
                    side, tp = "BUY", round_tick(c + rd * preset.rr_target)
                elif preset.allow_short and near_h and c < vwap and c < pc and ema9 < ema21 and 32 <= rsi <= 52:
                    sl = round_tick(max(highs[i - 1], c + stop_dist))
                    rd = max(sl - c, c * 0.0025)
                    side, tp = "SELL", round_tick(c - rd * preset.rr_target)

            if not side:
                continue

            raw_entry = opens[i + 1]
            entry_px = raw_entry * (1.0 + slip) if side == "BUY" else raw_entry * (1.0 - slip)
            risk_ps = abs(entry_px - sl)
            if risk_ps <= 0 or (side == "BUY" and (entry_px <= sl or tp <= entry_px)) or (side == "SELL" and (entry_px >= sl or tp >= entry_px)):
                continue

            cur_sl = sl
            be_armed = False
            exit_px = closes[-1]
            for j in range(i + 1, n):
                bh, bl, bc = highs[j], lows[j], closes[j]
                b_ts = ts_list[j]
                if side == "BUY":
                    if bl <= cur_sl:
                        exit_px = cur_sl * (1.0 - slip)
                        break
                    if bh >= tp:
                        exit_px = tp * (1.0 - slip)
                        break
                    if preset.be_at_1r and not be_armed and bh >= entry_px + risk_ps:
                        cur_sl = round_tick(entry_px * 1.0005)
                        be_armed = True
                else:
                    if bh >= cur_sl:
                        exit_px = cur_sl * (1.0 + slip)
                        break
                    if bl <= tp:
                        exit_px = tp * (1.0 + slip)
                        break
                    if preset.be_at_1r and not be_armed and bl <= entry_px - risk_ps:
                        cur_sl = round_tick(entry_px * 0.9995)
                        be_armed = True
                if (b_ts.hour * 60 + b_ts.minute) >= (15 * 60 + 15):
                    exit_px = bc * (1.0 - slip if side == "BUY" else 1.0 + slip)
                    break

            qty = max(1, int(math.floor(risk_budget / risk_ps)))
            gross = (exit_px - entry_px) * qty if side == "BUY" else (entry_px - exit_px) * qty
            charges = estimate_charges(entry_px, exit_px, qty, settings.costs, side)
            risk_tot = risk_ps * qty
            net_r = (gross - charges) / risk_tot
            cost_r = charges / risk_tot

            if is_train:
                tr_r.append(net_r)
                tr_c.append(cost_r)
            else:
                oo_r.append(net_r)
                oo_c.append(cost_r)
            cooldown_until = i + 6

    train_m = _metrics(tr_r, tr_c)
    oos_m = _metrics(oo_r, oo_c)
    passed = oos_m["trades"] >= 25 and oos_m["pf"] > 1.05 and oos_m["exp_r"] > 0.0
    return {
        **asdict(preset),
        "setups": list(preset.setups),
        "train": train_m,
        "oos": oos_m,
        "verdict": "PASS" if passed else "FAIL",
    }


def run_edge_lab(
    store: DuckStore,
    settings: AppSettings,
    *,
    symbols: list[str] | None = None,
) -> dict[str, Any]:
    df_hist = store.load_bars_5m_hist()
    if symbols is not None:
        df_hist = df_hist[df_hist["symbol"].isin(symbols)]
    if df_hist.empty:
        return {"ok": False, "error": "No 5m historical data in DuckDB. Run Backfill 60d in ML tab first."}

    dc_df = store.load_daily_context()
    ctx_map: dict[tuple[str, str], dict[str, Any]] = {}
    if not dc_df.empty:
        for r in dc_df.to_dict(orient="records"):
            ctx_map[(r["trade_date"], r["symbol"])] = r

    sessions, breadth_map, dates = _precompute_sessions(df_hist, ctx_map)
    if len(dates) < 10:
        return {"ok": False, "error": f"Need at least 10 sessions for Train/OOS split (found {len(dates)})"}

    split_idx = max(5, int(len(dates) * 0.6))
    train_end = dates[split_idx - 1]
    oos_start = dates[split_idx]

    results = [_eval_preset(p, sessions, breadth_map, train_end, settings) for p in PRESETS]
    results.sort(key=lambda r: (r["train"]["trades"] >= 25, r["train"]["exp_r"], r["train"]["pf"]), reverse=True)

    best = results[0]
    now = clock.now_ist_or_none()
    run_id = f"EL{uuid.uuid4().hex[:8].upper()}"

    report = {
        "ok": True,
        "run_id": run_id,
        "ran_at_ist": now.isoformat() if now is not None else None,
        "sessions": len(dates),
        "daily_context_rows": len(ctx_map),
        "train_dates": f"{dates[0]}..{train_end}",
        "oos_dates": f"{oos_start}..{dates[-1]}",
        "best_preset": best["preset_id"],
        "best_verdict": best["verdict"],
        "results": results,
    }

    out_path: Path = settings.models_path / "edge_lab_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if now is not None:
        store.insert_edge_run(
            {
                "run_id": run_id,
                "ts": now.floor("us").to_pydatetime().replace(tzinfo=None),
                "sessions": len(dates),
                "train_dates": report["train_dates"],
                "oos_dates": report["oos_dates"],
                "best_preset": best["preset_id"],
                "best_oos_pf": best["oos"]["pf"],
                "best_oos_exp_r": best["oos"]["exp_r"],
                "verdict": best["verdict"],
                "report_json": json.dumps(report),
            }
        )
    return report
