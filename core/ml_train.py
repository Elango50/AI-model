"""Phase 3 Walk-Forward ML Meta-Filter Trainer (pure NumPy + JSON).

Uses pure NumPy so it runs cleanly under strict Windows Application Control policies
with zero extra compiled extensions or pickle artifacts.

Leakage-free discipline:
1. Replays deterministic setups chronologically bar-by-bar across real 5m NSE sessions
   stored in DuckDB (`bars_5m_hist`).
2. Computes cross-sectional Nifty breadth strictly at timestamp `t` (no future bars).
3. Enters at the NEXT bar open (+ slippage) and simulates forward conservatively
   (if both SL and TP occur in the same bar, assumes SL hit first), closing by 15:15 IST.
4. Labels outcomes NET of realistic NSE MIS statutory charges (`core.risk.estimate_charges`).
5. Evaluates with expanding-window WALK-FORWARD time splits (never random shuffle!).
6. Compares regularized L2 Logistic Regression (`logreg`) vs shallow Gradient-Boosted
   Decision Stumps (`gbstump`), picks the stronger OOS model, and saves human-readable JSON
   to `models/meta_filter_<date>.json`.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import clock
from .config import AppSettings, UniverseItem
from .indicators import enrich_bars, round_tick
from .risk import estimate_charges
from .storage import DuckStore

FEATURE_COLS = [
    "side_buy",
    "setup_orb",
    "setup_vwap",
    "setup_mom",
    "score",
    "rvol",
    "rsi",
    "vwap_dist_pct",
    "ema_spread_atr",
    "atr_pct",
    "orb_width_pct",
    "minutes_from_open",
    "gap_pct",
    "breadth_ratio",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistic (Mann-Whitney U), pure NumPy."""
    y = y_true.astype(int)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    # Handle ties with average rank
    s = y_score[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[pos].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


# ------------------------------------------------------------------ Pure NumPy Models
def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 2.5, max_iter: int = 30) -> dict[str, Any]:
    """Standardized L2-regularized Logistic Regression solved via Newton-Raphson (IRLS)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (X - mean) / std
    n, d = Xs.shape
    Xb = np.hstack([np.ones((n, 1)), Xs])
    w = np.zeros(d + 1, dtype=float)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0  # Do not penalize intercept

    for _ in range(max_iter):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (p - y) + reg @ w
        W = np.clip(p * (1.0 - p), 1e-6, 0.25)
        H = (Xb.T * W) @ Xb + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step
        if float(np.max(np.abs(step))) < 1e-5:
            break

    return {
        "type": "logreg",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
    }


def predict_logreg(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(params["mean"], dtype=float)
    std = np.array(params["std"], dtype=float)
    w = np.array(params["weights"], dtype=float)
    Xs = (X - mean) / std
    Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    return _sigmoid(Xb @ w)


def fit_gbstump(
    X: np.ndarray,
    y: np.ndarray,
    n_rounds: int = 45,
    lr: float = 0.12,
    l2: float = 5.0,
    min_leaf: int = 20,
) -> dict[str, Any]:
    """Shallow additive Gradient-Boosted Decision Stumps (log-loss) in pure NumPy."""
    p0 = float(np.clip(y.mean(), 0.05, 0.95))
    init_logit = math.log(p0 / (1.0 - p0))
    F = np.full(len(y), init_logit, dtype=float)
    n, d = X.shape
    stumps: list[dict[str, Any]] = []

    # Precompute candidate split thresholds per feature (quantiles for speed & regularization)
    q_grid = np.linspace(0.15, 0.85, 8)
    thresholds = [np.unique(np.quantile(X[:, j], q_grid)) for j in range(d)]

    for _ in range(n_rounds):
        p = _sigmoid(F)
        g = p - y
        h = np.clip(p * (1.0 - p), 1e-4, 0.25)
        G_tot = float(g.sum())
        H_tot = float(h.sum())
        base_gain = (G_tot ** 2) / (H_tot + l2)

        best_gain = 0.0
        best_stump = None
        for j in range(d):
            col = X[:, j]
            for thr in thresholds[j]:
                left = col <= thr
                n_l = int(left.sum())
                n_r = n - n_l
                if n_l < min_leaf or n_r < min_leaf:
                    continue
                G_l = float(g[left].sum())
                H_l = float(h[left].sum())
                G_r = G_tot - G_l
                H_r = H_tot - H_l
                gain = (G_l ** 2) / (H_l + l2) + (G_r ** 2) / (H_r + l2) - base_gain
                if gain > best_gain:
                    best_gain = gain
                    v_l = -G_l / (H_l + l2)
                    v_r = -G_r / (H_r + l2)
                    best_stump = {"f": int(j), "thr": float(thr), "vl": float(v_l), "vr": float(v_r)}

        if best_stump is None:
            break
        col = X[:, best_stump["f"]]
        step = np.where(col <= best_stump["thr"], best_stump["vl"], best_stump["vr"])
        F += lr * step
        stumps.append(best_stump)

    return {"type": "gbstump", "init_logit": init_logit, "lr": lr, "stumps": stumps}


def predict_gbstump(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    F = np.full(X.shape[0], float(params["init_logit"]), dtype=float)
    lr = float(params["lr"])
    for s in params["stumps"]:
        col = X[:, s["f"]]
        F += lr * np.where(col <= s["thr"], s["vl"], s["vr"])
    return _sigmoid(F)


def predict_model(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    if params["type"] == "gbstump":
        return predict_gbstump(params, X)
    return predict_logreg(params, X)


# ------------------------------------------------------------------ Feature Builder
def build_feature_row(
    *,
    side: str,
    setup: str,
    score: float,
    rvol: float,
    rsi: float,
    close: float,
    vwap: float,
    ema9: float,
    ema21: float,
    atr: float,
    orb_high: float,
    orb_low: float,
    open_day: float,
    prev_close: float,
    minutes_from_open: float,
    breadth_ratio: float,
) -> dict[str, float]:
    vwap_dist_pct = ((close - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
    ema_spread_atr = (ema9 - ema21) / max(atr, 0.01)
    atr_pct = (atr / close) * 100.0 if close > 0 else 0.0
    orb_width_pct = ((orb_high - orb_low) / open_day) * 100.0 if open_day > 0 else 0.0
    gap_pct = ((open_day - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    return {
        "side_buy": 1.0 if side == "BUY" else 0.0,
        "setup_orb": 1.0 if setup == "ORB_BRK" else 0.0,
        "setup_vwap": 1.0 if setup == "VWAP_PULLBACK" else 0.0,
        "setup_mom": 1.0 if setup == "MOMENTUM" else 0.0,
        "score": float(score),
        "rvol": float(rvol),
        "rsi": float(rsi),
        "vwap_dist_pct": float(vwap_dist_pct),
        "ema_spread_atr": float(ema_spread_atr),
        "atr_pct": float(atr_pct),
        "orb_width_pct": float(orb_width_pct),
        "minutes_from_open": float(minutes_from_open),
        "gap_pct": float(gap_pct),
        "breadth_ratio": float(breadth_ratio),
    }


def _score_setup(base: float, rvol: float, breadth_aligned: bool, rsi: float, side: str) -> float:
    s = base + min(16.0, max(0.0, (rvol - 1.0) * 14.0)) + 6.0
    if breadth_aligned:
        s += 7.0
    if side == "BUY" and 54 <= rsi <= 68:
        s += 6.0
    elif side == "SELL" and 32 <= rsi <= 46:
        s += 6.0
    return round(min(98.0, max(0.0, s)), 1)


def build_labeled_dataset(
    df_all: pd.DataFrame,
    settings: AppSettings,
    sector_map: dict[str, str],
) -> pd.DataFrame:
    """Replay setups chronologically on 5m history and simulate net-of-cost outcomes."""
    if df_all.empty:
        return pd.DataFrame()

    df = df_all[df_all["symbol"].isin(sector_map)].copy()
    if df.empty:
        return pd.DataFrame()
    df["ts"] = pd.to_datetime(df["ts"])
    cfg = settings.strategy
    slip = settings.costs.slippage_bps_per_side * 1e-4

    # Precompute point-in-time cross-sectional breadth per timestamp
    df["adv"] = (df["close"] >= df["prev_close"]).astype(float)
    breadth_map = df.groupby("ts")["adv"].mean().to_dict()

    records: list[dict[str, Any]] = []
    for (td, sym), grp in df.groupby(["trade_date", "symbol"], sort=True):
        grp = grp.sort_values("ts").reset_index(drop=True)
        if len(grp) < 12:
            continue

        enr = enrich_bars(grp, orb_bars=3)
        open_day = float(enr.iloc[0]["open"])
        prev_close = float(enr.iloc[0]["prev_close"]) or open_day
        last_entry_i = len(enr) - 4
        cooldown_until = -1

        for i in range(4, last_entry_i):
            if i < cooldown_until:
                continue
            last = enr.iloc[i]
            prev = enr.iloc[i - 1]
            ts = last["ts"]
            mins_open = (ts.hour * 60 + ts.minute) - (9 * 60 + 15)
            if mins_open < 15 or mins_open > 330:
                continue

            close = float(last["close"])
            prev_c = float(prev["close"])
            vwap = float(last["vwap"])
            ema9 = float(last["ema9"])
            ema21 = float(last["ema21"])
            rsi = float(last["rsi"])
            atr = float(last["atr"])
            rvol = float(last["rvol"])
            orb_high = float(last["orb_high"])
            orb_low = float(last["orb_low"])
            br = float(breadth_map.get(ts, 0.5))
            stop_dist = max(atr * cfg.atr_stop_mult, close * 0.0025)

            side = ""
            setup = ""
            score = 0.0
            sl = 0.0
            tp = 0.0

            if cfg.orb_breakout_enabled and rvol >= cfg.min_rvol:
                if close > orb_high and prev_c <= orb_high * 1.002 and close > vwap and ema9 > ema21:
                    sc = _score_setup(60.0, rvol, br >= 0.45, rsi, "BUY")
                    if sc >= cfg.min_signal_score:
                        side, setup, score = "BUY", "ORB_BRK", sc
                        sl, tp = round_tick(close - stop_dist), round_tick(close + stop_dist * cfg.rr_target)
                elif cfg.allow_short and close < orb_low and prev_c >= orb_low * 0.998 and close < vwap and ema9 < ema21:
                    sc = _score_setup(60.0, rvol, br <= 0.55, rsi, "SELL")
                    if sc >= cfg.min_signal_score:
                        side, setup, score = "SELL", "ORB_BRK", sc
                        sl, tp = round_tick(close + stop_dist), round_tick(close - stop_dist * cfg.rr_target)

            if not side and cfg.vwap_pullback_enabled and rvol >= max(1.0, cfg.min_rvol - 0.1):
                near_l = abs(float(prev["low"]) - float(prev["vwap"])) / max(vwap, 1.0) < 0.003
                near_h = abs(float(prev["high"]) - float(prev["vwap"])) / max(vwap, 1.0) < 0.003
                if near_l and close > vwap and close > prev_c and ema9 > ema21 and 48 <= rsi <= 68:
                    sc = _score_setup(56.0, rvol, br >= 0.45, rsi, "BUY")
                    if sc >= cfg.min_signal_score:
                        sl = round_tick(min(float(prev["low"]), close - stop_dist))
                        risk_d = max(close - sl, close * 0.0025)
                        side, setup, score, tp = "BUY", "VWAP_PULLBACK", sc, round_tick(close + risk_d * cfg.rr_target)
                elif cfg.allow_short and near_h and close < vwap and close < prev_c and ema9 < ema21 and 32 <= rsi <= 52:
                    sc = _score_setup(56.0, rvol, br <= 0.55, rsi, "SELL")
                    if sc >= cfg.min_signal_score:
                        sl = round_tick(max(float(prev["high"]), close + stop_dist))
                        risk_d = max(sl - close, close * 0.0025)
                        side, setup, score, tp = "SELL", "VWAP_PULLBACK", sc, round_tick(close - risk_d * cfg.rr_target)

            if not side and cfg.momentum_enabled and rvol >= max(1.2, cfg.min_rvol):
                chg_pct = ((close - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
                if ema9 > ema21 and close > vwap and chg_pct >= 0.45 and 56 <= rsi <= 72 and close > float(prev["high"]):
                    sc = _score_setup(54.0, rvol, br >= 0.5, rsi, "BUY")
                    if sc >= cfg.min_signal_score:
                        side, setup, score = "BUY", "MOMENTUM", sc
                        sl, tp = round_tick(close - stop_dist), round_tick(close + stop_dist * cfg.rr_target)
                elif cfg.allow_short and ema9 < ema21 and close < vwap and chg_pct <= -0.45 and 28 <= rsi <= 44 and close < float(prev["low"]):
                    sc = _score_setup(54.0, rvol, br <= 0.5, rsi, "SELL")
                    if sc >= cfg.min_signal_score:
                        side, setup, score = "SELL", "MOMENTUM", sc
                        sl, tp = round_tick(close + stop_dist), round_tick(close - stop_dist * cfg.rr_target)

            if not side:
                continue

            entry_bar = enr.iloc[i + 1]
            raw_entry = float(entry_bar["open"])
            entry_px = raw_entry * (1.0 + slip) if side == "BUY" else raw_entry * (1.0 - slip)
            risk_per_share = abs(entry_px - sl)
            if risk_per_share <= 0 or (side == "BUY" and entry_px <= sl) or (side == "SELL" and entry_px >= sl):
                continue

            exit_px = float(enr.iloc[-1]["close"])
            exit_reason = "EOD"
            for j in range(i + 1, len(enr)):
                b = enr.iloc[j]
                b_ts = b["ts"]
                bh, bl, bc = float(b["high"]), float(b["low"]), float(b["close"])
                if side == "BUY":
                    if bl <= sl:
                        exit_px = sl * (1.0 - slip)
                        exit_reason = "SL"
                        break
                    if bh >= tp:
                        exit_px = tp * (1.0 - slip)
                        exit_reason = "TP"
                        break
                else:
                    if bh >= sl:
                        exit_px = sl * (1.0 + slip)
                        exit_reason = "SL"
                        break
                    if bl <= tp:
                        exit_px = tp * (1.0 + slip)
                        exit_reason = "TP"
                        break
                if (b_ts.hour * 60 + b_ts.minute) >= (15 * 60 + 15):
                    exit_px = bc * (1.0 - slip if side == "BUY" else 1.0 + slip)
                    exit_reason = "SQ_OFF"
                    break

            qty = max(
                1,
                int(math.floor((settings.capital.initial_capital * (settings.capital.risk_per_trade_pct / 100.0)) / risk_per_share)),
            )
            gross = (exit_px - entry_px) * qty if side == "BUY" else (entry_px - exit_px) * qty
            charges = estimate_charges(entry_px, exit_px, qty, settings.costs, side)
            net = gross - charges
            net_r = net / (risk_per_share * qty)

            feats = build_feature_row(
                side=side, setup=setup, score=score, rvol=rvol, rsi=rsi,
                close=close, vwap=vwap, ema9=ema9, ema21=ema21, atr=atr,
                orb_high=orb_high, orb_low=orb_low, open_day=open_day,
                prev_close=prev_close, minutes_from_open=mins_open, breadth_ratio=br,
            )
            records.append(
                {
                    "trade_date": td,
                    "ts": ts,
                    "symbol": sym,
                    "sector": sector_map.get(sym, "OTHER"),
                    "side": side,
                    "setup": setup,
                    "exit_reason": exit_reason,
                    "net_pnl": round(net, 2),
                    "net_r": round(net_r, 4),
                    "y": 1 if net > 0 else 0,
                    **feats,
                }
            )
            cooldown_until = i + 6

    return pd.DataFrame(records)


def _trade_metrics(r_vals: np.ndarray, y_vals: np.ndarray) -> dict[str, float]:
    n = int(len(r_vals))
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "exp_r": 0.0, "total_r": 0.0, "max_dd_r": 0.0}
    wins = float(r_vals[r_vals > 0].sum())
    losses = float(abs(r_vals[r_vals <= 0].sum()))
    pf = round(wins / losses, 2) if losses > 0 else (9.99 if wins > 0 else 0.0)
    cum = np.cumsum(r_vals)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_dd = float(np.max(peak - cum)) if len(cum) else 0.0
    return {
        "trades": n,
        "win_rate": round(float(y_vals.mean()) * 100.0, 1),
        "pf": pf,
        "exp_r": round(float(r_vals.mean()), 3),
        "total_r": round(float(r_vals.sum()), 2),
        "max_dd_r": round(max_dd, 2),
    }


def train_meta_filter(
    store: DuckStore,
    settings: AppSettings,
    universe: list[UniverseItem],
) -> dict[str, Any]:
    """Run expanding-window walk-forward training and save JSON model artifact."""
    df_hist = store.load_bars_5m_hist()
    if df_hist.empty:
        return {"ok": False, "error": "No 5m historical data in DuckDB. Run Backfill 60d first."}

    sector_map = {u.symbol: u.sector for u in universe}
    ds = build_labeled_dataset(df_hist, settings, sector_map)
    if ds.empty or len(ds) < settings.ml.min_samples:
        return {
            "ok": False,
            "error": f"Insufficient labeled setups ({len(ds)} < {settings.ml.min_samples}). Backfill more sessions.",
        }

    ds = ds.sort_values(["trade_date", "ts"]).reset_index(drop=True)
    dates = sorted(ds["trade_date"].unique())
    n_folds = max(2, min(settings.ml.walk_forward_folds, len(dates) - 4))
    if n_folds < 2:
        return {"ok": False, "error": f"Need more trading dates for walk-forward validation (found {len(dates)})"}

    split_points = np.linspace(int(len(dates) * 0.45), len(dates), n_folds + 1, dtype=int)
    trainers = {
        "logreg": lambda X, y: fit_logreg(X, y, l2=3.0),
        "gbstump": lambda X, y: fit_gbstump(X, y, n_rounds=45, lr=0.12, l2=6.0, min_leaf=20),
    }

    best_name = ""
    best_score = -1e9
    best_report: dict[str, Any] = {}
    best_trainer = None
    thresh = float(settings.ml.min_prob)

    for name, fit_fn in trainers.items():
        oof_probs: list[float] = []
        oof_y: list[int] = []
        oof_r: list[float] = []

        for f in range(n_folds):
            tr_end = dates[split_points[f] - 1]
            va_start = dates[split_points[f]]
            va_end = dates[split_points[f + 1] - 1]
            tr = ds[ds["trade_date"] <= tr_end]
            va = ds[(ds["trade_date"] >= va_start) & (ds["trade_date"] <= va_end)]
            if len(tr) < 25 or len(va) < 5 or tr["y"].nunique() < 2:
                continue
            X_tr = tr[FEATURE_COLS].to_numpy(dtype=float)
            y_tr = tr["y"].to_numpy(dtype=float)
            X_va = va[FEATURE_COLS].to_numpy(dtype=float)
            params = fit_fn(X_tr, y_tr)
            probs = predict_model(params, X_va)
            oof_probs.extend(probs.tolist())
            oof_y.extend(va["y"].astype(int).tolist())
            oof_r.extend(va["net_r"].tolist())

        if len(oof_y) < 15 or len(set(oof_y)) < 2:
            continue

        p_arr = np.array(oof_probs, dtype=float)
        y_arr = np.array(oof_y, dtype=float)
        r_arr = np.array(oof_r, dtype=float)
        auc = round(roc_auc_np(y_arr, p_arr), 3)
        brier = round(brier_np(y_arr, p_arr), 3)
        unfilt = _trade_metrics(r_arr, y_arr)
        mask = p_arr >= thresh
        filt = _trade_metrics(r_arr[mask], y_arr[mask])

        rank_score = auc + (0.08 * filt["exp_r"] if filt["trades"] >= 10 else -0.05)
        if rank_score > best_score:
            best_score = rank_score
            best_name = name
            best_trainer = fit_fn
            best_report = {
                "model_name": name,
                "oof_samples": int(len(y_arr)),
                "oos_auc": auc,
                "oos_brier": brier,
                "unfiltered": unfilt,
                "filtered": filt,
                "threshold": thresh,
            }

    if best_trainer is None:
        return {"ok": False, "error": "Walk-forward folds lacked enough class variety to evaluate"}

    X_all = ds[FEATURE_COLS].to_numpy(dtype=float)
    y_all = ds["y"].to_numpy(dtype=float)
    final_params = best_trainer(X_all, y_all)

    # Setup breakdown for transparency
    by_setup = {}
    for s_name, grp in ds.groupby("setup"):
        by_setup[str(s_name)] = _trade_metrics(grp["net_r"].to_numpy(dtype=float), grp["y"].to_numpy(dtype=float))
    best_report["by_setup"] = by_setup

    now = clock.now_ist_or_none()
    date_tag = now.strftime("%Y%m%d_%H%M") if now is not None else "latest"
    models_dir: Path = settings.models_path
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"meta_filter_{date_tag}.json"

    payload = {
        "model_name": best_name,
        "feature_cols": FEATURE_COLS,
        "universe_symbols": sorted(sector_map),
        "threshold": thresh,
        "trained_at_ist": now.isoformat() if now is not None else None,
        "samples": int(len(ds)),
        "sessions": int(len(dates)),
        "date_range": [dates[0], dates[-1]],
        "metrics": best_report,
        "params": final_params,
    }
    artifact_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    latest_meta = {
        "artifact_path": str(artifact_path),
        "model_name": best_name,
        "universe_symbols": payload["universe_symbols"],
        "trained_at_ist": payload["trained_at_ist"],
        "samples": payload["samples"],
        "sessions": payload["sessions"],
        "date_range": payload["date_range"],
        "metrics": best_report,
    }
    (models_dir / "meta_filter_latest.json").write_text(json.dumps(latest_meta, indent=2), encoding="utf-8")

    run_id = f"ML{uuid.uuid4().hex[:8].upper()}"
    if now is not None:
        store.insert_ml_run(
            {
                "run_id": run_id,
                "ts": now.floor("us").to_pydatetime().replace(tzinfo=None),
                "model_name": best_name,
                "artifact_path": str(artifact_path),
                "samples": len(ds),
                "sessions": len(dates),
                "oos_auc": best_report["oos_auc"],
                "oos_brier": best_report["oos_brier"],
                "unfilt_win_rate": best_report["unfiltered"]["win_rate"],
                "unfilt_pf": best_report["unfiltered"]["pf"],
                "unfilt_exp_r": best_report["unfiltered"]["exp_r"],
                "filt_trades": best_report["filtered"]["trades"],
                "filt_win_rate": best_report["filtered"]["win_rate"],
                "filt_pf": best_report["filtered"]["pf"],
                "filt_exp_r": best_report["filtered"]["exp_r"],
                "threshold": thresh,
            }
        )

    return {"ok": True, "run_id": run_id, **latest_meta}
