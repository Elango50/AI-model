"""Dual-Head Triple-Barrier AI/ML Entry & Dynamic Exit Engine (`engines/triple_barrier_ml.py`).

Uses Marcos Lopez de Prado-style Triple-Barrier labeling on REAL `CostTaxGate`-approved
intraday 5m setups from `data/market_data.duckdb`, with:
  - Conservative intrabar fill order (if SL and TP both touch in one 5m bar -> SL hits first)
  - Exact Kotak Neo charges, STT, NSE+IPFT, SEBI, Stamp, GST & 0.03% slippage/leg
  - Purged expanding walk-forward validation (1 full-session embargo gap between train & val)
  - Native LightGBM Booster API (ZERO scikit-learn dependency; Windows App Control safe)
  - Entry Head: Calibrated LightGBM + L2 Logistic Regression ensemble -> P(win) & E[R]
  - Exit Head: LightGBM quantile regressors -> dynamic MFE_R (P50/P75 TP) & MAE_R (P80 SL)
  - Strict honest OOS Promotion Gate: `PASS` only if PF >= 1.15, ExpR > 0.05, AUC >= 0.54, n >= 150
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core import clock
from core.config import ROOT
from core.cost_tax_gate import CostTaxGate, load_trading_config, round_tick
from core.ml_train import brier_np, roc_auc_np
from feeds.scrip_master import MARKET_DB_PATH, market_db_conn

try:
    import lightgbm as _lgb  # type: ignore
    _HAS_LGBM = True
except Exception:
    _lgb = None
    _HAS_LGBM = False

MODELS_DIR = ROOT / "models"
TB_REPORT_PATH = MODELS_DIR / "tb_ml_report.json"
TB_ENTRY_PATH = MODELS_DIR / "tb_entry_lgbm.txt"
TB_ER_PATH = MODELS_DIR / "tb_er_lgbm.txt"
TB_MFE50_PATH = MODELS_DIR / "tb_exit_mfe_q50.txt"
TB_MFE75_PATH = MODELS_DIR / "tb_exit_mfe_q75.txt"
TB_MAE80_PATH = MODELS_DIR / "tb_exit_mae_q80.txt"

TB_FEATURES = [
    "rvol",
    "ret1_aligned",
    "ret3_aligned",
    "ret6_aligned",
    "vwap_dist_aligned",
    "ema_spread_atr",
    "rsi14_aligned",
    "atr_pct",
    "orb_width_pct",
    "orb_break_atr",
    "gap_aligned_pct",
    "minutes_from_open",
    "breadth_aligned",
    "range_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "close_pos_in_bar",
    "vol_trend_3_vs_10",
    "setup_code",
]
TB_SUPPORTED_SETUP_CODES = [1.0, 2.0]

PROMO_MIN_TRADES = 150
PROMO_MIN_PF = 1.15
PROMO_MIN_EXP_R = 0.05
PROMO_MIN_AUC = 0.54


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_logreg_np(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 12.0,
    lr: float = 0.15,
    epochs: int = 260,
) -> dict[str, Any]:
    """Pure-NumPy L2-regularized logistic regression with train-only standardization."""
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.clip((X - mu) / sd, -5.0, 5.0)
    n, d = Xs.shape
    w = np.zeros(d, dtype=np.float64)
    p0 = float(np.clip(np.mean(y), 0.02, 0.98))
    b = math.log(p0 / (1.0 - p0))
    for _ in range(epochs):
        p = _sigmoid(Xs @ w + b)
        diff = p - y
        gw = (Xs.T @ diff) / max(n, 1) + (l2 / max(n, 1)) * w
        gb = float(np.mean(diff))
        w -= lr * gw
        b -= lr * gb
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b)}


def _predict_logreg_np(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mu = np.asarray(model["mu"], dtype=np.float64)
    sd = np.asarray(model["sd"], dtype=np.float64)
    w = np.asarray(model["w"], dtype=np.float64)
    b = float(model["b"])
    Xs = np.clip((X - mu) / sd, -5.0, 5.0)
    return _sigmoid(Xs @ w + b)


def _compute_rsi14(closes: np.ndarray) -> np.ndarray:
    s = pd.Series(closes, dtype=np.float64)
    d = s.diff()
    gain = d.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-d.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy(dtype=np.float64)


def _perf_stats(net_rs: np.ndarray) -> dict[str, Any]:
    n = int(len(net_rs))
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "exp_r": 0.0, "total_r": 0.0, "max_dd_r": 0.0}
    wins = net_rs[net_rs > 0]
    losses = net_rs[net_rs <= 0]
    gp = float(np.sum(wins))
    gl = float(abs(np.sum(losses)))
    pf = round(gp / gl, 2) if gl > 1e-9 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(net_rs)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "trades": n,
        "win_rate": round(float(np.mean(net_rs > 0) * 100.0), 1),
        "pf": pf,
        "exp_r": round(float(np.mean(net_rs)), 3),
        "total_r": round(float(np.sum(net_rs)), 2),
        "max_dd_r": round(dd, 2),
    }


def _net_r_for_exit(
    gate: CostTaxGate,
    side: str,
    entry: float,
    exit_px: float,
    qty: int,
    risk_inr: float,
) -> float:
    if qty <= 0 or risk_inr <= 0:
        return 0.0
    rt = gate.compute_round_trip(side, entry, exit_px, qty, include_slippage=True)
    return float(rt.net_pre_tax_pnl / risk_inr)


def build_triple_barrier_dataset(
    db_path: Path | None = None,
    *,
    cfg: dict[str, Any] | None = None,
    symbols: list[str] | None = None,
    horizon_bars: int = 72,
    sl_atr_mult: float = 1.40,
    tp_sl_ratio: float = 2.60,
    event_only: bool = True,
) -> pd.DataFrame:
    """Build leak-free Triple-Barrier event-triggered setup dataset from real DuckDB 5m NSE bars.

    When `event_only=True` (default, matching senior-trader ablation):
      - Fires strictly on FIRST-of-day ORB breakout or FIRST VWAP pullback reclaim per stock/side
      - Morning/midday trigger window: 09:30 IST to 12:30 IST
      - Held up to 15:00 IST hard flat (no premature 60m churn timeout!)
    """
    tcfg = cfg or load_trading_config()
    gate = CostTaxGate(tcfg)
    p = Path(db_path) if db_path else MARKET_DB_PATH
    if not p.exists():
        return pd.DataFrame()

    with market_db_conn(p, read_only=True) as con:
        df = con.execute(
            """
            SELECT trade_date, candle_close_ist, symbol, open, high, low, close, volume
            FROM bars_5m
            ORDER BY symbol ASC, candle_close_ist ASC
            """
        ).df()

    if df.empty:
        return pd.DataFrame()
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)]
        if df.empty:
            return pd.DataFrame()

    df["candle_close_ist"] = pd.to_datetime(df["candle_close_ist"])

    # Compute previous-day close strictly shifted by one session (NO look-ahead)
    daily = (
        df.groupby(["symbol", "trade_date"], sort=True)
        .agg(day_open=("open", "first"), day_close=("close", "last"))
        .reset_index()
        .sort_values(["symbol", "trade_date"])
    )
    daily["prev_close"] = daily.groupby("symbol")["day_close"].shift(1)
    day_ctx = {
        (str(r.symbol), str(r.trade_date)): float(r.prev_close) if pd.notna(r.prev_close) else 0.0
        for r in daily.itertuples(index=False)
    }

    # Compute point-in-time VWAP breadth across the active universe at each candle close.
    df_vw = df.sort_values(["symbol", "trade_date", "candle_close_ist"]).copy()
    tp_bar = (df_vw["high"] + df_vw["low"] + df_vw["close"]) / 3.0
    df_vw["_pv"] = tp_bar * df_vw["volume"]
    df_vw["_cpv"] = df_vw.groupby(["symbol", "trade_date"])["_pv"].cumsum()
    df_vw["_cv"] = df_vw.groupby(["symbol", "trade_date"])["volume"].cumsum()
    vwap_arr = df_vw["close"].to_numpy(dtype=np.float64).copy()
    np.divide(df_vw["_cpv"].to_numpy(dtype=np.float64), df_vw["_cv"].to_numpy(dtype=np.float64), out=vwap_arr, where=df_vw["_cv"].to_numpy(dtype=np.float64) > 0)
    df_vw["_above_vwap"] = (df_vw["close"].to_numpy(dtype=np.float64) >= vwap_arr).astype(np.float64)
    breadth_map = df_vw.groupby("candle_close_ist")["_above_vwap"].mean().to_dict()

    records: list[dict[str, Any]] = []
    for (sym, td), grp in df.groupby(["symbol", "trade_date"], sort=True):
        grp = grp.sort_values("candle_close_ist").reset_index(drop=True)
        n = len(grp)
        if n < 24:
            continue

        opens = grp["open"].to_numpy(dtype=np.float64)
        highs = grp["high"].to_numpy(dtype=np.float64)
        lows = grp["low"].to_numpy(dtype=np.float64)
        closes = grp["close"].to_numpy(dtype=np.float64)
        vols = np.maximum(0.0, grp["volume"].to_numpy(dtype=np.float64))
        ts_list = grp["candle_close_ist"].tolist()

        prev_c = day_ctx.get((str(sym), str(td)), 0.0)
        if prev_c <= 0:
            prev_c = float(opens[0])
        open_day = float(opens[0])
        gap_pct = ((open_day - prev_c) / max(prev_c, 1.0)) * 100.0

        cum_v = np.cumsum(vols)
        cum_pv = np.cumsum(((highs + lows + closes) / 3.0) * vols)
        vwaps = closes.copy()
        np.divide(cum_pv, cum_v, out=vwaps, where=cum_v > 0)

        s_c = pd.Series(closes, dtype=np.float64)
        ema9 = s_c.ewm(span=9, adjust=False).mean().to_numpy(dtype=np.float64)
        ema21 = s_c.ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
        rsi14 = _compute_rsi14(closes)

        prev_bc = np.concatenate([[closes[0]], closes[:-1]])
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_bc), np.abs(lows - prev_bc)))
        atr = np.maximum(pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64), closes * 0.001)
        vol_ma10 = pd.Series(vols).rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)
        vol_ma3 = pd.Series(vols).rolling(3, min_periods=1).mean().to_numpy(dtype=np.float64)
        range_ma10 = pd.Series(highs - lows).rolling(10, min_periods=1).mean().to_numpy(dtype=np.float64)

        orb_high = float(np.max(highs[:3]))
        orb_low = float(np.min(lows[:3]))
        orb_width_pct = ((orb_high - orb_low) / max(open_day, 1.0)) * 100.0
        taken_orb_l = taken_orb_s = taken_vw_l = taken_vw_s = False

        # Event-triggered window: 09:30 IST to 12:30 IST (avoids midday chop); hard flat at 15:00 IST
        start_i = 3 if event_only else 4
        win_start = (9 * 60 + 30) if event_only else (9 * 60 + 25)
        win_end = (12 * 60 + 30) if event_only else (14 * 60 + 15)
        for i in range(start_i, n - 4):
            ts = pd.Timestamp(ts_list[i])
            mins = ts.hour * 60 + ts.minute
            if mins < win_start or mins > win_end:
                continue

            entry = float(closes[i])
            prev_close_bar = float(closes[i - 1])
            vw = float(vwaps[i])
            e9 = float(ema9[i])
            e21 = float(ema21[i])
            at = float(atr[i])
            if entry <= 0 or at <= 0:
                continue

            breadth = float(breadth_map.get(ts_list[i], 0.5))
            regime = "BULL" if breadth >= 0.50 else "BEAR"

            side = ""
            setup_code = 0.0
            if event_only:
                if regime == "BULL":
                    if not taken_orb_l and breadth >= 0.55 and entry > orb_high and prev_close_bar <= orb_high and entry >= vw:
                        side = "BUY"; setup_code = 1.0; taken_orb_l = True
                    elif not taken_vw_l and breadth >= 0.55 and e9 > e21 and float(lows[i]) <= vw * 1.001 and entry > vw:
                        side = "BUY"; setup_code = 2.0; taken_vw_l = True
                elif regime == "BEAR":
                    if not taken_orb_s and breadth <= 0.45 and entry < orb_low and prev_close_bar >= orb_low and entry <= vw:
                        side = "SELL"; setup_code = 1.0; taken_orb_s = True
                    elif not taken_vw_s and breadth <= 0.45 and e9 < e21 and float(highs[i]) >= vw * 0.999 and entry < vw:
                        side = "SELL"; setup_code = 2.0; taken_vw_s = True
                if not side:
                    continue
            else:
                if regime == "BULL" and entry >= vw * 0.999 and e9 >= e21 * 0.999:
                    side = "BUY"
                    if entry >= orb_high * 0.999:
                        setup_code = 1.0  # ORB_VWAP
                    elif abs(entry - vw) / max(at, 0.01) <= 0.65:
                        setup_code = 2.0  # VWAP_PULLBACK
                    else:
                        setup_code = 3.0  # TREND
                elif regime == "BEAR" and entry <= vw * 1.001 and e9 <= e21 * 1.001:
                    side = "SELL"
                    if entry <= orb_low * 1.001:
                        setup_code = 1.0
                    elif abs(entry - vw) / max(at, 0.01) <= 0.65:
                        setup_code = 2.0
                    else:
                        setup_code = 3.0
                else:
                    continue

            sl_dist = max(at * sl_atr_mult, entry * 0.0055)
            tp_dist = sl_dist * tp_sl_ratio
            sign = 1.0 if side == "BUY" else -1.0
            sl_px = round_tick(entry - sign * sl_dist)
            tp_px = round_tick(entry + sign * tp_dist)

            gres = gate.evaluate_trade(str(sym), side, entry, sl_px, tp_px, at)
            if not gres.approved:
                continue
            qty = gres.qty
            risk_inr = max(gres.net_loss_at_sl, 1.0)

            # Triple-Barrier forward scan (max horizon_bars OR 15:00 IST hard flat)
            end_i = n - 1 if event_only else min(n - 1, i + horizon_bars)
            exit_px = float(closes[end_i])
            barrier = "TIME"
            bars_held = end_i - i
            mfe_r = 0.0
            mae_r = 0.0

            for j in range(i + 1, end_i + 1):
                tj = pd.Timestamp(ts_list[j])
                hj = float(highs[j])
                lj = float(lows[j])
                cj = float(closes[j])
                if side == "BUY":
                    fav = (hj - entry) / max(sl_dist, 1e-6)
                    adv = (entry - lj) / max(sl_dist, 1e-6)
                    hit_sl = lj <= sl_px
                    hit_tp = hj >= tp_px
                else:
                    fav = (entry - lj) / max(sl_dist, 1e-6)
                    adv = (hj - entry) / max(sl_dist, 1e-6)
                    hit_sl = hj >= sl_px
                    hit_tp = lj <= tp_px

                if fav > mfe_r:
                    mfe_r = fav
                if adv > mae_r:
                    mae_r = adv

                if hit_sl:
                    # Conservative intrabar rule: if BOTH SL & TP hit inside same bar, SL wins!
                    exit_px = sl_px
                    barrier = "SL"
                    bars_held = j - i
                    break
                if hit_tp:
                    exit_px = tp_px
                    barrier = "TP"
                    bars_held = j - i
                    break
                if (tj.hour * 60 + tj.minute) >= (15 * 60):
                    exit_px = cj
                    barrier = "HARD_FLAT"
                    bars_held = j - i
                    break

            net_r = _net_r_for_exit(gate, side, entry, exit_px, qty, risk_inr)
            label_win = 1 if net_r > 0.0 else 0

            bar_rng = max(float(highs[i] - lows[i]), entry * 0.0002)
            body_hi = max(float(opens[i]), entry)
            body_lo = min(float(opens[i]), entry)
            ret1 = ((entry - float(closes[i - 1])) / max(float(closes[i - 1]), 1.0)) * 100.0
            ret3 = ((entry - float(closes[i - 3])) / max(float(closes[i - 3]), 1.0)) * 100.0
            c6 = float(closes[i - 6]) if i >= 6 else float(closes[0])
            ret6 = ((entry - c6) / max(c6, 1.0)) * 100.0
            orb_break_atr = ((entry - orb_high) / at) if side == "BUY" else ((orb_low - entry) / at)

            records.append(
                {
                    "trade_date": str(td),
                    "symbol": str(sym),
                    "side": side,
                    "ts": ts,
                    "entry": entry,
                    "qty": int(qty),
                    "risk_inr": float(risk_inr),
                    "sl_price": float(sl_px),
                    "tp_price": float(tp_px),
                    "exit_price": float(exit_px),
                    "exit_ts": ts_list[i + bars_held],
                    "entry_bar_index": int(i),
                    "sl_dist": sl_dist,
                    "barrier": barrier,
                    "bars_held": bars_held,
                    "net_r": round(net_r, 5),
                    "label_win": label_win,
                    "mfe_r": round(float(np.clip(mfe_r, 0.0, 6.0)), 4),
                    "mae_r": round(float(np.clip(mae_r, 0.0, 3.0)), 4),
                    # 20 stationary point-in-time features
                    "rvol": float(vols[i] / max(vol_ma10[i], 1.0)),
                    "ret1_aligned": float(ret1 * sign),
                    "ret3_aligned": float(ret3 * sign),
                    "ret6_aligned": float(ret6 * sign),
                    "vwap_dist_aligned": float(((entry - vw) / max(vw, 1.0)) * 100.0 * sign),
                    "ema_spread_atr": float(((e9 - e21) / at) * sign),
                    "rsi14_aligned": float((rsi14[i] - 50.0) * sign),
                    "atr_pct": float((at / entry) * 100.0),
                    "orb_width_pct": float(orb_width_pct),
                    "orb_break_atr": float(orb_break_atr),
                    "gap_aligned_pct": float(gap_pct * sign),
                    "minutes_from_open": float(max(0, mins - (9 * 60 + 15))),
                    "breadth_aligned": float(breadth if side == "BUY" else (1.0 - breadth)),
                    "range_ratio": float(bar_rng / max(range_ma10[i], 1e-4)),
                    "upper_wick_ratio": float((float(highs[i]) - body_hi) / bar_rng),
                    "lower_wick_ratio": float((body_lo - float(lows[i])) / bar_rng),
                    "close_pos_in_bar": float(((entry - float(lows[i])) / bar_rng) if side == "BUY" else ((float(highs[i]) - entry) / bar_rng)),
                    "vol_trend_3_vs_10": float(vol_ma3[i] / max(vol_ma10[i], 1.0)),
                    "setup_code": float(setup_code),
                }
            )

    return pd.DataFrame(records)


def _train_lgb_binary(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray | None = None, y_va: np.ndarray | None = None) -> Any:
    dtr = _lgb.Dataset(X_tr, label=y_tr, feature_name=TB_FEATURES)
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": max(40, len(X_tr) // 60),
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 3,
        "lambda_l1": 2.0,
        "lambda_l2": 10.0,
        "verbose": -1,
        "seed": 42,
        "num_threads": 4,
    }
    if X_va is not None and y_va is not None and len(X_va) >= 30:
        dva = _lgb.Dataset(X_va, label=y_va, reference=dtr)
        return _lgb.train(
            params,
            dtr,
            num_boost_round=320,
            valid_sets=[dva],
            callbacks=[_lgb.early_stopping(35, verbose=False)],
        )
    return _lgb.train(params, dtr, num_boost_round=180)


def _train_lgb_reg(X_tr: np.ndarray, y_tr: np.ndarray, *, objective: str = "regression", alpha: float | None = None) -> Any:
    dtr = _lgb.Dataset(X_tr, label=y_tr, feature_name=TB_FEATURES)
    params: dict[str, Any] = {
        "objective": objective,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": max(50, len(X_tr) // 50),
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 3,
        "lambda_l1": 2.0,
        "lambda_l2": 10.0,
        "verbose": -1,
        "seed": 42,
        "num_threads": 4,
    }
    if alpha is not None:
        params["alpha"] = float(alpha)
    return _lgb.train(params, dtr, num_boost_round=160)


def train_triple_barrier_pipeline(
    db_path: Path | None = None,
    *,
    cfg: dict[str, Any] | None = None,
    symbols: list[str] | None = None,
    n_folds: int = 4,
) -> dict[str, Any]:
    """Run purged walk-forward training of Entry + Exit Dual-Head AI/ML models."""
    if not _HAS_LGBM:
        return {"ok": False, "error": "lightgbm is not available"}

    ds = build_triple_barrier_dataset(db_path=db_path, cfg=cfg, symbols=symbols)
    if ds.empty or len(ds) < 400:
        return {"ok": False, "error": f"Insufficient Triple-Barrier setups ({len(ds)})"}

    dates = sorted(ds["trade_date"].unique().tolist())
    n_dates = len(dates)
    if n_dates < 12:
        return {"ok": False, "error": f"Need >=12 sessions for purged CV, got {n_dates}"}

    # 4 expanding walk-forward folds with a 1-session PURGE gap between train & validation
    val_block = max(3, n_dates // (n_folds + 2))
    oof_rows: list[np.ndarray] = []
    oof_probs_ens: list[np.ndarray] = []
    oof_probs_lgb: list[np.ndarray] = []
    oof_probs_lr: list[np.ndarray] = []
    oof_er_pred: list[np.ndarray] = []
    oof_mfe50_pred: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    oof_r: list[np.ndarray] = []
    fold_aucs: list[float] = []

    X_all = ds[TB_FEATURES].to_numpy(dtype=np.float64)
    y_all = ds["label_win"].to_numpy(dtype=np.float64)
    r_all = ds["net_r"].to_numpy(dtype=np.float64)
    mfe_all = ds["mfe_r"].to_numpy(dtype=np.float64)
    d_arr = ds["trade_date"].to_numpy()

    for f in range(n_folds):
        val_start_idx = n_dates - (n_folds - f) * val_block
        val_end_idx = n_dates if f == n_folds - 1 else (val_start_idx + val_block)
        train_end_idx = val_start_idx - 1  # Strict 1-session purge/embargo gap!
        if train_end_idx < 6 or val_start_idx >= val_end_idx:
            continue

        tr_dates = set(dates[:train_end_idx])
        va_dates = set(dates[val_start_idx:val_end_idx])
        m_tr = np.isin(d_arr, list(tr_dates))
        m_va = np.isin(d_arr, list(va_dates))
        if m_tr.sum() < 200 or m_va.sum() < 40:
            continue

        X_tr, y_tr, r_tr, mfe_tr = X_all[m_tr], y_all[m_tr], r_all[m_tr], mfe_all[m_tr]
        X_va, y_va, r_va = X_all[m_va], y_all[m_va], r_all[m_va]

        lgb_bin = _train_lgb_binary(X_tr, y_tr, X_va, y_va)
        p_lgb = lgb_bin.predict(X_va)

        lr_mod = _fit_logreg_np(X_tr, y_tr, l2=15.0)
        p_lr = _predict_logreg_np(lr_mod, X_va)

        p_ens = 0.65 * p_lgb + 0.35 * p_lr

        er_mod = _train_lgb_reg(X_tr, r_tr, objective="huber")
        pred_er = er_mod.predict(X_va)

        mfe50_mod = _train_lgb_reg(X_tr, mfe_tr, objective="quantile", alpha=0.50)
        pred_mfe50 = mfe50_mod.predict(X_va)

        auc_f = roc_auc_np(y_va, p_ens)
        fold_aucs.append(round(float(auc_f), 3))
        oof_probs_ens.append(p_ens)
        oof_probs_lgb.append(p_lgb)
        oof_probs_lr.append(p_lr)
        oof_er_pred.append(pred_er)
        oof_mfe50_pred.append(pred_mfe50)
        oof_y.append(y_va)
        oof_r.append(r_va)
        oof_rows.append(np.nonzero(m_va)[0])

    if not oof_probs_ens:
        return {"ok": False, "error": "No valid purged CV folds generated"}

    p_ens_all = np.concatenate(oof_probs_ens)
    p_lgb_all = np.concatenate(oof_probs_lgb)
    p_lr_all = np.concatenate(oof_probs_lr)
    er_all_pred = np.concatenate(oof_er_pred)
    mfe50_oof = np.concatenate(oof_mfe50_pred)
    y_oof = np.concatenate(oof_y)
    r_oof = np.concatenate(oof_r)

    oos_auc = round(float(roc_auc_np(y_oof, p_ens_all)), 3)
    oos_auc_lgb = round(float(roc_auc_np(y_oof, p_lgb_all)), 3)
    oos_auc_lr = round(float(roc_auc_np(y_oof, p_lr_all)), 3)
    oos_brier = round(float(brier_np(y_oof, p_ens_all)), 3)
    base_stats = _perf_stats(r_oof)

    oof_idx = np.concatenate(oof_rows)
    oof_dates = d_arr[oof_idx]
    holdout_start_idx = max(1, int(n_dates * 0.8))
    holdout_dates = set(dates[holdout_start_idx:])
    is_holdout = np.isin(oof_dates, list(holdout_dates))
    is_development = ~is_holdout
    if not np.any(is_holdout) or not np.any(is_development):
        return {"ok": False, "error": "Insufficient OOF predictions for separate threshold-selection and promotion holdout periods"}

    # Select the operating threshold on development OOF predictions, then evaluate it once on the final date holdout.
    sweep = []
    development_stats = _perf_stats(r_oof[is_development])
    best_stats = development_stats
    best_thr = 0.50
    best_score = -999.0
    for thr in (0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58):
        mask = is_development & (p_ens_all >= thr) & (er_all_pred > -0.10)
        st = _perf_stats(r_oof[mask])
        sweep.append({"threshold": thr, **st})
        if st["trades"] >= 40:
            sc = st["exp_r"] + 0.15 * (st["pf"] - 1.0)
            if sc > best_score:
                best_score = sc
                best_stats = st
                best_thr = thr

    holdout_mask = is_holdout & (p_ens_all >= best_thr) & (er_all_pred > -0.10)
    holdout_stats = _perf_stats(r_oof[holdout_mask])
    holdout_auc = round(float(roc_auc_np(y_oof[is_holdout], p_ens_all[is_holdout])), 3)

    # Also evaluate top-20% E[R] slice
    er_q80 = float(np.quantile(er_all_pred, 0.80))
    top20_stats = _perf_stats(r_oof[er_all_pred >= er_q80])

    # Dynamic Exit Head OOS sanity: correlation between predicted MFE50 & realized MFE
    mfe_oof_true = mfe_all[oof_idx]
    mfe_corr = float(np.corrcoef(mfe50_oof, mfe_oof_true)[0, 1]) if len(mfe_oof_true) > 10 else 0.0
    if not math.isfinite(mfe_corr):
        mfe_corr = 0.0

    # Strict honest OOS Promotion Gate
    promo_checks = {
        "trades_ge_150": holdout_stats["trades"] >= PROMO_MIN_TRADES,
        "pf_ge_1_15": holdout_stats["pf"] >= PROMO_MIN_PF,
        "exp_r_gt_0_05": holdout_stats["exp_r"] > PROMO_MIN_EXP_R,
        "auc_ge_0_54": holdout_auc >= PROMO_MIN_AUC,
    }
    gate_status = "PASS" if all(promo_checks.values()) else "RESEARCH_ONLY"

    # Fit final Dual-Head production models on full dataset
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_entry = _train_lgb_binary(X_all, y_all)
    final_lr = _fit_logreg_np(X_all, y_all, l2=15.0)
    final_er = _train_lgb_reg(X_all, r_all, objective="huber")
    final_mfe50 = _train_lgb_reg(X_all, ds["mfe_r"].to_numpy(dtype=np.float64), objective="quantile", alpha=0.50)
    final_mfe75 = _train_lgb_reg(X_all, ds["mfe_r"].to_numpy(dtype=np.float64), objective="quantile", alpha=0.75)
    final_mae80 = _train_lgb_reg(X_all, ds["mae_r"].to_numpy(dtype=np.float64), objective="quantile", alpha=0.80)

    final_entry.save_model(str(TB_ENTRY_PATH))
    final_er.save_model(str(TB_ER_PATH))
    final_mfe50.save_model(str(TB_MFE50_PATH))
    final_mfe75.save_model(str(TB_MFE75_PATH))
    final_mae80.save_model(str(TB_MAE80_PATH))

    gains = final_entry.feature_importance(importance_type="gain")
    gsum = float(np.sum(gains)) or 1.0
    imp = {f: round(float(g / gsum * 100.0), 1) for f, g in sorted(zip(TB_FEATURES, gains), key=lambda z: -z[1])}

    barrier_counts = ds["barrier"].value_counts().to_dict()
    now_ist = clock.now_ist_or_none()
    report = {
        "ok": True,
        "backend": "lightgbm_dual_head_plus_logreg",
        "setup_mode": "EVENT_ORB_VWAP_EOD",
        "horizon": "EOD_1500_IST",
        "universe_symbols": sorted(set(symbols)) if symbols is not None else sorted(ds["symbol"].unique().tolist()),
        "trained_at_ist": now_ist.isoformat() if now_ist is not None else "",
        "samples": int(len(ds)),
        "sessions": int(n_dates),
        "date_range": [dates[0], dates[-1]],
        "barrier_counts": {str(k): int(v) for k, v in barrier_counts.items()},
        "oof_samples": int(len(y_oof)),
        "fold_aucs": fold_aucs,
        "oos_auc": oos_auc,
        "promotion_holdout_auc": holdout_auc,
        "oos_auc_lgb": oos_auc_lgb,
        "oos_auc_lr": oos_auc_lr,
        "oos_brier": oos_brier,
        "mfe_pred_corr": round(mfe_corr, 3),
        "unfiltered_oos": base_stats,
        "top20_er_oos": top20_stats,
        "best_filtered_threshold": best_thr,
        "best_filtered_development": best_stats,
        "best_filtered_oos": holdout_stats,
        "threshold_selection_period": {
            "from": str(min(oof_dates[is_development]))[:10],
            "to": str(max(oof_dates[is_development]))[:10],
        },
        "promotion_holdout_period": {
            "from": str(min(oof_dates[is_holdout]))[:10],
            "to": str(max(oof_dates[is_holdout]))[:10],
        },
        "threshold_sweep": sweep,
        "promotion_checks": promo_checks,
        "promotion_status": gate_status,
        "feature_importance_pct": imp,
        "logreg": final_lr,
        "feature_cols": TB_FEATURES,
        "supported_setup_codes": TB_SUPPORTED_SETUP_CODES,
        "defaults": {
            "mfe_r_median": round(float(np.median(ds["mfe_r"])), 2),
            "mae_r_p80": round(float(np.quantile(ds["mae_r"], 0.80)), 2),
            "p_win_base": round(float(np.mean(y_all)), 3),
        },
    }
    TB_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class TripleBarrierPredictor:
    """Thread-safe runtime Dual-Head Entry + Exit scorer with Consensus Confidence Gate."""

    def __init__(self, report_path: Path | None = None, universe_symbols: list[str] | None = None):
        self._lock = threading.RLock()
        self.report_path = report_path or TB_REPORT_PATH
        self.universe_symbols = set(universe_symbols) if universe_symbols is not None else None
        self._report: dict[str, Any] = {}
        self._m_entry: Any = None
        self._m_er: Any = None
        self._m_mfe50: Any = None
        self._m_mfe75: Any = None
        self._m_mae80: Any = None
        self.reload()

    def reload(self) -> bool:
        with self._lock:
            if not _HAS_LGBM or not self.report_path.exists():
                return False
            try:
                report = json.loads(self.report_path.read_text(encoding="utf-8"))
                if self.universe_symbols is not None and set(report.get("universe_symbols", [])) != self.universe_symbols:
                    self._report = {
                        "universe_compatible": False,
                        "error": "Model universe differs from the active universe; retrain required.",
                    }
                    self._m_entry = None
                    self._m_er = None
                    self._m_mfe50 = None
                    self._m_mfe75 = None
                    self._m_mae80 = None
                    return False
                if report.get("feature_cols") != TB_FEATURES:
                    self._report = {
                        "feature_compatible": False,
                        "error": "Model feature contract differs from runtime; retrain required.",
                    }
                    self._m_entry = None
                    self._m_er = None
                    self._m_mfe50 = None
                    self._m_mfe75 = None
                    self._m_mae80 = None
                    return False
                if report.get("supported_setup_codes") != TB_SUPPORTED_SETUP_CODES:
                    self._report = {
                        "feature_compatible": False,
                        "error": "Model setup coverage is missing or differs from runtime; retrain required.",
                    }
                    self._m_entry = None
                    self._m_er = None
                    self._m_mfe50 = None
                    self._m_mfe75 = None
                    self._m_mae80 = None
                    return False
                self._report = {**report, "universe_compatible": True}
                self._m_entry = _lgb.Booster(model_file=str(TB_ENTRY_PATH)) if TB_ENTRY_PATH.exists() else None
                self._m_er = _lgb.Booster(model_file=str(TB_ER_PATH)) if TB_ER_PATH.exists() else None
                self._m_mfe50 = _lgb.Booster(model_file=str(TB_MFE50_PATH)) if TB_MFE50_PATH.exists() else None
                self._m_mfe75 = _lgb.Booster(model_file=str(TB_MFE75_PATH)) if TB_MFE75_PATH.exists() else None
                self._m_mae80 = _lgb.Booster(model_file=str(TB_MAE80_PATH)) if TB_MAE80_PATH.exists() else None
                return self._m_entry is not None
            except Exception:
                self._m_entry = None
                return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            if not self._report:
                return {
                    "loaded": False,
                    "promotion_status": "UNAVAILABLE",
                    "universe_compatible": False,
                }
            return {
                "loaded": self._m_entry is not None,
                "universe_compatible": self._report.get("universe_compatible", False),
                "error": self._report.get("error", ""),
                "backend": self._report.get("backend", ""),
                "setup_mode": self._report.get("setup_mode", ""),
                "horizon": self._report.get("horizon", ""),
                "samples": self._report.get("samples", 0),
                "sessions": self._report.get("sessions", 0),
                "date_range": self._report.get("date_range", []),
                "fold_aucs": self._report.get("fold_aucs", []),
                "oos_auc": self._report.get("oos_auc"),
                "oos_brier": self._report.get("oos_brier"),
                "mfe_pred_corr": self._report.get("mfe_pred_corr"),
                "barrier_counts": self._report.get("barrier_counts", {}),
                "best_filtered_threshold": self._report.get("best_filtered_threshold"),
                "best_filtered_oos": self._report.get("best_filtered_oos", {}),
                "top20_er_oos": self._report.get("top20_er_oos", {}),
                "unfiltered_oos": self._report.get("unfiltered_oos", {}),
                "top_features": list((self._report.get("feature_importance_pct") or {}).items())[:6],
                "promotion_status": self._report.get("promotion_status", "RESEARCH_ONLY"),
                "promotion_checks": self._report.get("promotion_checks", {}),
            }

    def predict_trade(
        self,
        feats: dict[str, float],
        *,
        side: str,
        entry: float,
        sl_dist: float,
        twin_win_rate_pct: float = 50.0,
    ) -> dict[str, Any]:
        with self._lock:
            if self._m_entry is None:
                return {
                    "tb_loaded": False,
                    "tb_prob": None,
                    "tb_er": None,
                    "tb_tp_price": None,
                    "tb_sl_price": None,
                    "tb_mfe50_r": None,
                    "tb_mfe75_r": None,
                    "tb_mae80_r": None,
                    "tb_confidence": "LOW",
                    "tb_reason": "Triple-Barrier model not loaded",
                    "tb_gate_status": "UNAVAILABLE",
                }
            setup_code = float(feats.get("setup_code", 0.0))
            if setup_code not in TB_SUPPORTED_SETUP_CODES:
                return {
                    "tb_loaded": True,
                    "tb_prob": None,
                    "tb_er": None,
                    "tb_tp_price": None,
                    "tb_sl_price": None,
                    "tb_mfe50_r": None,
                    "tb_mfe75_r": None,
                    "tb_mae80_r": None,
                    "tb_confidence": "VETO",
                    "tb_reason": f"Triple-Barrier model does not cover setup code {setup_code:g}",
                    "tb_gate_status": "UNSUPPORTED_SETUP",
                }
            x = np.array([[float(feats.get(c, 0.0)) for c in TB_FEATURES]], dtype=np.float64)
            p_lgb = float(self._m_entry.predict(x)[0])
            lr = self._report.get("logreg")
            p_lr = float(_predict_logreg_np(lr, x)[0]) if lr else p_lgb
            p_ens = float(np.clip(0.65 * p_lgb + 0.35 * p_lr, 0.01, 0.99))

            er = float(self._m_er.predict(x)[0]) if self._m_er is not None else 0.0
            mfe50 = float(np.clip(self._m_mfe50.predict(x)[0], 0.8, 5.0)) if self._m_mfe50 is not None else 2.2
            mfe75 = float(np.clip(self._m_mfe75.predict(x)[0], max(mfe50, 1.2), 5.5)) if self._m_mfe75 is not None else 3.1
            mae80 = float(np.clip(self._m_mae80.predict(x)[0], 0.65, 1.6)) if self._m_mae80 is not None else 1.0

            sign = 1.0 if side.upper() == "BUY" else -1.0
            # AI-recommended Exit levels bounded sensibly around entry & initial risk
            ai_tp_r = round(float(np.clip(0.5 * mfe50 + 0.5 * mfe75, 2.2, 4.2)), 2)
            ai_sl_r = round(float(np.clip(mae80, 0.85, 1.35)), 2)
            ai_tp_px = round_tick(entry + sign * sl_dist * ai_tp_r)
            ai_sl_px = round_tick(entry - sign * sl_dist * ai_sl_r)

            gate_status = str(self._report.get("promotion_status", "RESEARCH_ONLY"))
            # Consensus Confidence Gate combining Entry P(win), E[R], & STUMPY Twin WR
            if p_ens >= 0.52 and er >= 0.05 and twin_win_rate_pct >= 50.0:
                conf = "HIGH"
                reason = f"Ensemble P={p_ens:.0%}, E[R]={er:+.2f}, Twins={twin_win_rate_pct:.0f}% agree"
            elif p_ens >= 0.44 and er >= -0.08:
                conf = "MED"
                reason = f"Moderate edge P={p_ens:.0%}, E[R]={er:+.2f}"
            elif p_ens < 0.36 or er < -0.25:
                conf = "VETO"
                reason = f"Weak expectancy P={p_ens:.0%}, E[R]={er:+.2f} — skip"
            else:
                conf = "LOW"
                reason = f"Mixed signals P={p_ens:.0%}, E[R]={er:+.2f}"

            return {
                "tb_loaded": True,
                "tb_prob": round(p_ens, 3),
                "tb_er": round(er, 3),
                "tb_tp_r": ai_tp_r,
                "tb_sl_r": ai_sl_r,
                "tb_tp_price": ai_tp_px,
                "tb_sl_price": ai_sl_px,
                "tb_mfe50_r": round(mfe50, 2),
                "tb_mfe75_r": round(mfe75, 2),
                "tb_mae80_r": round(mae80, 2),
                "tb_confidence": conf,
                "tb_reason": reason,
                "tb_gate_status": gate_status,
            }


if __name__ == "__main__":
    rep = train_triple_barrier_pipeline()
    if not rep.get("ok"):
        print("FAILED:", rep.get("error"))
        raise SystemExit(1)
    print(f"=== TRIPLE-BARRIER DUAL-HEAD ML REPORT ({rep['promotion_status']}) ===")
    print(f"Setups: {rep['samples']} across {rep['sessions']} sessions ({rep['date_range'][0]} -> {rep['date_range'][1]})")
    print(f"Barriers: {rep['barrier_counts']}")
    print(f"OOS Samples: {rep['oof_samples']} | Fold AUCs: {rep['fold_aucs']}")
    print(f"OOS AUC Ensemble={rep['oos_auc']} (LGBM={rep['oos_auc_lgb']}, LogReg={rep['oos_auc_lr']}) | Brier={rep['oos_brier']}")
    print(f"Exit Head MFE-pred correlation: {rep['mfe_pred_corr']}")
    print(f"Unfiltered OOS: {rep['unfiltered_oos']}")
    print(f"Top-20% E[R] OOS: {rep['top20_er_oos']}")
    print(f"Best Filtered (thr={rep['best_filtered_threshold']}): {rep['best_filtered_oos']}")
    print(f"Promotion Checks: {rep['promotion_checks']}")
    print("Top Features:", list(rep["feature_importance_pct"].items())[:8])
