"""Walk-Forward Friction-Adjusted LightGBM Ranker (`engines/lgbm_ranker.py`).

Uses native `lightgbm.train()` Booster API (zero `scikit-learn` dependency, verified clean
under Windows Application Control!) trained strictly on **friction-adjusted net return
labels** after exact Kotak Neo brokerage, STT, NSE+IPFT 0.00307%, SEBI, Stamp, GST, and
0.03% slippage per leg. Includes automatic pure-NumPy fallback + thread-safe runtime scorer.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core import clock
from core.config import ROOT
from core.cost_tax_gate import CostTaxGate, load_trading_config
from core.ml_train import brier_np, fit_gbstump, predict_model, roc_auc_np

try:
    import lightgbm as _lgb  # type: ignore
    _HAS_LGBM = True
except Exception:
    _lgb = None
    _HAS_LGBM = False

RANKER_META_PATH = ROOT / "models" / "friction_ranker_latest.json"
RANKER_LGBM_PATH = ROOT / "models" / "friction_lgbm.txt"
RANKER_PATH = RANKER_META_PATH

FEAT_COLS = [
    "rvol",
    "ret3",
    "ret6",
    "vwap_dist",
    "ema_spread_atr",
    "rsi_aligned",
    "atr_pct",
    "orb_width_pct",
    "gap_pct",
    "minutes_from_open",
    "breadth_aligned",
]


def _compute_rsi14(closes: np.ndarray) -> np.ndarray:
    s = pd.Series(closes, dtype=float)
    d = s.diff()
    gain = d.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-d.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy(dtype=float)


class MarketDataBars:
    """Adapter exposing market_data.duckdb `bars_5m` (the maintained, 100+ symbol store that Sync refreshes)
    in the shape the ranker expects. Replaces the older cockpit.duckdb copy, which was stale and 50 symbols only."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path

    def load_bars_5m_hist(self) -> pd.DataFrame:
        from feeds.scrip_master import MARKET_DB_PATH, market_db_conn
        p = Path(self.db_path) if self.db_path else MARKET_DB_PATH
        if not p.exists():
            return pd.DataFrame()
        with market_db_conn(p, read_only=True) as con:
            raw = con.execute(
                """SELECT trade_date, candle_close_ist AS ts, symbol, open, high, low, close, volume FROM bars_5m
                   ORDER BY symbol, candle_close_ist"""
            ).df()
        if raw.empty:
            return raw
        from core.splits import adjust_splits
        from signals import corp_actions
        parts = []
        for sym, g in raw.groupby("symbol", sort=False):            # remove split/bonus steps so features and labels are continuous
            g = adjust_splits(g.reset_index(drop=True), corp_actions.split_map(str(sym)))
            close_by_day = g.groupby("trade_date")["close"].last()
            g = g.assign(prev_close=g["trade_date"].map(close_by_day.shift(1)))
            parts.append(g)
        df = pd.concat(parts, ignore_index=True).dropna(subset=["prev_close"]).sort_values(["trade_date", "symbol", "ts"]).reset_index(drop=True)
        return df

    def close(self) -> None:
        return None


def train_friction_adjusted_ranker(
    store: "MarketDataBars",
    *,
    cfg: dict[str, Any] | None = None,
    out_path: Path | None = None,
    symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Train expanding-window walk-forward LightGBM Booster on net return > 0 after costs."""
    tcfg = cfg or load_trading_config()
    gate = CostTaxGate(tcfg)
    df = store.load_bars_5m_hist()
    if symbols is not None:
        df = df[df["symbol"].isin(symbols)]
    if df.empty:
        return {"ok": False, "error": "No 5m history in market_data.duckdb"}

    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df["adv"] = (df["close"] >= df["prev_close"]).astype(float)
    breadth = df.groupby("ts")["adv"].mean().to_dict()

    rows = []
    for key, grp in df.groupby(["trade_date", "symbol"], sort=True):
        td = str(key[0])
        grp = grp.sort_values("ts").reset_index(drop=True)
        if len(grp) < 18:
            continue
        closes = grp["close"].to_numpy(dtype=float)
        highs = grp["high"].to_numpy(dtype=float)
        lows = grp["low"].to_numpy(dtype=float)
        vols = grp["volume"].to_numpy(dtype=float)
        ts_list = grp["ts"].tolist()
        prev_c = float(grp.iloc[0]["prev_close"]) or float(closes[0])
        open_day = float(grp.iloc[0]["open"]) or float(closes[0])

        # Safe division (no RuntimeWarning when cum_v == 0)
        cum_v = np.cumsum(vols)
        cum_pv = np.cumsum(((highs + lows + closes) / 3.0) * vols)
        vwaps = closes.copy()
        np.divide(cum_pv, cum_v, out=vwaps, where=cum_v > 0)

        s_c = pd.Series(closes, dtype=float)
        ema9 = s_c.ewm(span=9, adjust=False).mean().to_numpy(dtype=float)
        ema21 = s_c.ewm(span=21, adjust=False).mean().to_numpy(dtype=float)
        rsi = _compute_rsi14(closes)

        prev_bar_c = np.concatenate([[closes[0]], closes[:-1]])
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_bar_c), np.abs(lows - prev_bar_c)))
        atr = np.maximum(pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(dtype=float), closes * 0.001)

        orb_w = ((float(np.max(highs[:3])) - float(np.min(lows[:3]))) / max(open_day, 1.0)) * 100.0
        gap_raw = ((open_day - prev_c) / max(prev_c, 1.0)) * 100.0

        for i in range(6, len(closes) - 6, 3):
            entry = float(closes[i])
            exit_px = float(closes[i + 6])
            ts = ts_list[i]
            mins_open = float(max(0, (ts.hour * 60 + ts.minute) - (9 * 60 + 15)))
            br = float(breadth.get(ts, 0.5))
            side = "BUY" if br >= 0.5 else "SELL"
            sd = 1.0 if side == "BUY" else -1.0

            qty = max(1, int(min(gate.max_notional, 100000.0) / max(entry, 1.0)))
            rt = gate.compute_round_trip(side, entry, exit_px, qty, include_slippage=True)
            v_sma = float(np.mean(vols[max(0, i - 6) : i]))
            rvol = float(vols[i] / v_sma) if v_sma > 0 else 1.0
            ret3 = ((closes[i] - closes[i - 3]) / max(closes[i - 3], 1.0)) * 100.0 * sd
            ret6 = ((closes[i] - closes[i - 6]) / max(closes[i - 6], 1.0)) * 100.0 * sd
            vwap_dist = ((entry - vwaps[i]) / max(vwaps[i], 1.0)) * 100.0 * sd
            ema_spread = ((ema9[i] - ema21[i]) / max(atr[i], 0.01)) * sd
            rsi_al = (rsi[i] - 50.0) * sd
            atr_pct = (atr[i] / max(entry, 1.0)) * 100.0

            rows.append(
                {
                    "trade_date": td,
                    "rvol": rvol,
                    "ret3": ret3,
                    "ret6": ret6,
                    "vwap_dist": vwap_dist,
                    "ema_spread_atr": ema_spread,
                    "rsi_aligned": rsi_al,
                    "atr_pct": atr_pct,
                    "orb_width_pct": orb_w,
                    "gap_pct": gap_raw * sd,
                    "minutes_from_open": mins_open,
                    "breadth_aligned": br if side == "BUY" else (1.0 - br),
                    "net_ret_pct": (rt.net_pre_tax_pnl / max(entry * qty, 1.0)) * 100.0,
                    "y": 1.0 if rt.net_pre_tax_pnl > 0 else 0.0,
                }
            )

    ds = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
    if len(ds) < 120:
        return {"ok": False, "error": f"Insufficient samples ({len(ds)})"}

    # 3-fold expanding-window chronological walk-forward validation
    dates = sorted(ds["trade_date"].unique())
    n_folds = 3
    splits = np.linspace(int(len(dates) * 0.45), len(dates), n_folds + 1, dtype=int)

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 60,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 3.0,
        "verbosity": -1,
        "num_threads": 4,
        "seed": 42,
    }

    oof_p: list[float] = []
    oof_y: list[float] = []
    oof_r: list[float] = []
    fold_aucs: list[float] = []
    backend = "numpy_gbstump"

    for f in range(n_folds):
        tr_end = dates[splits[f] - 1]
        va_start = dates[splits[f]]
        va_end = dates[splits[f + 1] - 1]
        tr = ds[ds["trade_date"] <= tr_end]
        va = ds[(ds["trade_date"] >= va_start) & (ds["trade_date"] <= va_end)]
        if len(tr) < 100 or len(va) < 20 or tr["y"].nunique() < 2 or va["y"].nunique() < 2:
            continue
        X_tr, y_tr = tr[FEAT_COLS].to_numpy(dtype=float), tr["y"].to_numpy(dtype=float)
        X_va, y_va = va[FEAT_COLS].to_numpy(dtype=float), va["y"].to_numpy(dtype=float)

        if _HAS_LGBM:
            dtr = _lgb.Dataset(X_tr, label=y_tr, feature_name=FEAT_COLS)
            dva = _lgb.Dataset(X_va, label=y_va, reference=dtr, feature_name=FEAT_COLS)
            bst = _lgb.train(
                lgb_params,
                dtr,
                num_boost_round=250,
                valid_sets=[dva],
                callbacks=[_lgb.early_stopping(25, verbose=False)],
            )
            pv = np.asarray(bst.predict(X_va), dtype=float)
            backend = "lightgbm_native"
        else:
            tp = fit_gbstump(X_tr, y_tr, n_rounds=35, lr=0.10, l2=8.0, min_leaf=25)
            pv = predict_model(tp, X_va)

        fold_aucs.append(round(roc_auc_np(y_va, pv), 3))
        oof_p.extend(pv.tolist())
        oof_y.extend(y_va.tolist())
        oof_r.extend(va["net_ret_pct"].tolist())

    if not oof_y:
        return {"ok": False, "error": "Walk-forward folds had insufficient data"}

    p_arr = np.array(oof_p, dtype=float)
    y_arr = np.array(oof_y, dtype=float)
    r_arr = np.array(oof_r, dtype=float)

    auc = round(roc_auc_np(y_arr, p_arr), 3)
    brier = round(brier_np(y_arr, p_arr), 3)
    cut20 = float(np.quantile(p_arr, 0.80))
    cut10 = float(np.quantile(p_arr, 0.90))
    all_ret = round(float(r_arr.mean()), 4)
    top20_ret = round(float(r_arr[p_arr >= cut20].mean()), 4)
    top10_ret = round(float(r_arr[p_arr >= cut10].mean()), 4)

    # Fit final model on full historical dataset
    X_all, y_all = ds[FEAT_COLS].to_numpy(dtype=float), ds["y"].to_numpy(dtype=float)
    lgbm_file = ""
    params = None
    importances: dict[str, float] = {}

    if _HAS_LGBM:
        dall = _lgb.Dataset(X_all, label=y_all, feature_name=FEAT_COLS)
        final_bst = _lgb.train(lgb_params, dall, num_boost_round=140)
        RANKER_LGBM_PATH.parent.mkdir(parents=True, exist_ok=True)
        final_bst.save_model(str(RANKER_LGBM_PATH))
        lgbm_file = str(RANKER_LGBM_PATH)
        gains = final_bst.feature_importance(importance_type="gain")
        tot_g = float(np.sum(gains)) or 1.0
        importances = {
            c: round((float(g) / tot_g) * 100.0, 1)
            for c, g in sorted(zip(FEAT_COLS, gains), key=lambda x: x[1], reverse=True)
        }
    else:
        params = fit_gbstump(X_all, y_all, n_rounds=35, lr=0.10, l2=8.0, min_leaf=25)

    now = clock.now_ist_or_none()
    payload: dict[str, Any] = {
        "backend": backend,
        "trained_at_ist": now.isoformat() if now is not None else None,
        "feature_cols": FEAT_COLS,
        "universe_symbols": sorted(set(symbols)) if symbols is not None else sorted(df["symbol"].unique().tolist()),
        "lgbm_model_path": lgbm_file,
        "samples": len(ds),
        "sessions": len(dates),
        "date_range": [dates[0], dates[-1]],
        "oof_samples": len(y_arr),
        "fold_aucs": fold_aucs,
        "oos_auc": auc,
        "oos_brier": brier,
        "oos_all_avg_net_ret_pct": all_ret,
        "oos_top20_avg_net_ret_pct": top20_ret,
        "oos_top10_avg_net_ret_pct": top10_ret,
        "feature_importance_pct": importances,
    }
    if params is not None:
        payload["params"] = params

    p_out = Path(out_path) if out_path else RANKER_META_PATH
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"ok": True, **payload}


class FrictionRanker:
    """Thread-safe live runtime scorer for Phase 1 Trade Cards."""

    def __init__(self, meta_path: Path | None = None, universe_symbols: list[str] | None = None):
        self.meta_path = Path(meta_path) if meta_path else RANKER_META_PATH
        self.universe_symbols = set(universe_symbols) if universe_symbols is not None else None
        self._lock = threading.RLock()
        self._booster = None
        self._params = None
        self._meta: dict[str, Any] = {}
        self.reload()

    def reload(self) -> bool:
        if not self.meta_path.exists():
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if self.universe_symbols is not None and set(meta.get("universe_symbols", [])) != self.universe_symbols:
                with self._lock:
                    self._meta = {
                        "universe_compatible": False,
                        "error": "Model universe differs from the active universe; retrain required.",
                    }
                    self._booster = None
                    self._params = None
                return False
            if meta.get("feature_cols") != FEAT_COLS:
                with self._lock:
                    self._meta = {
                        "feature_compatible": False,
                        "error": "Model feature contract differs from runtime; retrain required.",
                    }
                    self._booster = None
                    self._params = None
                return False
            booster = None
            params = meta.get("params")
            lgb_p = meta.get("lgbm_model_path")
            if _HAS_LGBM and lgb_p and Path(lgb_p).exists():
                booster = _lgb.Booster(model_file=str(lgb_p))
            with self._lock:
                self._meta = {**meta, "universe_compatible": True}
                self._booster = booster
                self._params = params
            return bool(booster is not None or params is not None)
        except Exception:
            return False

    def score(
        self,
        *,
        rvol: float,
        ret3: float,
        vwap_dist: float,
        gap_pct: float,
        breadth_aligned: float,
        ret6: float = 0.0,
        ema_spread_atr: float = 0.0,
        rsi_aligned: float = 0.0,
        atr_pct: float = 0.5,
        orb_width_pct: float = 0.8,
        minutes_from_open: float = 60.0,
    ) -> float | None:
        with self._lock:
            booster = self._booster
            params = self._params
            cols = list(self._meta.get("feature_cols", FEAT_COLS))
        if booster is None and params is None:
            return None
        fmap = {
            "rvol": rvol,
            "ret3": ret3,
            "ret6": ret6,
            "vwap_dist": vwap_dist,
            "ema_spread_atr": ema_spread_atr,
            "rsi_aligned": rsi_aligned,
            "atr_pct": atr_pct,
            "orb_width_pct": orb_width_pct,
            "gap_pct": gap_pct,
            "minutes_from_open": minutes_from_open,
            "breadth_aligned": breadth_aligned,
        }
        X = np.array([[float(fmap.get(c, 0.0)) for c in cols]], dtype=float)
        try:
            if booster is not None:
                return round(float(booster.predict(X)[0]), 3)
            return round(float(predict_model(params, X)[0]), 3)
        except Exception:
            return None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": bool(self._booster is not None or self._params is not None),
                "universe_compatible": self._meta.get("universe_compatible", False),
                "error": self._meta.get("error", ""),
                "backend": self._meta.get("backend", "none"),
                "oos_auc": self._meta.get("oos_auc"),
                "samples": self._meta.get("samples", 0),
                "features": len(self._meta.get("feature_cols", [])),
            }
