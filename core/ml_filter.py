"""Runtime thread-safe ML Meta-Filter (pure NumPy + JSON; shadow scoring by default)."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .config import MLConfig
from .ml_train import FEATURE_COLS, build_feature_row, predict_model


class MetaFilter:
    def __init__(
        self,
        cfg: MLConfig,
        models_dir: Path,
        universe_symbols: list[str] | None = None,
    ):
        self.cfg = cfg
        self.models_dir = Path(models_dir)
        self.universe_symbols = set(universe_symbols) if universe_symbols is not None else None
        self.mode = cfg.mode if cfg.mode in ("off", "shadow", "gate") else "shadow"
        self.min_prob = float(cfg.min_prob)
        self._lock = threading.RLock()
        self._params: dict[str, Any] | None = None
        self._feature_cols = list(FEATURE_COLS)
        self._meta: dict[str, Any] = {}
        self.reload()

    def reload(self) -> bool:
        ptr = self.models_dir / "meta_filter_latest.json"
        if not ptr.exists():
            return False
        try:
            meta = json.loads(ptr.read_text(encoding="utf-8"))
            art_path = Path(meta["artifact_path"])
            if not art_path.exists():
                return False
            blob = json.loads(art_path.read_text(encoding="utf-8"))
            if self.universe_symbols is not None and set(blob.get("universe_symbols", [])) != self.universe_symbols:
                with self._lock:
                    self._params = None
                    self._meta = {
                        "universe_compatible": False,
                        "error": "Model universe differs from the active universe; retrain required.",
                    }
                return False
            with self._lock:
                self._params = blob["params"]
                self._feature_cols = list(blob.get("feature_cols", FEATURE_COLS))
                self._meta = {**meta, "universe_compatible": True}
            return True
        except Exception:
            return False

    def set_mode(self, mode: str, min_prob: float | None = None) -> tuple[bool, str]:
        m = mode.lower().strip()
        if m not in ("off", "shadow", "gate"):
            return False, "mode must be off, shadow, or gate"
        if m == "gate" and self._params is None:
            return False, "Train a local model first before enabling gate mode"
        with self._lock:
            self.mode = m
            if min_prob is not None:
                self.min_prob = max(0.1, min(0.95, float(min_prob)))
        return True, f"ML mode={self.mode}, threshold={self.min_prob:.2f}"

    def score_features(self, feat_row: dict[str, float]) -> float | None:
        with self._lock:
            if self.mode == "off" or self._params is None:
                return None
            cols = self._feature_cols
            params = self._params
        try:
            X = np.array([[float(feat_row.get(c, 0.0)) for c in cols]], dtype=float)
            p = float(predict_model(params, X)[0])
            return round(p, 3)
        except Exception:
            return None

    def score_signal(
        self,
        *,
        side: str,
        setup: str,
        score: float,
        metrics: dict[str, Any],
        minutes_from_open: float,
        breadth_ratio: float,
    ) -> float | None:
        if not metrics:
            return None
        row = build_feature_row(
            side=side,
            setup=setup,
            score=score,
            rvol=float(metrics.get("rvol", 1.0)),
            rsi=float(metrics.get("rsi", 50.0)),
            close=float(metrics.get("ltp", 0.0)),
            vwap=float(metrics.get("vwap", 0.0)),
            ema9=float(metrics.get("ema9", 0.0)),
            ema21=float(metrics.get("ema21", 0.0)),
            atr=float(metrics.get("atr", 0.0)),
            orb_high=float(metrics.get("orb_high", 0.0)),
            orb_low=float(metrics.get("orb_low", 0.0)),
            open_day=float(metrics.get("open", 0.0)),
            prev_close=float(metrics.get("prev_close", 0.0)),
            minutes_from_open=minutes_from_open,
            breadth_ratio=breadth_ratio,
        )
        return self.score_features(row)

    def should_allow(self, prob: float | None) -> tuple[bool, str]:
        with self._lock:
            mode = self.mode
            thr = self.min_prob
        if mode != "gate" or prob is None:
            return True, "ok"
        if prob < thr:
            return False, f"ML veto ({prob * 100:.0f}% < {thr * 100:.0f}%)"
        return True, "ok"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._params is not None,
                "mode": self.mode,
                "min_prob": self.min_prob,
                "meta": self._meta,
            }
