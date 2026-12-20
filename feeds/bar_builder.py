"""Thread-safe tick-to-1m-bar builder with VWAP accumulation and 5m rollup."""
from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

import pandas as pd
import pytz

from core.clock import IST, now_ist_or_none

_IST_TZ = pytz.timezone(IST)


class BarBuilder:
    def __init__(self, symbols: list[str], source: str = "SIM"):
        self._lock = threading.RLock()
        self.source = source
        self.symbols = list(symbols)
        self._bars: dict[str, list[dict[str, Any]]] = {s: [] for s in symbols}
        self._ltp: dict[str, float] = {}
        self._prev_close: dict[str, float] = {}
        self._last_cum_vol: dict[str, float] = {}
        self._last_ts: dict[str, datetime] = {}
        self.dirty_bars: list[dict[str, Any]] = []
        self.tick_count = 0

    def reset(self, source: str) -> None:
        with self._lock:
            self.source = source
            self._bars = {s: [] for s in self.symbols}
            self._last_cum_vol.clear()
            self.dirty_bars.clear()
            self.tick_count = 0

    def set_prev_close(self, symbol: str, price: float) -> None:
        with self._lock:
            self._prev_close[symbol] = float(price)

    def seed_bars(self, symbol: str, bars: list[dict[str, Any]], prev_close: float | None = None) -> None:
        with self._lock:
            self._bars[symbol] = list(bars)
            if bars:
                self._ltp[symbol] = float(bars[-1]["close"])
                self._last_ts[symbol] = bars[-1]["ts"]
            if prev_close is not None:
                self._prev_close[symbol] = float(prev_close)

    def on_tick(
        self,
        symbol: str,
        price: float,
        cum_volume: float | None = None,
        vol_delta: float | None = None,
        ts: datetime | None = None,
    ) -> None:
        if price <= 0:
            return
        raw_ts = ts if ts is not None else now_ist_or_none()
        if raw_ts is None:
            # Strict guardrail: never timestamp ticks with local PC clock.
            return
        t = raw_ts.astimezone(_IST_TZ).replace(tzinfo=None) if getattr(raw_ts, "tzinfo", None) else raw_ts
        minute_ts = t.replace(second=0, microsecond=0)
        trade_date = minute_ts.strftime("%Y-%m-%d")

        with self._lock:
            if symbol not in self._bars:
                self._bars[symbol] = []

            if vol_delta is not None:
                dv = max(0.0, float(vol_delta))
            elif cum_volume is not None:
                prev_v = self._last_cum_vol.get(symbol)
                self._last_cum_vol[symbol] = float(cum_volume)
                dv = max(0.0, float(cum_volume) - prev_v) if prev_v is not None else 0.0
            else:
                dv = 0.0

            self._ltp[symbol] = float(price)
            self._last_ts[symbol] = t
            self.tick_count += 1

            arr = self._bars[symbol]
            if arr and arr[-1]["ts"] == minute_ts:
                b = arr[-1]
                b["high"] = max(b["high"], float(price))
                b["low"] = min(b["low"], float(price))
                b["close"] = float(price)
                b["volume"] += dv
                b["vwap"] = _running_vwap(arr)
            else:
                if arr:
                    self.dirty_bars.append(dict(arr[-1]))
                new_bar = {
                    "trade_date": trade_date,
                    "ts": minute_ts,
                    "symbol": symbol,
                    "open": float(price),
                    "high": float(price),
                    "low": float(price),
                    "close": float(price),
                    "volume": dv,
                    "vwap": float(price),
                    "source": self.source,
                }
                arr.append(new_bar)
                if len(arr) > 400:
                    del arr[:-400]

    def drain_dirty_bars(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.dirty_bars:
                return []
            out = list(self.dirty_bars)
            self.dirty_bars.clear()
            return out

    def snapshot_latest_bars(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(arr[-1]) for arr in self._bars.values() if arr]

    def get_ltp(self, symbol: str) -> float | None:
        with self._lock:
            return self._ltp.get(symbol)

    def get_prev_close(self, symbol: str) -> float | None:
        with self._lock:
            return self._prev_close.get(symbol)

    def get_bars_df(self, symbol: str, timeframe: str = "1m") -> pd.DataFrame:
        with self._lock:
            arr = self._bars.get(symbol, [])
            if not arr:
                return pd.DataFrame()
            df = pd.DataFrame(arr)

        if timeframe == "5m" and len(df) >= 2:
            df = df.set_index("ts")
            r = df.resample("5min").agg(
                {
                    "trade_date": "last",
                    "symbol": "last",
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                    "vwap": "last",
                    "source": "last",
                }
            ).dropna(subset=["open"]).reset_index()
            return r
        return df


def _running_vwap(bars: list[dict[str, Any]]) -> float:
    pv = 0.0
    vv = 0.0
    for b in bars:
        tp = (b["high"] + b["low"] + b["close"]) / 3.0
        v = b["volume"]
        pv += tp * v
        vv += v
    if vv > 0:
        return round(pv / vv, 2)
    return round(bars[-1]["close"], 2)
