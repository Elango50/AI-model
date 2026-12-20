"""Offline configured-universe intraday tick simulator (purely local, zero network needed)."""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import Any

import pytz

from core.clock import IST, now_ist
from core.config import SimulatorConfig, UniverseItem
from core.indicators import round_tick

_IST_TZ = pytz.timezone(IST)


class NiftySimulator:
    def __init__(self, universe: list[UniverseItem], cfg: SimulatorConfig, seed: int = 42):
        self.universe = list(universe)
        self.cfg = cfg
        self.rng = random.Random(seed)
        self._prices: dict[str, float] = {}
        self._prev_close: dict[str, float] = {}
        self._drift: dict[str, float] = {}
        self._cursor = 0
        self._sim_minute = 0
        self._market_bias = self.rng.choice([-1.0, 1.0, 0.4, -0.4])
        self._init_state()

    def _init_state(self) -> None:
        sector_bias: dict[str, float] = {}
        for item in self.universe:
            if item.sector not in sector_bias:
                sector_bias[item.sector] = self.rng.uniform(-0.00018, 0.00022) + self._market_bias * 0.00008
            gap = self.rng.gauss(self._market_bias * 0.0018, 0.0045)
            prev = round_tick(item.base_price)
            opn = round_tick(prev * (1.0 + gap))
            self._prev_close[item.symbol] = prev
            self._prices[item.symbol] = opn
            self._drift[item.symbol] = sector_bias[item.sector] + self.rng.gauss(0.0, 0.00014)

    def seed_intraday_history(self, minutes: int = 45) -> dict[str, tuple[list[dict[str, Any]], float]]:
        """Generate realistic opening bars so indicators, VWAP, and ORB work immediately."""
        now = now_ist().astimezone(_IST_TZ).replace(second=0, microsecond=0, tzinfo=None)
        start_ts = now - timedelta(minutes=minutes)
        trade_date = now.strftime("%Y-%m-%d")
        sigma_1m = self.cfg.volatility_annual / math.sqrt(252 * 375)

        out: dict[str, tuple[list[dict[str, Any]], float]] = {}
        for item in self.universe:
            sym = item.symbol
            px = self._prices[sym]
            bars: list[dict[str, Any]] = []
            pv = 0.0
            vv = 0.0
            for i in range(minutes):
                ts = start_ts + timedelta(minutes=i)
                # U-shaped intraday volume profile + occasional breakout burst
                u_mult = 1.8 if i < 15 else (0.9 + 0.015 * i)
                burst = self.rng.uniform(1.6, 3.0) if self.rng.random() < 0.08 else 1.0
                drift = self._drift[sym] + (0.00035 if burst > 1.8 and i >= 15 else 0.0) * (1 if self._drift[sym] >= 0 else -1)
                ret = drift + self.rng.gauss(0.0, sigma_1m * (1.25 if i < 15 else 0.95))
                o = px
                c = max(10.0, round_tick(o * math.exp(ret)))
                wick = abs(o * self.rng.gauss(0.0, sigma_1m * 0.55))
                h = round_tick(max(o, c) + wick)
                lo = round_tick(max(10.0, min(o, c) - wick))
                base_vol = max(1500.0, (2_800_000.0 / max(item.base_price, 50.0)))
                vol = round(base_vol * u_mult * burst * self.rng.uniform(0.65, 1.45), 0)
                tp = (h + lo + c) / 3.0
                pv += tp * vol
                vv += vol
                bars.append(
                    {
                        "trade_date": trade_date,
                        "ts": ts,
                        "symbol": sym,
                        "open": o,
                        "high": h,
                        "low": lo,
                        "close": c,
                        "volume": vol,
                        "vwap": round(pv / vv, 2) if vv > 0 else c,
                        "source": "SIM",
                    }
                )
                px = c
            self._prices[sym] = px
            out[sym] = (bars, self._prev_close[sym])
        self._sim_minute = minutes
        return out

    def next_pulse(self) -> list[tuple[str, float, float, datetime]]:
        """Generate a batch of ticks (symbol, price, vol_delta, ts_ist)."""
        sigma_tick = self.cfg.volatility_annual / math.sqrt(252 * 375 * 6)
        n = min(self.cfg.ticks_per_pulse, len(self.universe))
        ts = now_ist()
        ticks: list[tuple[str, float, float, datetime]] = []

        # Occasionally shift market regime gently for variety
        if self.rng.random() < 0.01:
            self._market_bias = max(-1.2, min(1.2, self._market_bias + self.rng.uniform(-0.4, 0.4)))

        for _ in range(n):
            item = self.universe[self._cursor % len(self.universe)]
            self._cursor += 1
            sym = item.symbol
            px = self._prices[sym]
            # Small occasional momentum surge so breakouts trigger during offline testing
            surge = self.rng.choice([-1.0, 1.0]) * 0.0022 if self.rng.random() < 0.04 else 0.0
            ret = self._drift[sym] * 0.25 + surge + self.rng.gauss(0.0, sigma_tick)
            new_px = max(10.0, round_tick(px * math.exp(ret)))
            self._prices[sym] = new_px
            base_vol = max(200.0, (480_000.0 / max(item.base_price, 50.0)))
            vol_delta = round(base_vol * self.rng.uniform(0.5, 2.2) * (2.6 if surge else 1.0), 0)
            ticks.append((sym, new_px, vol_delta, ts))
        return ticks
