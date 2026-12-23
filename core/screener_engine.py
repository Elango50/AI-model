"""2-Phase Nifty 100 intraday cockpit engine (5m timeframe).

Passive background thread keeps 5m OHLCV, intraday session VWAP, and ATR(14) warm
for the configured Nifty universe + NIFTY 50 Index — even while frozen in Phase 2 IN_TRADE.
"""
from __future__ import annotations

import logging
import json
import math
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytz

from engines.chronos_forecaster import forecast_p10_p50_p90
from engines.decision_policy import decide_entry, decide_exit
from engines.lgbm_ranker import FrictionRanker, RANKER_PATH, train_friction_adjusted_ranker
from engines.ollama_reflector import OllamaReflector
from engines.premarket_bias import generate_premarket_bias, load_latest_premarket_bias
from engines.stumpy_matcher import find_top_twins
from engines.triple_barrier_ml import TripleBarrierPredictor, train_triple_barrier_pipeline
from feeds.broker_bridge import KotakNeoV3Bridge, MockNifty50Feed, NIFTY_INDEX_SYM
from feeds.historical_loader import MARKET_DB_PATH, backfill_market_data, market_db_summary

from . import clock
from .config import MLConfig, ROOT, UniverseItem, kotak_creds_status, load_universe
from .cost_tax_gate import CostTaxGate, load_trading_config, round_tick
from .ml_filter import MetaFilter
from signals import corp_actions
from .state_ledger import StateLedger, indian_fy_label

IST_TZ = pytz.timezone("Asia/Kolkata")
log = logging.getLogger("copilot.engine")


class Passive5mStore:
    """Ultra-lightweight in-memory 5m candle + session VWAP + ATR(14) aggregator."""

    def __init__(self, symbols: list[str]):
        self._lock = threading.RLock()
        self.symbols = list(symbols)
        self._bars: dict[str, list[dict[str, Any]]] = {s: [] for s in symbols}
        self._ltp: dict[str, float] = {}
        self._prev_close: dict[str, float] = {}
        self._last_cum_vol: dict[str, float] = {}
        self._last_tick_mono: dict[str, float] = {}
        self.tick_count = 0

    def clear(self) -> None:
        with self._lock:
            self._bars = {s: [] for s in self.symbols}
            self._ltp.clear()
            self._prev_close.clear()
            self._last_cum_vol.clear()
            self._last_tick_mono.clear()
            self.tick_count = 0

    def seed(self, seeded: dict[str, tuple[list[dict[str, Any]], float]]) -> None:
        with self._lock:
            for sym, (bars, pc) in seeded.items():
                self._bars[sym] = list(bars)
                self._prev_close[sym] = float(pc)
                if bars:
                    self._ltp[sym] = float(bars[-1]["close"])

    def on_tick(self, symbol: str, price: float, *, vol_delta: float | None = None, cum_vol: float | None = None, ts_ist: datetime | None = None) -> None:
        if price <= 0:
            return
        now = ts_ist
        if now is None:
            n_ist = clock.now_ist_or_none()
            if n_ist is None:
                return  # Strict guardrail: never use local PC clock
            now = n_ist.astimezone(IST_TZ).replace(tzinfo=None)
        elif now.tzinfo is not None:
            now = now.astimezone(IST_TZ).replace(tzinfo=None)

        bucket = now.replace(minute=now.minute - (now.minute % 5), second=0, microsecond=0)
        with self._lock:
            if vol_delta is not None:
                dv = max(0.0, float(vol_delta))
            elif cum_vol is not None:
                prev_v = self._last_cum_vol.get(symbol)
                self._last_cum_vol[symbol] = float(cum_vol)
                dv = max(0.0, float(cum_vol) - prev_v) if prev_v is not None else 0.0
            else:
                dv = 0.0

            self._ltp[symbol] = float(price)
            self._last_tick_mono[symbol] = time.monotonic()
            self.tick_count += 1
            arr = self._bars.setdefault(symbol, [])
            if arr and arr[-1]["ts"] == bucket:
                b = arr[-1]
                b["high"] = max(b["high"], price)
                b["low"] = min(b["low"], price)
                b["close"] = float(price)
                b["volume"] += dv
                b["vwap"] = _calc_vwap(arr)
            else:
                arr.append(
                    {
                        "trade_date": bucket.strftime("%Y-%m-%d"),
                        "ts": bucket,
                        "symbol": symbol,
                        "open": float(price),
                        "high": float(price),
                        "low": float(price),
                        "close": float(price),
                        "volume": dv,
                        "vwap": float(price),
                    }
                )
                if len(arr) > 120:
                    del arr[:-120]

    def ltp(self, symbol: str) -> float | None:
        with self._lock:
            return self._ltp.get(symbol)

    def metrics(self, symbol: str) -> dict[str, Any]:
        with self._lock:
            arr = self._bars.get(symbol, [])
            if not arr:
                return {}
            bars = list(arr)
            pc = self._prev_close.get(symbol, bars[0]["open"])
            last_tick_mono = self._last_tick_mono.get(symbol)
        n = len(bars)
        closes = np.array([b["close"] for b in bars], dtype=float)
        highs = np.array([b["high"] for b in bars], dtype=float)
        lows = np.array([b["low"] for b in bars], dtype=float)
        vols = np.array([b["volume"] for b in bars], dtype=float)
        ltp = float(closes[-1])
        vwap = float(bars[-1].get("vwap", ltp))

        # ATR(14)
        prev_c = np.concatenate([[closes[0]], closes[:-1]])
        tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr_series = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy(dtype=float)
        atr = max(float(atr_series[-1]), ltp * 0.001)

        # Volume ratios use the last COMPLETED bar (models were trained on completed bars; the bar still forming
        # holds only a fraction of its volume and would read ~0 for the first minutes of every bucket).
        k = n - 1
        if n >= 2:
            now_i = clock.now_ist_or_none()
            if now_i is not None:
                now_naive = now_i.astimezone(IST_TZ).replace(tzinfo=None)
                if bars[-1]["ts"] + timedelta(minutes=5) > now_naive:
                    k = n - 2
        avg_v = float(np.mean(vols[max(0, k - 14):k])) if k >= 5 else float(np.mean(vols[:k + 1]))
        rvol = float(vols[k] / avg_v) if avg_v > 0 else 1.0
        rank_avg_v = float(np.mean(vols[k - 6:k])) if k >= 6 else 0.0
        rank_rvol = float(vols[k] / rank_avg_v) if rank_avg_v > 0 else 1.0
        tb_avg_v = float(np.mean(vols[max(0, k - 9):k + 1]))
        tb_rvol = float(vols[k] / tb_avg_v) if tb_avg_v > 0 else 1.0

        # Prior completed 5m swing low/high (for +1.5R trailing SL prompt)
        prior_low = float(bars[-2]["low"]) if n >= 2 else float(lows[-1])
        prior_high = float(bars[-2]["high"]) if n >= 2 else float(highs[-1])

        # Opening range (first 3 five-minute bars = 15m)
        orb_slice = bars[: min(3, n)]
        orb_high = max(b["high"] for b in orb_slice)
        orb_low = min(b["low"] for b in orb_slice)
        chg_pct = ((ltp - pc) / pc) * 100.0 if pc > 0 else 0.0

        # EMA 9 & 21 + RSI(14) on 5m closes (keeps live LightGBM features aligned with training!)
        s_c = pd.Series(closes, dtype=float)
        ema9 = float(s_c.ewm(span=9, adjust=False).mean().iloc[-1])
        ema21 = float(s_c.ewm(span=21, adjust=False).mean().iloc[-1])
        delta = s_c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
        rs = gain / loss.replace(0.0, np.nan)
        rsi14 = float((100.0 - (100.0 / (1.0 + rs))).fillna(50.0).iloc[-1])

        return {
            "symbol": symbol,
            "bar_ts": bars[-1]["ts"],
            "last_tick_age_s": round(max(0.0, time.monotonic() - last_tick_mono), 1) if last_tick_mono is not None else None,
            "ltp": round(ltp, 2),
            "open": round(float(bars[0]["open"]), 2),
            "prev_close": round(pc, 2),
            "chg_pct": round(chg_pct, 2),
            "vwap": round(vwap, 2),
            "atr": round(atr, 2),
            "rvol": round(rvol, 2),
            "rank_rvol": round(rank_rvol, 2),
            "tb_rvol": round(tb_rvol, 2),
            "ema9": round(ema9, 2),
            "ema21": round(ema21, 2),
            "rsi14": round(rsi14, 1),
            "rsi": round(rsi14, 1),
            "orb_high": round(orb_high, 2),
            "orb_low": round(orb_low, 2),
            "prior_5m_low": round(prior_low, 2),
            "prior_5m_high": round(prior_high, 2),
            "bars": n,
        }


def _calc_vwap(bars: list[dict[str, Any]]) -> float:
    pv = 0.0
    vv = 0.0
    for b in bars:
        tp = (b["high"] + b["low"] + b["close"]) / 3.0
        pv += tp * b["volume"]
        vv += b["volume"]
    return round(pv / vv, 2) if vv > 0 else round(bars[-1]["close"], 2)


class CoPilotEngine:
    """Nifty 100 screener, risk ledger, and gated Kotak execution engine."""

    def __init__(
        self,
        *,
        cfg: dict[str, Any] | None = None,
        universe: list[UniverseItem] | None = None,
        sqlite_path: Path | None = None,
        capital_settings_path: Path | None = None,
        feed_mode: str = "MOCK",
    ):
        self.cfg = cfg or load_trading_config()
        self.capital_settings_path = capital_settings_path or (ROOT / "data" / "capital_settings.json")
        self._load_capital_override()
        self.universe = universe or load_universe()
        self.symbols = [u.symbol for u in self.universe]
        self.sector_map = {u.symbol: u.sector for u in self.universe}
        self.gate = CostTaxGate(self.cfg)

        st_cfg = self.cfg.get("storage", {})
        db_p = sqlite_path or (ROOT / st_cfg.get("sqlite_path", "data/cockpit_state.sqlite"))
        self.ledger = StateLedger(db_p, self.cfg, gate=self.gate)

        clock.sync()
        self.candles = Passive5mStore([NIFTY_INDEX_SYM] + self.symbols)
        self.mock = MockNifty50Feed(self.universe)
        self.kotak: KotakNeoV3Bridge | None = None

        self.feed_mode = feed_mode.upper()  # MOCK | KOTAK
        self.running = False
        self._lock = threading.RLock()
        self._live_order_lock = threading.Lock()
        self._thread: threading.Thread | None = None

        disc = self.cfg.get("discipline", {})
        self.feed_stale_sec = float(disc.get("feed_stale_sec", 15))
        self.stagnation_min = float(disc.get("stagnation_minutes", 60))
        self.stagnation_min_r = float(disc.get("stagnation_min_r", 0.5))
        self.partial_warn_sec = float(disc.get("partial_fill_warn_sec", 60))

        self.last_tick_mono = time.monotonic()
        self.last_scan_mono = 0.0
        self.last_reselect_mono = 0.0
        self.last_reselect_bar_ts: datetime | None = None
        self.card_hold_sec = 300.0      # Exact 5m candle-close discipline (matches KOTAK live!)
        self.hysteresis_pts = 5.0       # Challenger must beat #5 card by +5.0 pts to swap in
        self.pinned_symbols: set[str] = set()
        self.trade_cards: list[dict[str, Any]] = []
        self.last_card_ids: set[str] = set()
        self.passive_overview: list[dict[str, Any]] = []
        self.events: deque[dict[str, str]] = deque(maxlen=80)
        self.screener_frozen = False
        self._alarm_fired_date = ""
        self._chime_seq = 0
        self._last_chime = ""
        self.open_sl_orders: set[str] = set()
        ol_cfg = self.cfg.get("ollama", {})
        self.reflector = OllamaReflector(
            base_url=ol_cfg.get("base_url", "http://127.0.0.1:11434"),
            model=ol_cfg.get("model", "qwen3:4b"),
            keep_alive=ol_cfg.get("keep_alive", "2m"),
            timeout_sec=float(ol_cfg.get("timeout_sec", 20.0)),
        )
        self.premarket = load_latest_premarket_bias()
        self._bias_map = {r["symbol"]: r for r in self.premarket.get("stocks_in_play", [])}
        self._hist_closes_cache: dict[str, np.ndarray] = {}
        self.ranker = FrictionRanker(universe_symbols=self.symbols)
        self.tb_ml = TripleBarrierPredictor(universe_symbols=self.symbols)
        self.meta_filter = MetaFilter(MLConfig(mode="shadow"), ROOT / "models", universe_symbols=self.symbols)
        self.live_orders_armed = False
        self.candle_source = "MOCK"
        self._seeded_session_date = ""
        self.ca_skipped: dict[str, str] = {}
        # Intraday AUTO hooks (wired by app.main). Defaults keep AUTO off, e.g. in tests.
        self.auto_mode_fn: Callable[[], bool] = lambda: False
        self.auto_audit_fn: Callable[..., None] = lambda action, detail, ok=True: None
        self.auto_off_fn: Callable[[str], None] = lambda why: None
        self._auto_last_bucket: datetime | None = None

        self._load_hist_closes_cache()
        if self.feed_mode == "MOCK":
            self.candles.seed(self.mock.seed_5m_history(bars_count=20))
            self.last_tick_mono = time.monotonic()
        self._evaluate_phase1(force=True)
        self._log(
            "OK",
            "BOOT",
            f"Prod 2-Phase Co-Pilot ready (twins={len(self._hist_closes_cache)}, "
            f"ranker={self.ranker.status()['backend']}, LIVE=DISARMED)",
        )

    def _load_capital_override(self) -> None:
        if not self.capital_settings_path.exists():
            return
        try:
            data = json.loads(self.capital_settings_path.read_text(encoding="utf-8"))
            capital = float(data["total_capital"])
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Unable to load persisted capital setting: {exc}") from exc
        if not math.isfinite(capital) or not 1_000 <= capital <= 100_000_000:
            raise RuntimeError("Persisted capital must be between ₹1,000 and ₹10,00,00,000")
        self.cfg.setdefault("capital", {})["total_capital"] = capital

    def capital_profile(self) -> dict[str, float]:
        capital = float(self.gate.capital)
        leverage = float(self.gate.max_leverage)
        risk = float(self.gate.max_risk_inr)
        return {
            "capital": capital,
            "max_leverage": leverage,
            "max_notional": capital * leverage,
            "max_risk_per_trade": risk,
            "risk_pct_of_capital": (risk / capital) * 100.0,
        }

    def set_capital(self, capital: float) -> dict[str, float]:
        value = float(capital)
        if not math.isfinite(value) or not 1_000 <= value <= 100_000_000:
            raise ValueError("Capital must be between ₹1,000 and ₹10,00,00,000")
        state = self.ledger.get_state()
        if state["phase"] == "IN_TRADE":
            raise ValueError("Capital cannot be changed while a position is open")

        self.capital_settings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.capital_settings_path.with_suffix(self.capital_settings_path.suffix + ".tmp")
        tmp.write_text(json.dumps({"total_capital": value}, indent=2), encoding="utf-8")
        tmp.replace(self.capital_settings_path)

        with self._lock:
            self.cfg.setdefault("capital", {})["total_capital"] = value
            self.gate.capital = value
            self.gate.max_notional = value * self.gate.max_leverage
        if clock.status()["synced"]:
            self._evaluate_phase1(force=True, ignore_hold=True)
        else:
            self._log("WARN", "CAPITAL", "Capital saved; screener cards will refresh when verified IST time returns")
        self._log("INFO", "CAPITAL", f"Capital set to ₹{value:,.2f}; max notional ₹{value * self.gate.max_leverage:,.2f}")
        return self.capital_profile()

    def _load_hist_closes_cache(self) -> int:
        """Load real 5m historical closes from DuckDB into memory for live STUMPY twin matching."""
        if not MARKET_DB_PATH.exists():
            return 0
        from feeds.scrip_master import market_db_conn
        with market_db_conn(MARKET_DB_PATH, read_only=True) as con:
            try:
                df = con.execute(
                    "SELECT symbol, close FROM bars_5m ORDER BY symbol ASC, candle_close_ist ASC"
                ).df()
                cache: dict[str, np.ndarray] = {}
                for sym, grp in df.groupby("symbol", sort=False):
                    # Keep last ~1,200 bars (~16 sessions) per symbol for instant <5ms STUMPY matching
                    arr = grp["close"].to_numpy(dtype=np.float64)[-1200:]
                    if len(arr) >= 60:
                        cache[str(sym)] = arr
                self._hist_closes_cache = cache
                return len(cache)
            except Exception:
                return 0

    # ------------------------------------------------------------------ time helpers
    def _now_dt(self) -> datetime:
        n = clock.now_ist_or_none()
        if n is not None:
            return n.astimezone(IST_TZ).replace(tzinfo=None)
        if self.feed_mode == "MOCK":
            return datetime(2026, 12, 18, 11, 0)
        raise clock.ClockUnverified("Online IST clock unavailable — no local-time fallback permitted")

    def _time_str(self) -> str:
        return clock.hms()

    def _in_screener_window(self, dt: datetime) -> bool:
        if self.feed_mode == "MOCK":
            return True  # Allow offline demo & testing outside market hours
        if dt.weekday() >= 5:
            return False
        sess = self.cfg.get("session_ist", {})
        s_start = clock.hhmm_to_minutes(sess.get("screener_start", "09:25"))
        s_end = clock.hhmm_to_minutes(sess.get("screener_end", "14:15"))
        m = dt.hour * 60 + dt.minute
        return s_start <= m <= s_end

    def _emit_chime(self, kind: str) -> None:
        self._chime_seq += 1
        self._last_chime = kind

    def _log(self, level: str, cat: str, msg: str) -> None:
        self.events.appendleft({"ts": self._time_str(), "level": level, "cat": cat, "msg": msg})
        try:
            from ops import alerts, logging_setup
            lg = logging_setup.get("engine")
            lg.log({"CRITICAL": 50, "ERR": 40, "WARN": 30}.get(level, 20), msg, extra={"ctx": {"cat": cat}})
            if level == "CRITICAL" or cat in ("SL_FAIL", "SL_RESIZE", "LIVE_STATE", "HARD_FLAT", "ALARM", "LIVE_TRAIL"):
                alerts.send(f"engine_{cat}", msg, severity=level)
            elif level == "TRADE" or (cat in ("LIVE", "AUTO", "KOTAK") and level in ("WARN", "ERR")):
                alerts.send(f"engine_{cat}_{abs(hash(msg)) % 10**6}", msg, severity=level, min_interval=0)
        except Exception:
            pass  # logging/alerting must never break order handling

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="copilot-loop")
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.running = False
        if self.kotak:
            self.kotak.stop_streams()

    def shutdown(self) -> None:
        self.stop()
        self.ledger.close()

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self.running:
                    break
                fm = self.feed_mode
            try:
                if fm == "MOCK":
                    for sym, px, dv in self.mock.next_ticks(count=12):
                        self.candles.on_tick(sym, px, vol_delta=dv)
                    self.last_tick_mono = time.monotonic()

                now_dt = self._now_dt()
                st = self.ledger.get_state(now_dt)

                # 14:55 IST audible alarm & 15:00 IST HARD FLAT (ahead of Kotak 15:05 MIS square-off)
                sess = self.cfg.get("session_ist", {})
                m_now = now_dt.hour * 60 + now_dt.minute
                m_alarm = clock.hhmm_to_minutes(sess.get("exit_alarm", "14:55"))
                m_flat = clock.hhmm_to_minutes(sess.get("hard_flat", "15:00"))
                td = now_dt.strftime("%Y-%m-%d")
                if now_dt.weekday() < 5 and st["phase"] == "IN_TRADE":
                    if m_now >= m_alarm and self._alarm_fired_date != td:
                        self._alarm_fired_date = td
                        self._emit_chime("EXIT_ALARM")
                        self._log("ERR", "ALARM", "14:55 IST EXIT ALARM — Flatten MIS before Kotak 15:05 square-off!")
                    if m_now >= m_flat:
                        self._log("ERR", "HARD_FLAT", "15:00 IST HARD FLAT — auto-exiting open MIS position!")
                        pos = st.get("active_position")
                        if pos and pos.get("mode") in ("LIVE", "EXTERNAL_SYNC"):
                            ok, result = self.live_exit(reason="AUTO_HARD_FLAT_1500")
                            if not ok:
                                self._log("ERR", "HARD_FLAT", f"Broker exit required; position remains open: {result.get('error', result)}")
                        elif pos and pos.get("mode") == "PAPER":
                            self.exit_active_trade(reason="AUTO_HARD_FLAT_1500")
                        elif pos:
                            self._log("ERR", "HARD_FLAT", f"Unsupported position mode {pos.get('mode')}; local state retained")
                        st = self.ledger.get_state(now_dt)

                # Paper-mode SL/TP auto-monitoring (keeps simulated exits realistic)
                if st["phase"] == "IN_TRADE" and st.get("active_position"):
                    pos = st["active_position"]
                    if pos.get("mode") == "PAPER":
                        ltp_p = self.candles.ltp(pos["symbol"])
                        if ltp_p and ltp_p > 0:
                            side_p = pos["side"]
                            if (side_p == "BUY" and ltp_p <= float(pos["sl_price"])) or (side_p == "SELL" and ltp_p >= float(pos["sl_price"])):
                                self.exit_active_trade(exit_price=float(pos["sl_price"]), reason="PAPER_SL")
                                st = self.ledger.get_state(now_dt)
                            elif (side_p == "BUY" and ltp_p >= float(pos["target_price"])) or (side_p == "SELL" and ltp_p <= float(pos["target_price"])):
                                self.exit_active_trade(exit_price=float(pos["target_price"]), reason="PAPER_TARGET")
                                st = self.ledger.get_state(now_dt)
                    elif (
                        pos.get("mode") in ("LIVE", "EXTERNAL_SYNC")
                        and not pos.get("execution_uncertain")
                        and (
                            (symbol_metrics := self.candles.metrics(pos["symbol"]))
                            and symbol_metrics.get("last_tick_age_s") is not None
                            and symbol_metrics["last_tick_age_s"] < self.feed_stale_sec
                        )
                    ):
                        phase2 = self._build_phase2_payload(pos, now_dt)
                        exit_action = phase2["model_exit"]["action"]
                        daily_total = float(st["realized_net_pnl"]) + float(phase2["net_pre_tax_pnl"])
                        must_exit = (
                            pos.get("execution_critical")
                            or pos.get("sl_order_rejected")
                            or daily_total <= self.ledger.daily_loss_lock
                            or exit_action in ("EXIT_TARGET", "EXIT_STAGNANT")
                            or (exit_action == "EXIT_SL" and not pos.get("hard_sl_open"))
                        )
                        if must_exit:
                            reason = (
                                "DAILY_LOSS_LOCK"
                                if daily_total <= self.ledger.daily_loss_lock
                                else "LIVE_" + exit_action
                                if exit_action.startswith("EXIT_")
                                else "LIVE_STOP_UNPROTECTED"
                            )
                            ok, result = self.live_exit(reason=reason)
                            if not ok:
                                self._log(
                                    "CRITICAL",
                                    "LIVE_EXIT",
                                    f"Automatic live exit failed; broker position remains open: {result.get('error', result)}",
                                )
                            st = self.ledger.get_state(now_dt)
                        elif exit_action.startswith("TIGHTEN_") and pos.get("hard_sl_open"):
                            new_sl = float(phase2["model_exit"]["proposed_sl"])
                            cur_sl = float(pos["sl_price"])
                            tighter = (pos["side"] == "BUY" and new_sl > cur_sl + 0.05) or (
                                pos["side"] == "SELL" and new_sl < cur_sl - 0.05
                            )
                            if tighter:
                                ok, msg = self.live_trail_sl(new_sl)
                                if not ok:
                                    self._log("ERR", "LIVE_TRAIL", msg)

                if st["phase"] == "IN_TRADE":
                    # STRICT PHASE 2 FREEZE: halt Phase 1 screener, ML & LLM for other 49 stocks!
                    self.screener_frozen = True
                else:
                    self.screener_frozen = False
                    if st["phase"] == "SCREENER" and (time.monotonic() - self.last_scan_mono >= 3.0):
                        self._evaluate_phase1(force=False)
                        self.last_scan_mono = time.monotonic()
                        self._auto_intraday_step(now_dt)
            except Exception as e:
                self._log("ERR", "LOOP", f"{type(e).__name__}: {e}")

            time.sleep(0.6)

    # ------------------------------------------------------------------ Phase 1 Screener
    def _nifty_regime(self) -> dict[str, Any]:
        m = self.candles.metrics(NIFTY_INDEX_SYM)
        if m:
            reg = "BULL" if m["ltp"] >= m["vwap"] else "BEAR"
            return {"ltp": m["ltp"], "vwap": m["vwap"], "chg_pct": m["chg_pct"], "regime": reg, "source": "INDEX"}
        # Fallback when NIFTY 50 index bar isn't available (e.g., DuckDB last-session weekend preview):
        # derive regime strictly from real 50-stock VWAP breadth without inventing a fake index price.
        above = 0
        total = 0
        chgs: list[float] = []
        for sym in self.symbols:
            sm = self.candles.metrics(sym)
            if not sm or sm.get("bars", 0) < 4:
                continue
            total += 1
            if sm["ltp"] >= sm["vwap"]:
                above += 1
            chgs.append(float(sm.get("chg_pct", 0.0)))
        if total == 0:
            return {"ltp": 0.0, "vwap": 0.0, "chg_pct": 0.0, "regime": "NEUTRAL", "breadth_pct": 0.0, "source": "NONE"}
        breadth_pct = round((above / total) * 100.0, 1)
        avg_chg = round(sum(chgs) / len(chgs), 2) if chgs else 0.0
        reg = "BULL" if breadth_pct >= 50.0 else "BEAR"
        return {"ltp": 0.0, "vwap": 0.0, "chg_pct": avg_chg, "regime": reg, "breadth_pct": breadth_pct, "source": "BREADTH_PROXY"}

    def _load_last_session_from_duckdb(self) -> tuple[str, dict[str, tuple[list[dict[str, Any]], float]]]:
        """Load the latest completed real NSE 5m session from DuckDB for weekend/pre-market preview."""
        if not MARKET_DB_PATH.exists():
            return "", {}
        from feeds.scrip_master import market_db_conn
        with market_db_conn(MARKET_DB_PATH, read_only=True) as con:
            try:
                td_row = con.execute("SELECT MAX(trade_date) FROM bars_5m").fetchone()
                last_td = str(td_row[0]) if td_row and td_row[0] else ""
                if not last_td:
                    return "", {}
                prev_row = con.execute(
                    "SELECT MAX(trade_date) FROM bars_5m WHERE trade_date < ?", [last_td]
                ).fetchone()
                prev_td = str(prev_row[0]) if prev_row and prev_row[0] else ""
                prev_closes: dict[str, float] = {}
                if prev_td:
                    pc_rows = con.execute(
                        """
                        SELECT symbol, LAST(close ORDER BY candle_close_ist) AS pc
                        FROM bars_5m WHERE trade_date = ? GROUP BY symbol
                        """,
                        [prev_td],
                    ).fetchall()
                    prev_closes = {str(r[0]): float(r[1]) for r in pc_rows if r[1] is not None}
                df = con.execute(
                    """
                    SELECT symbol, candle_close_ist, open, high, low, close, volume
                    FROM bars_5m WHERE trade_date = ?
                    ORDER BY symbol ASC, candle_close_ist ASC
                    """,
                    [last_td],
                ).df()
            except Exception:
                return "", {}

        if df.empty:
            return "", {}
        seeded: dict[str, tuple[list[dict[str, Any]], float]] = {}
        for sym, grp in df.groupby("symbol", sort=False):
            sym_s = str(sym)
            bars: list[dict[str, Any]] = []
            cum_pv = 0.0
            cum_v = 0.0
            for row in grp.itertuples(index=False):
                opn = float(row.open)
                hi = float(row.high)
                lo = float(row.low)
                cls = float(row.close)
                vol = max(0.0, float(row.volume or 0.0))
                typ = (hi + lo + cls) / 3.0
                cum_pv += typ * vol
                cum_v += vol
                vwap = (cum_pv / cum_v) if cum_v > 0 else cls
                close_ts = pd.Timestamp(row.candle_close_ist).to_pydatetime().replace(tzinfo=None)
                bars.append(
                    {
                        "trade_date": last_td,
                        "ts": close_ts - timedelta(minutes=5),
                        "symbol": sym_s,
                        "open": opn,
                        "high": hi,
                        "low": lo,
                        "close": cls,
                        "volume": vol,
                        "vwap": vwap,
                    }
                )
            if bars:
                pc = prev_closes.get(sym_s, bars[0]["open"])
                seeded[sym_s] = (bars, pc)
        return last_td, seeded

    def _current_5m_bucket(self) -> datetime:
        n = self._now_dt()
        return n.replace(minute=n.minute - (n.minute % 5), second=0, microsecond=0)

    def _update_cards_in_place(self) -> None:
        """Update live LTP & Max-Chase status on pinned cards WITHOUT reordering or swapping."""
        for card in self.trade_cards:
            ltp = self.candles.ltp(card["symbol"])
            if not ltp or ltp <= 0:
                continue
            card["live_ltp"] = round(ltp, 2)
            mc = float(card.get("max_chase_price", ltp))
            if card["side"] == "BUY":
                card["chase_exceeded"] = ltp > mc
            else:
                card["chase_exceeded"] = ltp < mc

    def force_rescan(self) -> dict[str, Any]:
        """Manual immediate re-selection of Top 5 Trade Cards."""
        self._evaluate_phase1(force=True, ignore_hold=True)
        return {"ok": True, "cards": len(self.trade_cards)}

    def toggle_pin(self, symbol: str) -> dict[str, Any]:
        sym = symbol.upper()
        if sym in self.pinned_symbols:
            self.pinned_symbols.discard(sym)
            pinned = False
        else:
            self.pinned_symbols.add(sym)
            pinned = True
        for c in self.trade_cards:
            if c["symbol"] == sym:
                c["pinned"] = pinned
        return {"ok": True, "symbol": sym, "pinned": pinned, "pinned_symbols": sorted(self.pinned_symbols)}

    def _seconds_to_next_5m_close(self) -> int:
        n = self._now_dt()
        rem_min = 4 - (n.minute % 5)
        rem_sec = 60 - n.second
        if rem_sec == 60:
            rem_sec = 0
            rem_min = (5 - (n.minute % 5)) % 5
        return max(0, rem_min * 60 + rem_sec)

    def _evaluate_phase1(self, *, force: bool = False, ignore_hold: bool = False) -> None:
        now_dt = self._now_dt()
        st = self.ledger.get_state(now_dt)
        if st["phase"] != "SCREENER":
            self.screener_frozen = (st["phase"] == "IN_TRADE")
            return

        # Strict completed 5m candle-close discipline for BOTH live KOTAK and MOCK
        cur_bucket = self._current_5m_bucket()
        should_reselect = force or ignore_hold or (not self.trade_cards) or (self.last_reselect_bar_ts != cur_bucket)

        if not should_reselect:
            # Keep cards completely stable in-place, updating live LTP & chase warning only!
            self._update_cards_in_place()
            return

        nifty = self._nifty_regime()
        regime = nifty["regime"]
        in_win = self._in_screener_window(now_dt)
        overview: list[dict[str, Any]] = []
        cards: list[dict[str, Any]] = []
        metrics_by_symbol = {
            sym: m
            for sym in self.symbols
            if (m := self.candles.metrics(sym)) and m.get("bars", 0) >= 4
        }
        aligned_metrics = [
            m for m in metrics_by_symbol.values()
            if m.get("bar_ts") == cur_bucket
            and m.get("last_tick_age_s") is not None
            and m["last_tick_age_s"] <= self.feed_stale_sec
        ]
        breadth_adv = (
            sum(float(m.get("chg_pct", 0.0)) >= 0.0 for m in aligned_metrics) / len(aligned_metrics)
            if aligned_metrics else 0.5
        )
        breadth_vwap = (
            sum(float(m["ltp"]) >= float(m["vwap"]) for m in aligned_metrics) / len(aligned_metrics)
            if aligned_metrics else 0.5
        )

        for sym in self.symbols:
            m = metrics_by_symbol.get(sym)
            if not m:
                continue
            overview.append(
                {
                    "symbol": sym,
                    "sector": self.sector_map.get(sym, ""),
                    "ltp": m["ltp"],
                    "chg_pct": m["chg_pct"],
                    "vwap": m["vwap"],
                    "atr": m["atr"],
                    "rvol": m["rvol"],
                }
            )
            if not in_win and not force and not self.candle_source.startswith("DUCKDB_LAST_SESSION:"):
                continue
            ca = corp_actions.status(sym)
            if ca["block"]:                       # split/bonus/demerger near: levels re-based, history not comparable
                self.ca_skipped[sym] = ca["reasons"][0]
                continue
            self.ca_skipped.pop(sym, None)

            # Long + Short MIS aligned with live Nifty 50 VWAP regime
            side = ""
            setup = ""
            score = 0.0
            entry = m["ltp"]
            atr = m["atr"]
            sl_dist = max(atr * 1.40, entry * 0.0055)
            tp_dist = sl_dist * 2.60  # Parity with EVENT_ORB_VWAP_EOD Triple-Barrier training (>=2.2:1 net R:R)

            if regime == "BULL" and m["ltp"] >= m["vwap"] * 0.999 and m["ema9"] >= m["ema21"] * 0.999:
                side = "BUY"
                setup = "ORB_VWAP_LONG" if m["ltp"] >= m["orb_high"] * 0.999 else "TREND_LONG"
                score = 62.0 + min(20.0, max(0.0, (m["rvol"] - 0.8) * 12.0)) + min(12.0, abs(m["chg_pct"]) * 5.0)
                sl = round_tick(entry - sl_dist)
                tp = round_tick(entry + tp_dist)
            elif regime == "BEAR" and m["ltp"] <= m["vwap"] * 1.001 and m["ema9"] <= m["ema21"] * 1.001:
                side = "SELL"
                setup = "ORB_VWAP_SHORT" if m["ltp"] <= m["orb_low"] * 1.001 else "TREND_SHORT"
                score = 62.0 + min(20.0, max(0.0, (m["rvol"] - 0.8) * 12.0)) + min(12.0, abs(m["chg_pct"]) * 5.0)
                sl = round_tick(entry + sl_dist)
                tp = round_tick(entry - tp_dist)
            else:
                continue

            gate_res = self.gate.evaluate_trade(sym, side, entry, sl, tp, atr)
            if not gate_res.approved:
                continue

            bias_info = self._bias_map.get(sym, {})
            if bias_info.get("bias") == ("LONG" if side == "BUY" else "SHORT"):
                score += 6.0

            card = {
                **gate_res.to_dict(),
                "sector": self.sector_map.get(sym, ""),
                "setup": setup,
                "score": round(min(98.0, score), 1),
                "rvol": m["rvol"],
                "vwap": m["vwap"],
                "chg_pct": m["chg_pct"],
                "premarket_bias": bias_info.get("bias", "NEUTRAL"),
            }
            cards.append(card)

        # Hysteresis + Manual Pin: pinned cards ALWAYS stay locked; unpinned stay unless beaten by +5.0 pts
        cand_by_key = {f"{c['symbol']}:{c['side']}": c for c in cards}
        kept: list[dict[str, Any]] = []
        if self.trade_cards:
            for old in self.trade_cards:
                sym_o = old["symbol"]
                k = f"{sym_o}:{old['side']}"
                if sym_o in self.pinned_symbols:
                    # Keep pinned card verbatim (updated in place) even across 5m closes
                    kept.append(dict(cand_by_key[k]) if k in cand_by_key else dict(old))
                elif not ignore_hold and k in cand_by_key:
                    kept.append(cand_by_key[k])

        kept_keys = {f"{c['symbol']}:{c['side']}" for c in kept}
        challengers = sorted(
            [c for c in cards if f"{c['symbol']}:{c['side']}" not in kept_keys],
            key=lambda c: (c["score"], c["net_pre_tax_rr"]),
            reverse=True,
        )

        # Fill empty slots first
        while len(kept) < 5 and challengers:
            ch = challengers.pop(0)
            kept.append(ch)
            kept_keys.add(f"{ch['symbol']}:{ch['side']}")

        # Only swap out the weakest UNPINNED kept card if challenger beats it by >= hysteresis_pts
        for ch in challengers:
            unpinned_idxs = [idx for idx, kc in enumerate(kept) if kc["symbol"] not in self.pinned_symbols]
            if not unpinned_idxs:
                break
            weakest_idx = min(unpinned_idxs, key=lambda idx: kept[idx]["score"])
            if ch["score"] >= kept[weakest_idx]["score"] + self.hysteresis_pts:
                kept[weakest_idx] = ch

        top5 = kept[:5]
        self.last_reselect_mono = time.monotonic()
        self.last_reselect_bar_ts = cur_bucket

        # Enrich ONLY top 5 approved candidates (keeps CPU & RAM minimal!)
        now_dt = self._now_dt()
        mins_open = float(max(0, (now_dt.hour * 60 + now_dt.minute) - (9 * 60 + 15)))
        for card in top5:
            sym = card["symbol"]
            with self.candles._lock:
                sym_bars = list(self.candles._bars.get(sym, []))
            q_bars = [b["close"] for b in sym_bars[-10:]]
            hist_c = self._hist_closes_cache.get(sym)
            twins = (
                find_top_twins(np.array(q_bars), hist_c, horizon=6, top_k=10, side=card["side"])
                if (hist_c is not None and len(q_bars) >= 5)
                else {"twins_found": 0, "win_rate_pct": 50.0, "fwd_returns": [], "backend": "no_hist"}
            )
            bands = forecast_p10_p50_p90(
                card["entry_price"], card["atr"], card["side"],
                horizon_bars=6, twin_returns_pct=twins.get("fwd_returns"),
            )
            # Live LightGBM friction-adjusted ranker score (13 point-in-time features)
            c_now = float(sym_bars[-1]["close"]) if sym_bars else card["entry_price"]
            c_prev3 = float(sym_bars[-4]["close"]) if len(sym_bars) >= 4 else c_now
            c_prev6 = float(sym_bars[-7]["close"]) if len(sym_bars) >= 7 else c_prev3
            ret3 = ((c_now - c_prev3) / c_prev3) * 100.0 if c_prev3 > 0 else 0.0
            ret6 = ((c_now - c_prev6) / c_prev6) * 100.0 if c_prev6 > 0 else 0.0
            sign_d = 1.0 if card["side"] == "BUY" else -1.0
            vwap_dist = ((c_now - card["vwap"]) / card["vwap"]) * 100.0 if card["vwap"] > 0 else 0.0
            m_sym = self.candles.metrics(sym)
            ema_sp = ((float(m_sym.get("ema9", c_now)) - float(m_sym.get("ema21", c_now))) / max(card["atr"], 0.01)) * sign_d
            atr_pct = (card["atr"] / max(c_now, 1.0)) * 100.0
            opn_d = float(sym_bars[0]["open"]) if sym_bars else c_now
            orb_w = ((float(m_sym.get("orb_high", c_now)) - float(m_sym.get("orb_low", c_now))) / max(opn_d, 1.0)) * 100.0
            rank_p = self.ranker.score(
                rvol=float(m_sym.get("rank_rvol", card["rvol"])),
                ret3=ret3 * sign_d,
                ret6=ret6 * sign_d,
                vwap_dist=vwap_dist * sign_d,
                ema_spread_atr=ema_sp,
                rsi_aligned=(float(m_sym.get("rsi14", 50.0)) - 50.0) * sign_d,
                atr_pct=atr_pct,
                orb_width_pct=orb_w,
                gap_pct=(
                    (float(m_sym["open"]) - float(m_sym["prev_close"]))
                    / max(float(m_sym["prev_close"]), 1.0)
                    * 100.0
                    * sign_d
                ),
                minutes_from_open=mins_open,
                breadth_aligned=breadth_adv if card["side"] == "BUY" else 1.0 - breadth_adv,
            )
            # Live MetaFilter shadow score
            ml_p = self.meta_filter.score_signal(
                side=card["side"],
                setup="ORB_BRK" if "ORB" in card["setup"] else "MOMENTUM",
                score=card["score"],
                metrics=m_sym,
                minutes_from_open=mins_open,
                breadth_ratio=breadth_adv,
            )
            # Dual-Head Triple-Barrier AI/ML Entry + Dynamic Exit (20 point-in-time features)
            c_prev1 = float(sym_bars[-2]["close"]) if len(sym_bars) >= 2 else c_now
            ret1 = ((c_now - c_prev1) / c_prev1) * 100.0 if c_prev1 > 0 else 0.0
            last_b = sym_bars[-1] if sym_bars else {"open": c_now, "high": c_now, "low": c_now, "close": c_now, "volume": 0.0}
            b_hi = float(last_b["high"])
            b_lo = float(last_b["low"])
            b_op = float(last_b["open"])
            b_rng = max(b_hi - b_lo, c_now * 0.0002)
            body_hi = max(b_op, c_now)
            body_lo = min(b_op, c_now)
            vols_s = [float(b.get("volume", 0.0)) for b in sym_bars[-10:]]
            v_ma10 = sum(vols_s) / len(vols_s) if vols_s else 1.0
            v_ma3 = sum(vols_s[-3:]) / len(vols_s[-3:]) if vols_s else v_ma10
            rngs_s = [max(float(b["high"]) - float(b["low"]), 1e-4) for b in sym_bars[-10:]]
            rng_ma10 = sum(rngs_s) / len(rngs_s) if rngs_s else b_rng
            orb_h = float(m_sym.get("orb_high", c_now))
            orb_l = float(m_sym.get("orb_low", c_now))
            orb_brk_atr = ((c_now - orb_h) / max(card["atr"], 0.01)) if card["side"] == "BUY" else ((orb_l - c_now) / max(card["atr"], 0.01))
            breadth_val = breadth_vwap
            setup_code = 1.0 if "ORB" in card["setup"] else (2.0 if "VWAP" in card["setup"] else 3.0)
            tb_feats = {
                "rvol": float(m_sym.get("tb_rvol", card["rvol"])),
                "ret1_aligned": float(ret1 * sign_d),
                "ret3_aligned": float(ret3 * sign_d),
                "ret6_aligned": float(ret6 * sign_d),
                "vwap_dist_aligned": float(vwap_dist * sign_d),
                "ema_spread_atr": float(ema_sp),
                "rsi14_aligned": float((float(m_sym.get("rsi14", 50.0)) - 50.0) * sign_d),
                "atr_pct": float(atr_pct),
                "orb_width_pct": float(orb_w),
                "orb_break_atr": float(orb_brk_atr),
                "gap_aligned_pct": float(
                    (
                        (float(m_sym["open"]) - float(m_sym["prev_close"]))
                        / max(float(m_sym["prev_close"]), 1.0)
                        * 100.0
                    )
                    * sign_d
                ),
                "minutes_from_open": float(mins_open),
                "breadth_aligned": float(breadth_val if card["side"] == "BUY" else (1.0 - breadth_val)),
                "range_ratio": float(b_rng / max(rng_ma10, 1e-4)),
                "upper_wick_ratio": float((b_hi - body_hi) / b_rng),
                "lower_wick_ratio": float((body_lo - b_lo) / b_rng),
                "close_pos_in_bar": float(((c_now - b_lo) / b_rng) if card["side"] == "BUY" else ((b_hi - c_now) / b_rng)),
                "vol_trend_3_vs_10": float(v_ma3 / max(v_ma10, 1.0)),
                "setup_code": float(setup_code),
            }
            sl_dist_c = max(abs(float(card["entry_price"]) - float(card["sl_price"])), float(card["atr"]))
            tb = self.tb_ml.predict_trade(
                tb_feats,
                side=card["side"],
                entry=float(card["entry_price"]),
                sl_dist=sl_dist_c,
                twin_win_rate_pct=float(twins["win_rate_pct"]),
            )
            card.update(tb)
            entry_decision = decide_entry(card)
            card["model_decision"] = entry_decision.to_dict()
            card["twin_win_rate_pct"] = twins["win_rate_pct"]
            card["twins_found"] = twins["twins_found"]
            card["twin_backend"] = twins["backend"]
            card["p10_price"] = bands["p10_price"]
            card["p50_price"] = bands["p50_price"]
            card["p90_price"] = bands["p90_price"]
            card["band_backend"] = bands["backend"]
            card["ranker_prob"] = rank_p
            card["ml_prob"] = ml_p
            card["live_ltp"] = card["entry_price"]
            card["chase_exceeded"] = False
            card["pinned"] = sym in self.pinned_symbols

        new_ids = {f"{c['symbol']}:{c['side']}" for c in top5}
        if new_ids - self.last_card_ids and self.last_card_ids:
            self._emit_chime("NEW_CARD")
        self.last_card_ids = new_ids
        # Consensus sort: surface HIGH -> MED -> LOW -> VETO first (preserving pinned cards at top)
        conf_rank = {"HIGH": 3, "MED": 2, "LOW": 1, "VETO": 0}
        top5.sort(
            key=lambda c: (
                1 if c.get("symbol") in self.pinned_symbols else 0,
                conf_rank.get(str(c.get("tb_confidence", "LOW")), 1),
                float(c.get("tb_er") if c.get("tb_er") is not None else -0.5),
                float(c.get("model_decision", {}).get("rank_score", 0.0)),
                float(c.get("score", 0.0)),
            ),
            reverse=True,
        )
        self.trade_cards = top5
        self.passive_overview = sorted(overview, key=lambda r: abs(r["chg_pct"]), reverse=True)

    # ------------------------------------------------------------------ Phase 2 Entry / Warnings / Exit
    def _auto_intraday_step(self, now_dt: datetime) -> None:
        """AUTO: at most ONE attempt per completed 5m bar, on the best fresh approved card.
        PAPER by default; LIVE only if live orders are armed (live_enter then applies its own model/gate checks).
        Exits are the existing managers: SL/target, model exit, daily-loss lock, 15:00 hard flat. Any CRITICAL result
        switches AUTO back to MANUAL."""
        try:
            if not self.auto_mode_fn() or self.feed_mode != "KOTAK" or not self.trade_cards:
                return
            if not self._in_screener_window(now_dt):
                return
            bucket = self._current_5m_bucket()
            if self._auto_last_bucket == bucket or self.last_reselect_bar_ts != bucket:
                return                                     # act once per bar, after the cards for this bar are ranked
            self._auto_last_bucket = bucket
            if (time.monotonic() - self.last_tick_mono) >= self.feed_stale_sec:
                self.auto_audit_fn("auto.intraday.skip", "feed stale", False)
                return
            live = bool(self.live_orders_armed)
            attempts = 0
            for c in sorted(self.trade_cards, key=lambda x: x.get("score", 0), reverse=True):
                if c.get("chase_exceeded"):
                    continue
                m = self.candles.metrics(c["symbol"])
                if not m or m.get("last_tick_age_s") is None or float(m["last_tick_age_s"]) >= self.feed_stale_sec:
                    continue
                sym, side = c["symbol"], c["side"]
                if live:
                    ok, msg = self.live_enter(sym, side, float(c["sl_price"]), float(c["target_price"]))
                else:
                    ok, msg = self.paper_enter(sym, side, float(c["sl_price"]), float(c["target_price"]))
                kind = "LIVE" if live else "PAPER"
                self._log("TRADE" if ok else "WARN", "AUTO", f"AUTO {kind} {side} {sym}: {msg}")
                self.auto_audit_fn("auto.intraday.enter" if ok else "auto.intraday.skip", f"{kind} {side} {sym}: {msg}", ok)
                if "CRITICAL" in msg:
                    self.auto_off_fn(f"CRITICAL during AUTO entry: {msg}")
                    return
                if ok or live:
                    return                                  # one entry per bar; a refused LIVE order is never retried on another card
                attempts += 1
                if attempts >= 3:
                    return
        except Exception as e:  # never let AUTO take down the engine loop
            self._log("ERR", "AUTO", f"{type(e).__name__}: {e}")

    def paper_enter(self, symbol: str, side: str, sl_price: float = 0.0, target_price: float = 0.0) -> tuple[bool, str]:
        """Simulate manual click entry with 0.03% modeled click slippage into Phase 2."""
        sym = symbol.upper()
        m = self.candles.metrics(sym)
        if not m:
            return False, f"No 5m data for {sym}"
        card = next((c for c in self.trade_cards if c.get("symbol") == sym), {})
        planned = float(m["ltp"])
        slip_frac = self.gate.slippage_pct / 100.0
        actual_entry = round_tick(planned * (1.0 + slip_frac) if side.upper() == "BUY" else planned * (1.0 - slip_frac))
        atr = float(m["atr"])
        sl = sl_price if sl_price > 0 else round_tick(planned - atr * 1.15 if side.upper() == "BUY" else planned + atr * 1.15)
        tp = target_price if target_price > 0 else round_tick(planned + atr * 3.3 if side.upper() == "BUY" else planned - atr * 3.3)

        g = self.gate.evaluate_trade(sym, side.upper(), planned, sl, tp, atr)
        if g.qty < 1:
            return False, g.veto_reason or "Qty < 1 under ₹1,000 cap"

        pos = {
            "symbol": sym,
            "side": side.upper(),
            "product": "MIS",
            "mode": "PAPER",
            "qty": g.qty,
            "planned_entry": planned,
            "entry_price": actual_entry,
            "initial_sl": sl,
            "sl_price": sl,
            "target_price": tp,
            "initial_risk_inr": g.net_loss_at_sl,
            "hard_sl_open": False,
            "unfld_sz": 0,
            "max_r_seen": 0.0,
            "atr_at_entry": atr,
            "entry_ts": self._now_dt().isoformat(),
            "tb_mfe75_r": card.get("tb_mfe75_r"),
            "tb_mae80_r": card.get("tb_mae80_r"),
            "model_entry": card.get("model_decision"),
        }
        ok, msg = self.ledger.enter_trade(pos, self._now_dt(), reason=f"Paper click entry {side} {sym}")
        if ok:
            self.screener_frozen = True
            self._emit_chime("SL_MISSING")
            self._log("TRADE", "PHASE2", f"Locked into {side} {g.qty} {sym} @ ₹{actual_entry:.2f} (0.03% click slip) — Place Hard SL in Kotak Web!")
        return ok, msg

    def set_hard_sl_confirmed(self, confirmed: bool) -> dict[str, Any]:
        pos = self.ledger.update_active_position({"hard_sl_open": bool(confirmed)}, self._now_dt())
        if pos:
            self._log("OK" if confirmed else "WARN", "SL", f"Hard SL {'CONFIRMED' if confirmed else 'MISSING'} for {pos['symbol']}")
        return {"ok": pos is not None, "position": pos}

    def simulate_partial_fill(self, unfld_sz: int) -> dict[str, Any]:
        pos = self.ledger.update_active_position({"unfld_sz": max(0, int(unfld_sz))}, self._now_dt())
        return {"ok": pos is not None, "position": pos}

    def simulate_scale_in(self, extra_qty: int) -> dict[str, Any]:
        st = self.ledger.get_state(self._now_dt())
        pos = st.get("active_position")
        if not pos:
            return {"ok": False, "error": "Not in trade"}
        delta = int(extra_qty)
        if delta <= 0:
            return {"ok": False, "error": "Scale-in quantity must be positive"}
        new_qty = int(pos["qty"]) + delta
        entry = float(pos["entry_price"])
        sl = float(pos["sl_price"])
        tp = float(pos["target_price"])
        if entry * new_qty > self.gate.max_notional:
            return {"ok": False, "error": "Scale-in exceeds the 2.0x MIS notional cap"}
        rt_sl = self.gate.compute_round_trip(pos["side"], entry, sl, new_qty, include_slippage=True)
        if abs(rt_sl.net_pre_tax_pnl) > self.gate.max_risk_inr:
            return {"ok": False, "error": f"Scale-in exceeds the ₹{self.gate.max_risk_inr:.0f} net-risk cap"}
        rt_tp = self.gate.compute_round_trip(pos["side"], entry, tp, new_qty, include_slippage=True)
        if rt_tp.net_pre_tax_pnl <= 0:
            return {"ok": False, "error": "Scale-in produces no positive net target value"}
        updated = self.ledger.update_active_position({"qty": new_qty}, self._now_dt())
        self._log("WARN", "SCALE", f"Quantity changed to {new_qty} for {pos['symbol']} — risk and notional caps rechecked")
        return {"ok": True, "position": updated}

    def exit_active_trade(
        self,
        exit_price: float | None = None,
        reason: str = "MANUAL_EXIT",
        *,
        broker_confirmed: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        st = self.ledger.get_state(self._now_dt())
        pos = st.get("active_position")
        if not pos:
            return False, {"error": "No active position"}
        if pos.get("mode") != "PAPER" and not broker_confirmed:
            return False, {"error": "Broker-managed positions require a confirmed broker exit or flat-position update"}
        ltp = self.candles.ltp(pos["symbol"]) or float(pos["entry_price"])
        if exit_price is None or exit_price <= 0:
            slip = self.gate.slippage_pct / 100.0
            exit_price = round_tick(ltp * (1.0 - slip) if pos["side"] == "BUY" else ltp * (1.0 + slip))
        res = self.ledger.close_active_trade(float(exit_price), self._now_dt(), exit_reason=reason)
        tr = res["trade"]
        self.screener_frozen = (res["state"]["phase"] == "IN_TRADE")
        self._log(
            "TRADE",
            "EXIT",
            f"CLOSED {tr['symbol']} @ ₹{tr['actual_exit']:.2f} | Net Pre-Tax ₹{tr['net_pre_tax_pnl']:+.2f} | Post-Tax ₹{tr['net_post_tax_pnl']:+.2f} -> {res['state']['phase']}",
        )
        return True, res

    def _broker_net_quantity(self, symbol: str) -> int | None:
        if not self.kotak or not self.kotak.connected:
            return None
        try:
            rows = self.kotak.positions()
        except Exception as e:
            self._log("ERR", "POSITION_SYNC", f"Could not read Kotak positions: {e}")
            return None
        if not isinstance(rows, list):
            return None
        normalized = symbol.upper()
        net_total = 0
        found = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_sym = str(row.get("trdSym", "")).upper()
            if row_sym.endswith("-EQ"):
                row_sym = row_sym[:-3]
            if row_sym != normalized or str(row.get("prod", "")).upper() not in ("MIS", "BO", "CO"):
                continue
            try:
                net_total += int(float(row.get("flBuyQty") or 0)) - int(float(row.get("flSellQty") or 0))
                found = True
            except (TypeError, ValueError):
                return None
        return net_total if found else 0

    def _on_kotak_position(self, row: dict[str, Any]) -> None:
        """Auto-lock into Phase 2 on FIRST non-zero MIS/BO/CO position (even partial fills!)."""
        prod = str(row.get("prod", "")).upper()
        if prod not in ("MIS", "BO", "CO"):
            return
        trd_sym = str(row.get("trdSym", "")).upper()
        sym = trd_sym[:-3] if trd_sym.endswith("-EQ") else trd_sym
        if not sym:
            return
        fl_buy = int(float(row.get("flBuyQty") or 0))
        fl_sell = int(float(row.get("flSellQty") or 0))
        net = fl_buy - fl_sell
        now_dt = self._now_dt()
        st = self.ledger.get_state(now_dt)

        if net != 0:
            side = "BUY" if net > 0 else "SELL"
            qty = abs(net)
            avg_px = float(row.get("buyAmt") or 0) / max(fl_buy, 1) if net > 0 else float(row.get("sellAmt") or 0) / max(fl_sell, 1)
            if avg_px <= 0:
                avg_px = self.candles.ltp(sym) or 1000.0
            if st["phase"] != "IN_TRADE":
                m = self.candles.metrics(sym)
                atr = float(m.get("atr", avg_px * 0.008)) if m else avg_px * 0.008
                sl = round_tick(avg_px - atr * 1.15 if side == "BUY" else avg_px + atr * 1.15)
                tp = round_tick(avg_px + atr * 3.0 if side == "BUY" else avg_px - atr * 3.0)
                self.ledger.enter_trade(
                    {
                        "symbol": sym,
                        "side": side,
                        "product": prod,
                        "mode": "EXTERNAL_SYNC",
                        "qty": qty,
                        "planned_entry": round_tick(avg_px),
                        "entry_price": round_tick(avg_px),
                        "sl_price": sl,
                        "target_price": tp,
                        "hard_sl_open": sym in self.open_sl_orders,
                        "unfld_sz": 0,
                        "atr_at_entry": atr,
                    },
                    now_dt,
                    reason=f"Kotak Read-Only PositionUpdate ({prod} net={net})",
                )
                self._emit_chime("SL_MISSING")
            elif st["active_position"] and st["active_position"]["symbol"] == sym:
                active_pos = st["active_position"]
                sl_open = (
                    bool(active_pos.get("hard_sl_open"))
                    if active_pos.get("sl_order_id")
                    else sym in self.open_sl_orders
                )
                uncertain_exit = bool(active_pos.get("pending_exit_order_id"))
                self.ledger.update_active_position(
                    {
                        "qty": qty,
                        "hard_sl_open": sl_open,
                        "execution_uncertain": uncertain_exit,
                        "execution_critical": not sl_open or uncertain_exit,
                        "sl_order_rejected": not sl_open,
                    },
                    now_dt,
                )
        elif st["phase"] == "IN_TRADE" and st["active_position"] and st["active_position"]["symbol"] == sym:
            pos = st["active_position"]
            fill_prices: list[float] = []
            order_ids = {
                str(pos.get(key, ""))
                for key in ("entry_order_id", "pending_exit_order_id", "sl_order_id")
                if pos.get(key)
            }
            unresolved: list[str] = []
            for order_id in order_ids:
                try:
                    order_state = self.kotak.order_status(order_id) if self.kotak else {"status": "unknown"}
                    if order_state["status"] == "open":
                        self.kotak.cancel_order(order_id)
                        order_state = self.kotak.order_status(order_id)
                    if order_state["status"] in ("unknown", "open"):
                        unresolved.append(order_id)
                    elif order_state["status"] == "complete" and order_state.get("price"):
                        fill_prices.append(float(order_state["price"]))
                except Exception as e:
                    unresolved.append(order_id)
                    self._log("ERR", "FLAT_SYNC", f"Could not settle order {order_id}: {e}")
            if unresolved:
                self.ledger.update_active_position(
                    {"execution_uncertain": True, "execution_critical": True},
                    now_dt,
                )
                self._log(
                    "CRITICAL",
                    "FLAT_SYNC",
                    f"Broker reports {sym} flat but related orders are unresolved: {', '.join(unresolved)}",
                )
                return

            exit_amount = row.get("sellAmt") if pos["side"] == "BUY" else row.get("buyAmt")
            exit_qty = fl_sell if pos["side"] == "BUY" else fl_buy
            try:
                avg_exit = float(exit_amount or 0) / exit_qty if exit_qty > 0 else 0.0
            except (TypeError, ValueError):
                avg_exit = 0.0
            exit_px = avg_exit or (fill_prices[-1] if fill_prices else 0.0)
            if exit_px <= 0:
                metrics = self.candles.metrics(sym)
                exit_px = float(metrics["ltp"]) if metrics else 0.0
            if exit_px <= 0:
                self.ledger.update_active_position(
                    {"execution_uncertain": True, "execution_critical": True},
                    now_dt,
                )
                self._log("CRITICAL", "FLAT_SYNC", f"Broker reports {sym} flat but no valid exit price is available")
                return
            self.ledger.close_active_trade(exit_px, now_dt, exit_reason="KOTAK_FLAT_SYNC")

    def _on_kotak_order(self, row: dict[str, Any]) -> None:
        """Read-only order feed watcher for Hard SL confirmation & partial fills (unFldSz > 0)."""
        trd_sym = str(row.get("trdSym", "")).upper()
        sym = trd_sym[:-3] if trd_sym.endswith("-EQ") else trd_sym
        st_txt = str(row.get("ordSt", "")).lower()
        otype = str(row.get("prcTp", "") or row.get("order_type", "")).upper()
        unfld = int(float(row.get("unFldSz") or 0))
        now_dt = self._now_dt()
        st = self.ledger.get_state(now_dt)
        if st["phase"] == "IN_TRADE" and st["active_position"] and st["active_position"]["symbol"] == sym:
            pos = st["active_position"]
            order_id = str(row.get("nOrdNo", ""))
            is_entry_order = order_id == str(pos.get("entry_order_id", "")) and bool(pos.get("entry_order_id"))
            if is_entry_order and st_txt in ("complete", "traded", "filled", "cancelled", "canceled"):
                try:
                    filled_qty = max(0, int(float(row.get("fldQty") or 0)))
                except (TypeError, ValueError):
                    filled_qty = 0
                if st_txt in ("cancelled", "canceled") and filled_qty == 0:
                    if self.ledger.clear_confirmed_unfilled_entry(order_id, now_dt):
                        self.screener_frozen = False
                        self._log("INFO", "LIVE_ENTRY", f"Broker confirmed {order_id} cancelled without fills")
                    return
                if st_txt in ("complete", "traded", "filled") and filled_qty == 0:
                    filled_qty = int(pos.get("requested_qty", pos["qty"]))
                if filled_qty > 0:
                    self.ledger.update_active_position(
                        {
                            "qty": filled_qty,
                            "unfld_sz": 0,
                            "execution_uncertain": False,
                            "execution_critical": not bool(pos.get("hard_sl_open")),
                            "sl_order_rejected": not bool(pos.get("hard_sl_open")),
                        },
                        now_dt,
                    )
                    pos = self.ledger.get_state(now_dt).get("active_position") or pos
            is_position_sl = (
                otype in ("SL", "SL-M")
                and order_id == str(pos.get("sl_order_id", ""))
                and bool(pos.get("sl_order_id"))
            )
            if is_position_sl:
                sl_open = st_txt in ("open", "trigger pending", "partially filled", "partial")
                sl_rejected = st_txt.startswith("reject") or st_txt.startswith("cancel")
                if sl_open:
                    self.open_sl_orders.add(sym)
                else:
                    self.open_sl_orders.discard(sym)
                self.ledger.update_active_position(
                    {
                        "hard_sl_open": sl_open,
                        "sl_order_rejected": sl_rejected,
                        "unfld_sz": unfld,
                    },
                    now_dt,
                )
            elif otype not in ("SL", "SL-M"):
                self.ledger.update_active_position({"unfld_sz": unfld}, now_dt)
            if is_position_sl and st_txt in ("complete", "traded", "filled"):
                raw_fill = row.get("avgPrc") or row.get("prc") or pos.get("sl_price")
                try:
                    fill_px = float(raw_fill)
                    if fill_px > 0:
                        net_qty = self._broker_net_quantity(sym)
                        if net_qty == 0:
                            self.ledger.close_active_trade(fill_px, now_dt, exit_reason="KOTAK_HARD_SL")
                            self._log("TRADE", "SL", f"Broker-confirmed HARD SL fill for {sym} @ ₹{fill_px:.2f}")
                        elif net_qty is None:
                            self.ledger.update_active_position(
                                {"execution_uncertain": True, "execution_critical": True},
                                now_dt,
                            )
                            self._log("CRITICAL", "SL_SYNC", f"SL fill for {sym} confirmed, but broker position could not be reconciled")
                        elif (net_qty > 0) == (pos["side"] == "BUY"):
                            self.ledger.update_active_position(
                                {
                                    "qty": abs(net_qty),
                                    "hard_sl_open": False,
                                    "sl_order_rejected": True,
                                    "execution_critical": True,
                                    "execution_uncertain": True,
                                },
                                now_dt,
                            )
                            self._log("CRITICAL", "SL_SYNC", f"SL filled but {abs(net_qty)} {sym} shares remain; position is unprotected")
                        else:
                            self.ledger.update_active_position(
                                {"execution_uncertain": True, "execution_critical": True},
                                now_dt,
                            )
                            self._log("CRITICAL", "SL_SYNC", f"Broker position direction changed unexpectedly for {sym}; manual reconciliation required")
                except Exception as e:
                    self._log("ERR", "SL_SYNC", f"Could not reconcile confirmed SL fill for {sym}: {e}")

    def _build_phase2_payload(self, pos: dict[str, Any], now_dt: datetime) -> dict[str, Any]:
        sym = pos["symbol"]
        side = pos["side"]
        qty = int(pos["qty"])
        entry = float(pos["entry_price"])
        sl = float(pos["sl_price"])
        tp = float(pos["target_price"])
        m = self.candles.metrics(sym)
        ltp = float(m["ltp"]) if m else entry
        vwap = float(m["vwap"]) if m else entry

        rt = self.gate.compute_round_trip(side, entry, ltp, qty, include_slippage=False)
        rt_sl = self.gate.compute_round_trip(side, entry, sl, qty, include_slippage=True)
        # Keep true R-multiple anchored to INITIAL SL risk so trailing SL to BE doesn't explode R!
        sl_risk_inr = round(abs(rt_sl.net_pre_tax_pnl), 2)
        init_sl = float(pos.get("initial_sl", sl))
        init_risk_inr = float(pos.get("initial_risk_inr", 0.0))
        if init_risk_inr <= 0:
            rt_init = self.gate.compute_round_trip(side, entry, init_sl, qty, include_slippage=True)
            init_risk_inr = max(1.0, abs(rt_init.net_pre_tax_pnl))
        r_mult = round(rt.net_pre_tax_no_slip / init_risk_inr, 2)

        max_r = max(float(pos.get("max_r_seen", 0.0)), r_mult)
        if max_r > float(pos.get("max_r_seen", 0.0)):
            self.ledger.update_active_position({"max_r_seen": max_r}, now_dt)

        try:
            entry_dt = datetime.fromisoformat(pos["entry_ts"])
            if entry_dt.tzinfo is not None:
                entry_dt = entry_dt.replace(tzinfo=None)
            held_min = round(max(0.0, (now_dt - entry_dt).total_seconds() / 60.0), 1)
        except Exception:
            held_min = 0.0

        cost_be = self.gate.cost_adjusted_breakeven(side, entry, qty)
        trail_prompt = "HOLD INITIAL SL"
        active_trail = sl
        if max_r >= 1.5 and m:
            swing = m["prior_5m_low"] if side == "BUY" else m["prior_5m_high"]
            active_trail = swing
            trail_prompt = f"+1.5R HIT → Trail SL to prior 5m swing ₹{swing:.2f}"
        elif max_r >= 1.0:
            active_trail = cost_be
            trail_prompt = f"+1.0R HIT → Move SL to cost-adjusted BE ₹{cost_be:.2f}"

        exit_decision = decide_exit(
            side=side,
            entry=entry,
            ltp=ltp,
            sl=sl,
            tp=tp,
            r_multiple=r_mult,
            held_minutes=held_min,
            mfe75_r=float(pos.get("tb_mfe75_r")) if pos.get("tb_mfe75_r") is not None else None,
            mae80_r=float(pos.get("tb_mae80_r")) if pos.get("tb_mae80_r") is not None else None,
            cost_breakeven=cost_be,
            swing_stop=swing if max_r >= 1.5 and m else None,
        )

        warnings: list[dict[str, str]] = []
        # 1) Hard SL missing (RED)
        if str(pos.get("mode", "")).upper() == "LIVE" and not pos.get("hard_sl_open", False):
            warnings.append({"level": "red", "code": "NO_SL", "text": "Your protective stop-loss order is not confirmed at Kotak. Check the Kotak order book now, or exit the trade."})
        # 2) Partial fill > 60s (AMBER)
        unfld = int(pos.get("unfld_sz", 0))
        if unfld > 0:
            p_since = pos.get("partial_fill_since")
            p_age = 0.0
            if p_since:
                try:
                    p_age = (now_dt - datetime.fromisoformat(p_since).replace(tzinfo=None)).total_seconds()
                except Exception:
                    pass
            if p_age >= self.partial_warn_sec:
                warnings.append({"level": "amber", "code": "PARTIAL_FILL", "text": f"Only part of the order was filled ({unfld} shares still waiting for {int(p_age)}s). Consider cancelling the rest."})
            else:
                warnings.append({"level": "amber", "code": "PARTIAL_FILL", "text": f"Order partly filled: {unfld} shares still waiting ({int(p_age)}s)."})
        # 3) Current SL risk breach (> ₹1,000) — only warn if SL is actually worse than entry (not trailed past BE!)
        sl_worse = (side == "BUY" and sl < entry) or (side == "SELL" and sl > entry)
        if sl_worse and sl_risk_inr > self.gate.max_risk_inr:
            warnings.append({"level": "red", "code": "RISK_BREACH", "text": f"If the stop-loss is hit you would lose about ₹{sl_risk_inr:,.0f}, above your ₹{self.gate.max_risk_inr:,.0f} per-trade limit" + (" (the fill price was a little worse than planned)." if sl_risk_inr <= self.gate.max_risk_inr * 1.1 else " (the position was scaled up).")})
        # 4) VWAP cross warning
        if (side == "BUY" and ltp < vwap) or (side == "SELL" and ltp > vwap):
            warnings.append({"level": "amber", "code": "VWAP_CROSS", "text": f"{sym} has moved to the wrong side of its day-average price (VWAP ₹{vwap:.2f}) for your {'buy' if side == 'BUY' else 'sell'}. The trade idea is weakening."})
        # 5) Stagnation stop (60m without +0.5R)
        if held_min >= self.stagnation_min and max_r < self.stagnation_min_r:
            warnings.append({"level": "amber", "code": "STAGNATION", "text": f"Held {int(held_min)} minutes without making even half the risk amount in profit. Consider exiting."})
        # 6) Target/SL cancel opposite leg reminder
        if (side == "BUY" and (ltp >= tp or ltp <= sl)) or (side == "SELL" and (ltp <= tp or ltp >= sl)):
            warnings.append({"level": "red", "code": "CANCEL_OPP", "text": "TARGET/SL HIT — EXIT & CANCEL OPPOSITE LEG IN KOTAK NEO WEB!"})
        # 7) 14:55 IST alarm / 15:00 hard flat
        sess = self.cfg.get("session_ist", {})
        m_now = now_dt.hour * 60 + now_dt.minute
        if now_dt.weekday() < 5 and m_now >= clock.hhmm_to_minutes(sess.get("exit_alarm", "14:55")):
            warnings.append({"level": "red", "code": "TIME_EXIT", "text": "14:55 IST ALARM: Flatten MIS manually BEFORE Kotak 15:05 auto square-off!"})

        return {
            **pos,
            "ltp": round(ltp, 2),
            "vwap": round(vwap, 2),
            "atr": float(m["atr"]) if m else 0.0,
            "gross_pnl": rt.gross_pnl,
            "deductible_charges": rt.deductible_charges,
            "net_pre_tax_pnl": rt.net_pre_tax_no_slip,
            "est_tax_31_2": rt.est_tax_31_2,
            "net_post_tax_pnl": rt.net_post_tax_pnl,
            "sl_risk_inr": sl_risk_inr,
            "r_multiple": r_mult,
            "max_r_seen": max_r,
            "held_minutes": held_min,
            "cost_adjusted_be": cost_be,
            "active_trailing_sl": active_trail,
            "trailing_sl_prompt": trail_prompt,
            "model_exit": exit_decision.to_dict(),
            "warnings": warnings,
        }

    # ------------------------------------------------------------------ Gated LIVE Orders
    def arm_live(self, confirm_phrase: str) -> tuple[bool, str]:
        if not self.kotak or not self.kotak.connected:
            return False, "Connect Kotak Neo first before arming LIVE orders"
        if not clock.status()["synced"]:
            return False, "Online IST clock unverified — LIVE arming blocked"
        if not clock.is_market_open(
            type("S", (), {"market_open": "09:15", "market_close": "15:30"})()
        ):
            return False, "Market is closed in IST — LIVE arming blocked"
        ok, msg = self.kotak.arm_live_orders(confirm_phrase)
        if ok:
            self.live_orders_armed = True
            self._log("WARN", "LIVE", "LIVE order execution ARMED for current session")
        return ok, msg

    @property
    def live_orders_armed(self) -> bool:
        """Armed only if BOTH the engine flag and the broker bridge agree (a reconnect resets the bridge, so it can never look armed when it is not)."""
        return bool(getattr(self, "_armed", False) and getattr(self, "kotak", None) is not None
                    and getattr(self.kotak, "live_orders_armed", False))

    @live_orders_armed.setter
    def live_orders_armed(self, value: bool) -> None:
        self._armed = bool(value)

    def disarm_live(self) -> tuple[bool, str]:
        pos = self.ledger.get_state().get("active_position")
        if pos and pos.get("mode") in ("LIVE", "EXTERNAL_SYNC"):
            return False, "Cannot disarm while a broker-managed position is open; close or reconcile it first"
        self.live_orders_armed = False
        if self.kotak:
            self.kotak.disarm_live_orders()
        self._log("INFO", "LIVE", "LIVE order execution DISARMED")
        return True, "LIVE order execution DISARMED"

    def live_enter(self, symbol: str, side: str, sl_price: float, target_price: float) -> tuple[bool, str]:
        if not self._live_order_lock.acquire(blocking=False):
            return False, "Another LIVE order action is being processed; wait for its broker state"
        try:
            return self._live_enter_locked(symbol, side, sl_price, target_price)
        finally:
            self._live_order_lock.release()

    def _live_enter_locked(self, symbol: str, side: str, sl_price: float, target_price: float) -> tuple[bool, str]:
        """Strictly gated LIVE entry: Limit (`L`) entry + immediate protective `SL` order."""
        if not self.kotak or not self.kotak.connected or not self.live_orders_armed:
            return False, "LIVE ordering is DISARMED — connect Kotak Neo & confirm ENABLE_LIVE_ORDERS"
        # Hard stale-feed guardrail: NEVER send live orders on frozen market data!
        if (time.monotonic() - self.last_tick_mono) >= self.feed_stale_sec:
            return False, f"Blocked: feed is STALE (>{self.feed_stale_sec:.0f}s without live ticks)"
        now_dt = self._now_dt()
        if not self._in_screener_window(now_dt):
            return False, "Outside screener entry window (09:25–14:15 IST)"
        st = self.ledger.get_state(now_dt)
        if st["phase"] != "SCREENER":
            return False, f"Cannot place LIVE entry in phase {st['phase']}"

        sym = symbol.upper()
        side = side.upper()
        if side not in ("BUY", "SELL") or sym not in self.symbols:
            return False, "LIVE entry requires a configured NIFTY 100 symbol and BUY/SELL side"
        card = next(
            (c for c in self.trade_cards if c.get("symbol") == sym and c.get("side") == side),
            None,
        )
        if card is None:
            return False, f"{sym} {side} is not a current approved screener candidate"
        decision = card.get("model_decision") or {}
        if card.get("tb_gate_status") != "PASS" or decision.get("action") != "ENTER":
            return False, f"Model has not approved LIVE entry: {decision.get('reason', 'promoted model required')}"
        if (
            abs(float(card["sl_price"]) - float(sl_price)) > 0.05
            or abs(float(card["target_price"]) - float(target_price)) > 0.05
        ):
            return False, "LIVE entry stop/target must match the approved card levels"

        m = self.candles.metrics(sym)
        if not m:
            return False, f"No live 5m data for {sym}"
        if m.get("last_tick_age_s") is None or float(m["last_tick_age_s"]) >= self.feed_stale_sec:
            return False, f"Blocked: {sym} quote is stale; wait for a fresh symbol tick"
        # Senior-trader sizing fix: size at WORST-CASE max_chase_price so even full chase never breaches ₹1,000!
        g_ref = self.gate.evaluate_trade(sym, side.upper(), m["ltp"], sl_price, target_price, m["atr"])
        if not g_ref.approved:
            return False, f"CostTaxGate VETO: {g_ref.veto_reason}"
        g = self.gate.evaluate_trade(sym, side.upper(), g_ref.max_chase_price, sl_price, target_price, m["atr"])
        if g.qty < 1:
            return False, f"Chase-price risk veto: {g.veto_reason}"

        # Optional Ollama checklist veto strictly after CostTaxGate
        if self.cfg.get("ollama", {}).get("enabled", False):
            ov = self.reflector.checklist_veto({**g.to_dict(), "rvol": m["rvol"]})
            if ov.get("veto"):
                return False, f"Ollama veto: {ov.get('note')}"

        entry_res = self.kotak.place_limit_order(sym, side.upper(), g.qty, g_ref.max_chase_price, tag="COPILOT-IN")
        entry_status = entry_res.get("status", "uncertain")
        entry_qty = int(entry_res.get("filled_quantity", 0))
        if entry_status == "cancelled_unfilled" or (
            entry_status not in ("complete", "partial", "uncertain") and entry_qty <= 0
        ):
            return False, f"Entry not filled within 4s ({entry_res['status']}) — cancelled cleanly"

        fill_px = float(entry_res["price"])
        actual_qty = entry_qty if entry_qty > 0 else g.qty
        execution_uncertain = (
            entry_status == "uncertain"
            or (entry_status == "partial" and entry_qty <= 0)
            or entry_qty > g.qty
        )
        fill_risk = self.gate.compute_round_trip(
            side.upper(),
            fill_px,
            g.sl_price,
            actual_qty,
            include_slippage=True,
        )
        pos = {
            "symbol": sym,
            "side": side.upper(),
            "product": "MIS",
            "mode": "LIVE",
            "qty": actual_qty,
            "planned_entry": g_ref.entry_price,
            "entry_price": fill_px,
            "initial_sl": g.sl_price,
            "sl_price": g.sl_price,
            "target_price": g.target_price,
            "initial_risk_inr": abs(fill_risk.net_pre_tax_pnl),
            "entry_order_id": entry_res["order_id"],
            "sl_order_id": "",
            "hard_sl_open": False,
            "sl_order_rejected": False,
            "unfld_sz": 0,
            "requested_qty": g.qty,
            "execution_uncertain": execution_uncertain,
            "execution_critical": execution_uncertain,
            "max_r_seen": 0.0,
            "atr_at_entry": m["atr"],
            "entry_ts": now_dt.isoformat(),
            "tb_mfe75_r": card.get("tb_mfe75_r"),
            "tb_mae80_r": card.get("tb_mae80_r"),
            "model_entry": card.get("model_decision"),
        }
        if execution_uncertain:
            pos["sl_order_rejected"] = True
        entered, enter_msg = self.ledger.enter_trade(
            pos,
            now_dt,
            reason=f"LIVE entry {side} {pos['qty']} {sym} @ {fill_px}",
        )
        if not entered:
            self._log("CRITICAL", "LIVE_STATE", f"Filled LIVE entry {sym} could not be recorded: {enter_msg}")
            return False, f"CRITICAL: broker filled {sym}, but local position recording failed. Stop trading and reconcile with Kotak."

        if execution_uncertain:
            self.screener_frozen = True
            self._emit_chime("SL_MISSING")
            return True, (
                f"CRITICAL: {sym} entry order status is uncertain (order {entry_res.get('order_id')}); "
                "local state is locked for broker reconciliation. Do not submit another entry."
            )

        sl_side = "SELL" if side.upper() == "BUY" else "BUY"
        sl_oid = ""
        hard_sl_ok = False
        # Record the fill before protection is attempted so a failure cannot leave an invisible position.
        for buf in (0.002, 0.004):
            sl_lim = round_tick(g.sl_price * (1.0 - buf if sl_side == "SELL" else 1.0 + buf))
            try:
                sl_res = self.kotak.place_sl_order(sym, sl_side, pos["qty"], g.sl_price, sl_lim, tag="COPILOT-SL")
                sl_oid = sl_res["order_id"]
                hard_sl_ok = True
                self.ledger.update_active_position(
                    {
                        "sl_order_id": sl_oid,
                        "hard_sl_open": True,
                        "sl_order_rejected": False,
                    },
                    self._now_dt(),
                )
                self.open_sl_orders.add(sym)
                break
            except Exception as e:
                self._log("ERR", "SL_FAIL", f"Hard SL attempt (buf={buf:.3f}) failed for {sym}: {e}")

        if not hard_sl_ok:
            self.ledger.update_active_position(
                {
                    "sl_order_id": sl_oid,
                    "hard_sl_open": False,
                    "sl_order_rejected": True,
                    "execution_critical": True,
                },
                self._now_dt(),
            )
            self._emit_chime("SL_MISSING")
            exited, exit_result = self._live_exit_locked("EMERGENCY_EXIT_SL_FAILED")
            if exited:
                self._log("ERR", "SL_FAIL", f"Entry {sym} was emergency-exited after protective SL placement failed")
                return True, "LIVE entry filled but was emergency-exited because protective SL placement failed"
            return True, (
                f"CRITICAL: LIVE {side} {pos['qty']} {sym} filled @ ₹{fill_px:.2f}; "
                f"protective stop failed. Emergency exit not confirmed: {exit_result.get('error', exit_result)}. "
                "Position remains locked; reconcile/exit immediately."
            )

        self.screener_frozen = True
        return True, f"LIVE {side} {pos['qty']} {sym} filled @ ₹{fill_px:.2f} (protective SL accepted: {sl_oid})"

    def live_trail_sl(self, new_trigger: float) -> tuple[bool, str]:
        if not self._live_order_lock.acquire(blocking=False):
            return False, "A LIVE exit or stop update is already in progress"
        try:
            return self._live_trail_sl_locked(new_trigger)
        finally:
            self._live_order_lock.release()

    def _live_trail_sl_locked(self, new_trigger: float) -> tuple[bool, str]:
        st = self.ledger.get_state(self._now_dt())
        pos = st.get("active_position")
        if not pos:
            return False, "No active position"
        new_trig = round_tick(new_trigger)
        cur_sl = float(pos["sl_price"])
        side = pos["side"]
        # Monotonic trailing stop guard: NEVER allow widening risk!
        if (side == "BUY" and new_trig < cur_sl) or (side == "SELL" and new_trig > cur_sl):
            return False, f"Blocked: cannot widen SL ({side} cur ₹{cur_sl:.2f} -> req ₹{new_trig:.2f})"
        sl_oid = pos.get("sl_order_id", "")
        if pos.get("mode") == "PAPER":
            self.ledger.update_active_position({"sl_price": new_trig}, self._now_dt())
            return True, f"Updated paper SL to ₹{new_trig:.2f}"
        if pos.get("mode") != "LIVE" or not sl_oid or not pos.get("hard_sl_open"):
            return False, "Cannot trail a broker stop that is not confirmed open"
        if not self.kotak or not self.live_orders_armed:
            return False, "LIVE ordering is disarmed"
        m = self.candles.metrics(pos["symbol"])
        if not m or m.get("last_tick_age_s") is None or float(m["last_tick_age_s"]) >= self.feed_stale_sec:
            return False, "Cannot trail a live stop using stale symbol data"
        sl_side = "SELL" if side == "BUY" else "BUY"
        lim_px = round_tick(new_trig * (0.998 if sl_side == "SELL" else 1.002))
        self.kotak.modify_sl_order(sl_oid, new_trig, lim_px, int(pos["qty"]))
        self.ledger.update_active_position({"sl_price": new_trig}, self._now_dt())
        return True, f"Modified LIVE SL {sl_oid} -> trigger ₹{new_trig:.2f}"

    def live_exit(self, reason: str = "LIVE_EXIT") -> tuple[bool, dict[str, Any]]:
        if not self._live_order_lock.acquire(blocking=False):
            return False, {"error": "A LIVE exit or stop update is already in progress"}
        try:
            return self._live_exit_locked(reason)
        finally:
            self._live_order_lock.release()

    def _live_exit_locked(self, reason: str) -> tuple[bool, dict[str, Any]]:
        st = self.ledger.get_state(self._now_dt())
        pos = st.get("active_position")
        if not pos:
            return False, {"error": "No active position"}
        if pos.get("mode") == "PAPER":
            return self.exit_active_trade(reason=reason)
        if pos.get("mode") not in ("LIVE", "EXTERNAL_SYNC"):
            return False, {"error": f"Unsupported position mode {pos.get('mode')}; position remains locked"}
        if pos.get("execution_uncertain"):
            return False, {"error": "Broker execution is uncertain; reconcile the live order/position before another exit"}
        if not self.kotak or not self.kotak.connected or not self.live_orders_armed:
            return False, {"error": "Broker exit unavailable; keep the position locked and manage it at Kotak"}
        if time.monotonic() - self.last_tick_mono >= self.feed_stale_sec:
            return False, {"error": "Live feed is stale; refusing to price a broker exit from stale data"}
        metrics = self.candles.metrics(pos["symbol"])
        if not metrics or metrics.get("last_tick_age_s") is None or float(metrics["last_tick_age_s"]) >= self.feed_stale_sec:
            return False, {"error": "Position symbol quote is stale; refusing to price a broker exit"}
        exit_side = "SELL" if pos["side"] == "BUY" else "BUY"
        ltp = self.candles.ltp(pos["symbol"]) or float(pos["entry_price"])
        lim_px = round_tick(ltp * (1.002 if exit_side == "BUY" else 0.998))
        res = self.kotak.place_limit_order(pos["symbol"], exit_side, int(pos["qty"]), lim_px, tag="COPILOT-OUT")
        exit_status = res.get("status", "uncertain")
        if exit_status == "cancelled_unfilled":
            return False, {
                "error": "Live exit was cancelled without fills; position remains open",
                "order_id": res.get("order_id"),
                "position": pos,
            }
        if exit_status not in ("complete", "partial"):
            self.ledger.update_active_position(
                {
                    "execution_uncertain": True,
                    "execution_critical": True,
                    "pending_exit_order_id": res.get("order_id"),
                },
                self._now_dt(),
            )
            return False, {
                "error": f"Live exit status is uncertain ({exit_status}); reconcile with Kotak before retrying",
                "order_id": res.get("order_id"),
                "position": pos,
            }

        fill_px = float(res["price"])
        net_qty = self._broker_net_quantity(pos["symbol"])
        if net_qty is None:
            self.ledger.update_active_position(
                {
                    "execution_uncertain": True,
                    "execution_critical": True,
                    "pending_exit_order_id": res.get("order_id"),
                },
                self._now_dt(),
            )
            return False, {
                "error": "Exit order filled/partially filled, but broker position could not be verified; reconcile manually",
                "order_id": res.get("order_id"),
                "position": pos,
            }
        is_flat = net_qty == 0
        same_direction = net_qty > 0 if pos["side"] == "BUY" else net_qty < 0
        if not is_flat and not same_direction:
            self.ledger.update_active_position(
                {
                    "execution_uncertain": True,
                    "execution_critical": True,
                    "pending_exit_order_id": res.get("order_id"),
                },
                self._now_dt(),
            )
            return False, {
                "error": f"Broker position reversed unexpectedly ({net_qty}); manual reconciliation required",
                "order_id": res.get("order_id"),
            }

        if pos.get("sl_order_id"):
            try:
                self.kotak.cancel_order(pos["sl_order_id"])
                stop_state = self.kotak.order_status(pos["sl_order_id"])
                if stop_state["status"] not in ("cancelled", "complete"):
                    self.ledger.update_active_position(
                        {"execution_uncertain": True, "execution_critical": True},
                        self._now_dt(),
                    )
                    return False, {
                        "error": "Exit filled but protective-stop cancellation was not confirmed; position remains locked for reconciliation",
                        "order_id": res.get("order_id"),
                        "position": pos,
                    }
                if stop_state["status"] == "complete" and not is_flat:
                    self.ledger.update_active_position(
                        {"execution_uncertain": True, "execution_critical": True},
                        self._now_dt(),
                    )
                    return False, {
                        "error": "Protective stop also filled during exit; broker position requires manual reconciliation",
                        "order_id": pos.get("sl_order_id"),
                        "position": pos,
                    }
            except Exception as e:
                self._log("ERR", "CANCEL", f"Exit filled but protective-stop cancellation failed: {e}")
                self.ledger.update_active_position(
                    {"execution_uncertain": True, "execution_critical": True},
                    self._now_dt(),
                )
                return False, {
                    "error": f"Exit filled but protective-stop cancellation failed; position remains locked for reconciliation: {e}",
                    "order_id": res.get("order_id"),
                    "position": pos,
                }
        if is_flat:
            exit_price = float(stop_state["price"]) if pos.get("sl_order_id") and stop_state["status"] == "complete" and stop_state.get("price") else fill_px
            return self.exit_active_trade(exit_price=exit_price, reason=reason, broker_confirmed=True)

        remaining_qty = abs(net_qty)
        sl_side = "SELL" if pos["side"] == "BUY" else "BUY"
        trigger = float(pos["sl_price"])
        sl_limit = round_tick(trigger * (0.998 if sl_side == "SELL" else 1.002))
        try:
            replacement = self.kotak.place_sl_order(
                pos["symbol"],
                sl_side,
                remaining_qty,
                trigger,
                sl_limit,
                tag="COPILOT-SL-RESIZE",
            )
        except Exception as e:
            self.ledger.update_active_position(
                {
                    "qty": remaining_qty,
                    "sl_order_id": "",
                    "hard_sl_open": False,
                    "sl_order_rejected": True,
                    "execution_critical": True,
                },
                self._now_dt(),
            )
            self._log("CRITICAL", "SL_RESIZE", f"Partial exit left {remaining_qty} {pos['symbol']} unprotected: {e}")
            return False, {
                "error": f"Partial exit left {remaining_qty} shares without a confirmed protective stop: {e}",
                "position": self.ledger.get_state(self._now_dt()).get("active_position"),
            }
        self.ledger.update_active_position(
            {
                "qty": remaining_qty,
                "sl_order_id": replacement["order_id"],
                "hard_sl_open": True,
                "sl_order_rejected": False,
                "execution_critical": False,
                "pending_exit_order_id": None,
            },
            self._now_dt(),
        )
        self.open_sl_orders.add(pos["symbol"])
        return False, {
            "error": f"Exit partially filled; {remaining_qty} shares remain with a replacement protective stop",
            "order_id": res.get("order_id"),
            "position": self.ledger.get_state(self._now_dt()).get("active_position"),
        }

    # ------------------------------------------------------------------ Milestones 3 & 4 Actions
    def start_history_backfill(self, days: int = 365) -> dict[str, Any]:
        """Background multi-month 5m backfill from Kotak using the live session (no second login)."""
        b = self.kotak
        if b is None or not getattr(b, "connected", False):
            return {"ok": False, "error": "Kotak not connected - log in first"}
        st = getattr(self, "hist_job", None)
        if st and st.get("running"):
            return {"ok": False, "error": "A history backfill is already running", "status": st}
        from feeds import kotak_history
        end_dt = self._now_dt().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
        self.hist_job = {"running": True, "days": days, "symbol": "", "done": 0, "total": len(self.symbols), "rows": 0, "stop": False, "result": None}

        def prog(sym, i, n, rows):
            self.hist_job.update(symbol=sym, done=i, rows=rows)

        def work():
            try:
                res = kotak_history.run(b, list(self.symbols), end_dt, days, progress=prog, should_stop=lambda: self.hist_job["stop"])
            except Exception as e:
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self.hist_job.update(running=False, result=res)
            self._log("OK" if res.get("ok") else "WARN", "KOTAK", f"history backfill finished: {res}")
            if res.get("ok"):
                self._load_hist_closes_cache()

        threading.Thread(target=work, daemon=True, name="kotak-history").start()
        return {"ok": True, "status": self.hist_job}

    def run_market_backfill(self) -> dict[str, Any]:
        res = backfill_market_data(self.symbols, period_5m="60d")
        if res.get("ok"):
            self._load_hist_closes_cache()
            self._log("OK", "DUCKDB", f"market_data.duckdb updated: {res['bars_5m']} bars, {res['india_vix']} VIX, {res['earnings_dna']} DNA")
        return res

    def run_premarket_sheet(self, headlines: dict[str, list[str]] | None = None) -> dict[str, Any]:
        res = generate_premarket_bias(self.symbols, headlines_by_symbol=headlines, top_n=12)
        if res.get("ok"):
            self.premarket = {"trade_date": res["trade_date"], "stocks_in_play": res["stocks_in_play"]}
            self._bias_map = {r["symbol"]: r for r in res["stocks_in_play"]}
            self._log("OK", "BIAS", f"08:30 AM bias sheet built: {res['count']} stocks in play")
        return res

    def run_ranker_train(self) -> dict[str, Any]:
        from engines.lgbm_ranker import MarketDataBars
        st = MarketDataBars()           # maintained market_data.duckdb (Sync keeps it fresh), not the stale cockpit.duckdb copy
        try:
            res = train_friction_adjusted_ranker(st, cfg=self.cfg, symbols=self.symbols)
        finally:
            st.close()
        if res.get("ok"):
            self.ranker.reload()
            self._log("OK", "RANKER", f"Friction-adjusted ranker ({res['backend']}) OOS AUC={res['oos_auc']} top20={res['oos_top20_avg_net_ret_pct']:+.3f}%")
        return res

    def run_triple_barrier_train(self) -> dict[str, Any]:
        res = train_triple_barrier_pipeline(cfg=self.cfg, symbols=self.symbols)
        if res.get("ok"):
            self.tb_ml.reload()
            self._log(
                "OK",
                "TB_ML",
                f"Retrained Dual-Head ML ({res['promotion_status']}, AUC={res['oos_auc']}, PF={res['best_filtered_oos']['pf']})",
            )
            self._evaluate_phase1(force=True, ignore_hold=True)
        return res

    def run_weekly_reflection(self) -> dict[str, Any]:
        res = self.reflector.run_weekly_postmortem(self.ledger, self._now_dt())
        self._log("INFO", "REFLECT", res.get("summary", ""))
        return res

    # ------------------------------------------------------------------ Kotak Connect
    def connect_kotak(self, totp: str | None = None) -> dict[str, Any]:
        if not clock.sync():
            raise RuntimeError("Online IST clock unverified — refusing Kotak login")
        bridge = KotakNeoV3Bridge(
            segment="nse_cm",
            on_tick=lambda s, p, v: self._on_kotak_tick(s, p, v),
            on_position_update=self._on_kotak_position,
            on_order_update=self._on_kotak_order,
        )
        info = bridge.login(totp=totp)
        missing = bridge.load_tokens_from_scrip_master(self.symbols)
        now_ist = self._now_dt()
        td = now_ist.strftime("%Y-%m-%d")
        backfilled: dict[str, list[dict[str, Any]]] = {}
        # Only call Kotak intraday historical REST on real trading days after 09:15 IST (avoids Sunday 429s!)
        if now_ist.weekday() < 5 and (now_ist.hour * 60 + now_ist.minute) >= 9 * 60 + 15:
            backfilled = bridge.fetch_today_5m_backfill(td)
        # Never leak synthetic MOCK bars into a live KOTAK session!
        self.candles.clear()
        self.trade_cards = []
        self.last_reselect_bar_ts = None
        preview_td = ""
        if backfilled:
            self.candles.seed({s: (b, b[0]["open"]) for s, b in backfilled.items()})
            self.candle_source = "KOTAK_LIVE"
            self._seeded_session_date = td
        else:
            last_td, seeded = self._load_last_session_from_duckdb()
            if seeded:
                self.candles.seed(seeded)
                self.candle_source = f"DUCKDB_LAST_SESSION:{last_td}"
                self._seeded_session_date = last_td
                preview_td = last_td
            else:
                self.candle_source = "KOTAK_AWAITING_TICKS"
                self._seeded_session_date = ""
        _n = [len(self.candles._bars.get(x, [])) for x in self.symbols]
        self._log("INFO", "KOTAK", f"Seeded bars: source={self.candle_source} symbols_with_bars={sum(1 for n in _n if n)} median_bars={int(np.median(_n)) if _n else 0}")
        bridge.start_streams()
        with self._lock:
            if self.kotak:
                self.kotak.stop_streams()
            self.kotak = bridge
            self._armed = False          # a fresh login is always disarmed
            self.feed_mode = "KOTAK"
        # Evaluate preview cards from real data (live backfilled or DuckDB last completed session)
        if backfilled or preview_td:
            self._evaluate_phase1(force=True, ignore_hold=True)
        note = f"backfill={len(backfilled)}" + (f", preview={preview_td}" if preview_td else "")
        if len(backfilled) < len(bridge.sym2tok) and now_ist.weekday() < 5 and (now_ist.hour * 60 + now_ist.minute) >= 9 * 60 + 15:
            threading.Thread(target=self.backfill_missing, daemon=True, name="kotak-backfill").start()  # finish in background
        self._log("OK", "KOTAK", f"Read-only bridge connected ({len(bridge.sym2tok)}/{len(self.symbols)} tokens, {note})")
        return {
            **info,
            "mapped": len(bridge.sym2tok),
            "universe_count": len(self.symbols),
            "missing": missing,
            "backfilled": len(backfilled),
            "preview_session": preview_td,
            "candle_source": self.candle_source,
        }

    def backfill_missing(self) -> dict[str, Any]:
        """Fetch today's 5m history for symbols that have none yet (rate-limited on connect); merges with live bars."""
        b = self.kotak
        if b is None or not getattr(b, "connected", False):
            return {"ok": False, "error": "Kotak not connected"}
        td = self._now_dt().strftime("%Y-%m-%d")
        todo = [s for s in b.sym2tok if len(self.candles._bars.get(s, [])) < 3]
        if not todo:
            return {"ok": True, "filled": 0, "remaining": 0}
        got = b.fetch_today_5m_backfill(td, todo)
        with self.candles._lock:
            for sym, bars in got.items():
                live = [x for x in self.candles._bars.get(sym, []) if x["ts"] > bars[-1]["ts"]]
                self.candles._bars[sym] = list(bars) + live
                self.candles._prev_close.setdefault(sym, float(bars[0]["open"]))
        self.last_reselect_bar_ts = None  # re-rank with the fuller history
        self._log("OK", "KOTAK", f"Backfill completed for {len(got)}/{len(todo)} missing symbols")
        return {"ok": True, "filled": len(got), "remaining": len(todo) - len(got)}

    def _on_kotak_tick(self, sym: str, ltp: float, vol: float | None) -> None:
        self.last_tick_mono = time.monotonic()
        mkt_open_now = clock.is_market_open(
            type("S", (), {"market_open": "09:15", "market_close": "15:30"})()
        )
        if self.candle_source.startswith("DUCKDB_LAST_SESSION:"):
            if not mkt_open_now:
                # Ignore static weekend/pre-market SFeed snapshot ticks so real last-session preview stays intact
                return
            n_ist = clock.now_ist_or_none()
            if n_ist is not None:
                live_td = n_ist.astimezone(IST_TZ).strftime("%Y-%m-%d")
                if live_td != self._seeded_session_date:
                    # First real live tick during open market hours: drop preview bars cleanly
                    self.candles.clear()
                    self.trade_cards = []
                    self.last_reselect_bar_ts = None
                    self.candle_source = "KOTAK_LIVE"
                    self._seeded_session_date = live_td
        elif not mkt_open_now:
            # Market closed without preview bars: avoid creating fake weekend candles
            return
        self.candles.on_tick(sym, ltp, cum_vol=vol)

    def disconnect_kotak(self) -> tuple[bool, str]:
        pos = self.ledger.get_state().get("active_position")
        if pos and pos.get("mode") in ("LIVE", "EXTERNAL_SYNC"):
            return False, "Cannot disconnect while a broker-managed position is open; close or reconcile it first"
        with self._lock:
            if self.kotak:
                self.kotak.stop_streams()
            self.kotak = None
            self.feed_mode = "MOCK"
            self._armed = False
        self.candle_source = "MOCK"
        self._seeded_session_date = ""
        self.candles.seed(self.mock.seed_5m_history(bars_count=20))
        self.last_tick_mono = time.monotonic()
        self._evaluate_phase1(force=True)
        self._log("WARN", "KOTAK", "Disconnected — reverted to MOCK simulator")
        return True, "Disconnected — reverted to MOCK simulator"

    # ------------------------------------------------------------------ WS Payload
    def snapshot(self) -> dict[str, Any]:
        try:
            now_dt = self._now_dt()
        except clock.ClockUnverified:
            return {
                "clock": clock.clock_snapshot(
                    type("S", (), {
                        "market_open": "09:15",
                        "orb_end": "09:30",
                        "no_entry_after": "14:15",
                        "square_off_at": "15:00",
                        "market_close": "15:30",
                    })()
                ),
                "read_only": not self.live_orders_armed,
                "live_orders_armed": False,
                "feed_mode": self.feed_mode,
                "candle_source": getattr(self, "candle_source", self.feed_mode),
                "phase": "CLOCK_UNVERIFIED",
                "active_position": None,
                "trade_cards": [],
                "feed_stale": True,
                "screener_frozen": True,
                "risk_lock": {"trades_today": 0, "realized_net_pnl": 0.0},
                "ledger": {"trades": 0, "pnl": 0.0},
                "capital": self.capital_profile(),
                "events": list(self.events),
            }
        st = self.ledger.get_state(now_dt)
        phase = st["phase"]
        feed_age = round(max(0.0, time.monotonic() - self.last_tick_mono), 1)
        mkt_open_now = clock.is_market_open(
            type("S", (), {"market_open": "09:15", "market_close": "15:30"})()
        )
        # Red STALE alarm applies during active market hours (or MOCK mode), never as a false alarm on weekends!
        feed_stale = (feed_age >= self.feed_stale_sec) and (mkt_open_now or self.feed_mode == "MOCK")
        market_closed_idle = (self.feed_mode == "KOTAK") and (not mkt_open_now)
        fy = indian_fy_label(now_dt)

        cooldown_left_s = 0
        if phase == "COOLDOWN" and st.get("cooldown_until"):
            try:
                cd_dt = datetime.fromisoformat(st["cooldown_until"])
                cooldown_left_s = max(0, int((cd_dt - now_dt).total_seconds()))
            except Exception:
                pass

        phase2 = self._build_phase2_payload(st["active_position"], now_dt) if (phase == "IN_TRADE" and st.get("active_position")) else None

        return {
            "clock": clock.clock_snapshot(
                type("S", (), {
                    "market_open": self.cfg.get("session_ist", {}).get("market_open", "09:15"),
                    "orb_end": "09:30",
                    "no_entry_after": self.cfg.get("session_ist", {}).get("screener_end", "14:15"),
                    "square_off_at": self.cfg.get("session_ist", {}).get("hard_flat", "15:00"),
                    "market_close": self.cfg.get("session_ist", {}).get("market_close", "15:30"),
                })()
            ),
            "read_only": not self.live_orders_armed,
            "live_orders_armed": self.live_orders_armed,
            "feed_mode": self.feed_mode,
            "candle_source": self.candle_source,
            "feed_age_s": feed_age,
            "feed_stale": feed_stale,
            "market_closed_idle": market_closed_idle,
            "phase": phase,
            "screener_frozen": self.screener_frozen,
            "cards_next_scan_s": self._seconds_to_next_5m_close(),
            "pinned_symbols": sorted(self.pinned_symbols),
            "trades_today": st["trades_today"],
            "max_trades_day": self.ledger.max_trades_day,
            "realized_net_pnl": st["realized_net_pnl"],
            "daily_loss_lock": self.ledger.daily_loss_lock,
            "capital": self.capital_profile(),
            "cooldown_left_s": cooldown_left_s,
            "locked_reason": st.get("locked_reason") or "",
            "chime": {"seq": self._chime_seq, "kind": self._last_chime},
            "nifty": self._nifty_regime(),
            "fy_tax": self.ledger.fy_summary(fy),
            "trade_cards": [] if phase == "IN_TRADE" else self.trade_cards,
            "active_position": phase2,
            "passive_count": len(self.passive_overview),
            "passive_overview": [] if phase == "IN_TRADE" else self.passive_overview[:25],
            "ledger": self.ledger.recent_ledger(limit=25),
            "lessons": self.ledger.recent_lessons(limit=6),
            "premarket": self.premarket,
            "market_db": market_db_summary(),
            "ranker_exists": RANKER_PATH.exists(),
            "ai_status": {
                "twins_cached_syms": len(self._hist_closes_cache),
                "ranker": self.ranker.status(),
                "tb_ml": self.tb_ml.status(),
                "meta_filter": self.meta_filter.status(),
            },
            "transitions": self.ledger.recent_transitions(limit=20),
            "events": list(self.events)[:25],
            "kotak_creds": kotak_creds_status(),
            "kotak_diag": self.kotak.diag() if self.kotak else {"connected": False, "read_only": True},
        }
