"""Phase 1/2 Trading Engine with strict online IST market-time guardrails and real data feeds.

Data source selection:
- Startup / Kotak not connected: loads REAL NSE session data via `yfinance` (`YF_HIST` when
  market is closed/weekend, `YF_LIVE` with periodic refresh when market is open in verified IST).
- Kotak Neo connected: backfills same-day intraday candles via Kotak `historical_data`
  (falling back to `yfinance` for official previous closes / missing symbols) and streams live
  ticks over Kotak SFeed WebSocket (`KOTAK`).
- `SIM` mode is strictly opt-in for offline testing/replay — never silently substituted for real data.

Time guardrail:
- Local PC clock/timezone is NEVER used. All session checks, order gates, bars, and audit logs
  use verified online IST time from `core.clock`.
"""
from __future__ import annotations

import logging
import logging.handlers
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from feeds.backfill import backfill_kotak_5m, backfill_yfinance_5m
from feeds.bar_builder import BarBuilder
from feeds.real_data import fetch_kotak_intraday, fetch_yfinance_session
from feeds.regime_data import fetch_and_store_daily_context
from feeds.simulator import NiftySimulator

from . import clock
from .broker import KotakNeoBroker, PaperBroker
from .config import AppSettings, DATA_DIR, UniverseItem, kotak_creds_status
from .edge_lab import PRESETS, run_edge_lab
from .indicators import SignalCandidate, enrich_bars, evaluate_symbol, round_tick
from .ml_filter import MetaFilter
from .ml_train import train_meta_filter
from .risk import estimate_charges, pre_trade_check
from .safety import InstanceLock, load_state_file, run_preflight_checks, save_state_atomic
from .storage import DuckStore


@dataclass
class OpenPosition:
    symbol: str
    sector: str
    side: str              # BUY | SELL
    qty: int
    entry_price: float
    sl: float
    tp: float
    ltp: float
    setup: str
    mode: str              # PAPER | LIVE
    entry_ts: str
    order_id: str
    risk_amount: float
    unrealized_pnl: float = 0.0
    r_multiple: float = 0.0


def _build_logger(settings: AppSettings) -> logging.Logger:
    log = logging.getLogger("cockpit.engine")
    if not log.handlers:
        settings.log_path.parent.mkdir(parents=True, exist_ok=True)
        h = logging.handlers.RotatingFileHandler(
            settings.log_path, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        h.setFormatter(logging.Formatter("%(levelname)-5s | %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


class CockpitEngine:
    def __init__(self, settings: AppSettings, universe: list[UniverseItem], *, auto_load_real: bool = True):
        self.settings = settings
        self.universe = list(universe)
        self.symbols = [u.symbol for u in universe]
        self.sector_map = {u.symbol: u.sector for u in universe}
        self._lock = threading.RLock()
        self._log = _build_logger(settings)

        # Verify online IST market clock immediately (never falls back to local PC clock).
        clock.sync()

        self.store = DuckStore(settings.duckdb_file)
        self.ml = MetaFilter(settings.ml, settings.models_path, universe_symbols=self.symbols)
        self._ml_busy = False
        self._ml_task_msg = "Idle"
        self._edge_busy = False
        self._edge_task_msg = "Idle"
        self.active_preset = "BASE_ALL"
        self.state_file = settings.duckdb_file.parent / "engine_state.json"
        self.instance_lock = InstanceLock(settings.duckdb_file.parent / "cockpit.lock")
        self._last_recon_mono = 0.0
        self._last_recon_result: dict[str, Any] = {"ok": True, "detail": "not run yet", "diffs": []}
        self._auto_sq_date = ""
        self._state_date = ""
        self._stock_trend_map: dict[str, int] = {}
        self.bars = BarBuilder(self.symbols, source="YF_HIST")
        self.simulator = NiftySimulator(universe, settings.simulator)
        self.paper = PaperBroker(self.bars.get_ltp, settings.costs)
        self.kotak: KotakNeoBroker | None = None

        self.feed_mode = "YF_HIST"      # YF_HIST | YF_LIVE | KOTAK | SIM
        self.exec_mode = "PAPER"        # PAPER | LIVE
        self.auto_exec = False          # Never auto-trade until explicitly enabled on a live session
        self.running = False
        self.killed = False

        self.session_date = ""
        self.data_interval = "1m"
        self.data_status = "Initializing..."
        self.data_loaded_count = 0
        self.data_missing: list[str] = []
        self._loading_data = False
        self.regime = self.store.latest_market_regime()

        self.positions: dict[str, OpenPosition] = {}
        self.watchlist: list[dict[str, Any]] = []
        self.signals_mem: deque[dict[str, Any]] = deque(maxlen=100)
        self.events_mem: deque[dict[str, Any]] = deque(maxlen=150)

        self.realized_pnl = 0.0
        self.trades_today = 0
        self.wins_today = 0
        self.losses_today = 0
        self.last_scan_ts = ""
        self.ticks_per_sec = 0.0
        self._last_tick_check = time.monotonic()
        self._last_tick_count = 0
        self._last_sig_ts: dict[str, float] = {}
        self._last_snapshot = 0.0
        self._last_scan = 0.0
        self._last_flush = 0.0
        self._last_yf_refresh = 0.0
        self._thread: threading.Thread | None = None

        cst = clock.status()
        if cst["synced"]:
            self._record_event("OK", "CLOCK", f"Verified online IST market clock ({cst['detail']})")
        else:
            self._record_event("ERR", "CLOCK", "Online IST clock unavailable — trading suspended (local clock blocked)")

        self._refresh_trend_cache()
        self._restore_state()

        if auto_load_real:
            self.load_real_data(async_bg=False)
        else:
            self.data_status = "Awaiting data load"

    # ------------------------------------------------------------------ state recovery & lock
    def _refresh_trend_cache(self) -> None:
        try:
            df = self.store.load_daily_context()
            if not df.empty:
                latest_d = df["trade_date"].max()
                sub = df[df["trade_date"] == latest_d]
                self._stock_trend_map = {str(r["symbol"]): int(r["trend"] or 0) for _, r in sub.iterrows()}
        except Exception:
            pass

    def _persist_state(self) -> None:
        try:
            now = clock.now_ist_or_none()
            td = now.strftime("%Y-%m-%d") if now is not None else self._state_date
            with self._lock:
                payload = {
                    "state_date": td,
                    "active_preset": self.active_preset,
                    "realized_pnl": self.realized_pnl,
                    "trades_today": self.trades_today,
                    "wins_today": self.wins_today,
                    "losses_today": self.losses_today,
                    "killed": self.killed,
                    "auto_sq_date": self._auto_sq_date,
                    "positions": {s: asdict(p) for s, p in self.positions.items()},
                }
            save_state_atomic(self.state_file, payload)
        except Exception:
            pass

    def _restore_state(self) -> None:
        raw = load_state_file(self.state_file)
        if not raw:
            return
        now = clock.now_ist_or_none()
        today = now.strftime("%Y-%m-%d") if now is not None else ""
        saved_date = str(raw.get("state_date", ""))
        preset_id = str(raw.get("active_preset", ""))
        if preset_id and preset_id != "BASE_ALL":
            self.apply_edge_preset(preset_id, _silent=True)

        with self._lock:
            self._state_date = today or saved_date
            self._auto_sq_date = str(raw.get("auto_sq_date", ""))
            if today and saved_date == today:
                self.realized_pnl = float(raw.get("realized_pnl", 0.0))
                self.trades_today = int(raw.get("trades_today", 0))
                self.wins_today = int(raw.get("wins_today", 0))
                self.losses_today = int(raw.get("losses_today", 0))
                self.killed = bool(raw.get("killed", False))
                restored_pos = {}
                for s, p in (raw.get("positions") or {}).items():
                    try:
                        restored_pos[s] = OpenPosition(**p)
                    except Exception:
                        continue
                self.positions = restored_pos
                if restored_pos or self.trades_today or self.killed:
                    self._record_event(
                        "INFO",
                        "RECOVERY",
                        f"Recovered session {today}: {len(restored_pos)} open pos, {self.trades_today} trades, killed={self.killed}",
                    )

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            ok_lock, lock_msg = self.instance_lock.acquire()
            if not ok_lock:
                self._record_event("ERR", "LOCK", f"Single-instance lock conflict: {lock_msg}")
                raise RuntimeError(f"Another cockpit instance is running ({lock_msg})")
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True, name="cockpit-engine")
            self._thread.start()
        self._record_event("OK", "ENGINE", f"Engine started (feed={self.feed_mode}, exec={self.exec_mode}, lock={lock_msg})")

    def stop(self) -> None:
        with self._lock:
            self.running = False
        self._flush_bars()
        self._persist_state()
        self._record_event("WARN", "ENGINE", "Engine paused")

    def shutdown(self) -> None:
        self.stop()
        if self.kotak:
            self.kotak.stop_feed()
        self.instance_lock.release()
        self.store.close()

    # ------------------------------------------------------------------ real data loading
    def load_real_data(self, *, async_bg: bool = False, prefer_interval: str = "1m") -> dict[str, Any]:
        if async_bg:
            with self._lock:
                if self._loading_data:
                    return {"ok": True, "status": "already_loading"}
                self._loading_data = True
            threading.Thread(
                target=lambda: self._load_yfinance_impl(prefer_interval=prefer_interval),
                daemon=True,
                name="yf-loader",
            ).start()
            return {"ok": True, "status": "loading"}
        return self._load_yfinance_impl(prefer_interval=prefer_interval)

    def _load_yfinance_impl(self, *, prefer_interval: str = "1m") -> dict[str, Any]:
        with self._lock:
            self._loading_data = True
            self.data_status = "Loading real NSE bars (yfinance)..."
        try:
            mkt_open = clock.is_market_open(self.settings.session)
            tag = "YF_LIVE" if mkt_open else "YF_HIST"
            res = fetch_yfinance_session(
                self.symbols,
                interval=prefer_interval,
                period="5d",
                source_tag=tag,
            )
            if not res.get("ok"):
                err = res.get("error", "yfinance returned no data")
                with self._lock:
                    self.data_status = f"Real data error: {err}"
                self._record_event("ERR", "DATA", f"Real data load failed: {err}")
                return {"ok": False, "error": err}

            data = res["data"]
            sess_date = res["session_date"]
            interval = res["interval"]
            all_rows: list[dict[str, Any]] = []

            self.bars.reset(tag)
            for sym, (bars, prev_close) in data.items():
                self.bars.seed_bars(sym, bars, prev_close=prev_close)
                all_rows.extend(bars)

            if all_rows:
                self.store.upsert_bars(all_rows)

            with self._lock:
                self.feed_mode = tag
                self.session_date = sess_date
                self.data_interval = interval
                self.data_loaded_count = len(data)
                self.data_missing = list(res.get("missing", []))
                self.data_status = (
                    f"{tag} · {sess_date} · {interval} · {len(data)}/{len(self.symbols)} symbols"
                )
                self._last_yf_refresh = time.monotonic()

            self.scan_once()
            # Keep higher-timeframe daily context (Nifty EMA20 + India VIX) current in background
            try:
                dc = fetch_and_store_daily_context(self.store, self.symbols, period="1y")
                if dc.get("ok"):
                    with self._lock:
                        self.regime = dc["latest_regime"]
                    self._refresh_trend_cache()
            except Exception:
                pass
            self._record_event(
                "OK",
                "DATA",
                f"Loaded real NSE session {sess_date} via yfinance ({interval}, {len(data)}/{len(self.symbols)} symbols"
                + (f", missing: {', '.join(res['missing'][:5])}" if res.get("missing") else "")
                + ")",
            )
            return {
                "ok": True,
                "feed_mode": tag,
                "session_date": sess_date,
                "interval": interval,
                "loaded": len(data),
                "missing": res.get("missing", []),
            }
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            with self._lock:
                self.data_status = f"Data error: {err}"
            self._record_event("ERR", "DATA", f"yfinance load exception: {err}")
            return {"ok": False, "error": err}
        finally:
            with self._lock:
                self._loading_data = False

    def _seed_sim_history(self) -> None:
        if clock.now_ist_or_none() is None:
            raise clock.ClockUnverified("Cannot seed simulator without verified online IST time")
        seeded = self.simulator.seed_intraday_history(minutes=45)
        self.bars.reset("SIM")
        for sym, (bars, prev_close) in seeded.items():
            self.bars.seed_bars(sym, bars, prev_close=prev_close)
        now_d = clock.now_ist().strftime("%Y-%m-%d")
        with self._lock:
            self.session_date = f"SIM-{now_d}"
            self.data_interval = "1m"
            self.data_loaded_count = len(seeded)
            self.data_missing = []
            self.data_status = "SIM (offline synthetic replay)"

    # ------------------------------------------------------------------ main loop
    def _loop(self) -> None:
        interval = max(0.2, self.settings.simulator.tick_interval_ms / 1000.0)
        while True:
            with self._lock:
                if not self.running:
                    break
                fmode = self.feed_mode

            try:
                # Re-sync IST clock status transitions (never local clock)
                now_ist = clock.now_ist_or_none()
                mkt_open = clock.is_market_open(self.settings.session, now_ist) if now_ist is not None else False

                # Daily rollover & scheduled 15:15 IST auto square-off (verified IST only)
                if now_ist is not None:
                    td = now_ist.strftime("%Y-%m-%d")
                    if self._state_date and td != self._state_date:
                        with self._lock:
                            self._state_date = td
                            self.realized_pnl = 0.0
                            self.trades_today = 0
                            self.wins_today = 0
                            self.losses_today = 0
                            self.killed = False
                        self._persist_state()
                        self._record_event("INFO", "SESSION", f"New IST trading date {td}: daily counters reset")
                    elif not self._state_date:
                        self._state_date = td

                    if clock.is_trading_day(now_ist):
                        m_now = clock.minutes_of_day(now_ist)
                        m_sq = clock.hhmm_to_minutes(self.settings.session.square_off_at)
                        m_close = clock.hhmm_to_minutes(self.settings.session.market_close)
                        if m_sq <= m_now < m_close and self._auto_sq_date != td and self.positions:
                            self._auto_sq_date = td
                            self._record_event("WARN", "SQ_OFF", f"Auto MIS square-off triggered at {self.settings.session.square_off_at} IST")
                            self.flatten_all(reason="AUTO_SQUARE_OFF")
                            self._persist_state()

                if fmode == "SIM":
                    if clock.now_ist_or_none() is not None:
                        pulses = self.simulator.next_pulse()
                        for sym, px, dv, ts in pulses:
                            self.bars.on_tick(sym, px, vol_delta=dv, ts=ts)
                        self._check_positions_sl_tp()
                elif fmode in ("YF_HIST", "YF_LIVE"):
                    expected = "YF_LIVE" if mkt_open else "YF_HIST"
                    if expected != fmode:
                        with self._lock:
                            self.feed_mode = expected
                            self.bars.source = expected
                    now_m = time.monotonic()
                    if mkt_open and (now_m - self._last_yf_refresh >= 30.0) and not self._loading_data:
                        self.load_real_data(async_bg=True)
                    self._check_positions_sl_tp()
                elif fmode == "KOTAK":
                    self._check_positions_sl_tp()

                now_m = time.monotonic()
                if now_m - self._last_tick_check >= 1.0:
                    dt = now_m - self._last_tick_check
                    dc = self.bars.tick_count - self._last_tick_count
                    self.ticks_per_sec = round(max(0.0, dc / dt), 1)
                    self._last_tick_check = now_m
                    self._last_tick_count = self.bars.tick_count

                if now_m - self._last_scan >= self.settings.strategy.bar_scan_interval_sec:
                    self.scan_once()
                    self._last_scan = now_m

                if now_m - self._last_flush >= 10.0:
                    self._flush_bars()
                    self._last_flush = now_m

                if now_m - self._last_snapshot >= 15.0:
                    self._write_snapshot()
                    self._last_snapshot = now_m

                if (
                    fmode == "KOTAK"
                    and self.kotak
                    and self.kotak.connected
                    and now_m - self._last_recon_mono >= 120.0
                ):
                    self.reconcile_positions()
                    self._last_recon_mono = now_m
            except Exception as e:
                self._record_event("ERR", "LOOP", f"{type(e).__name__}: {e}")

            time.sleep(interval)

    def _flush_bars(self) -> None:
        dirty = self.bars.drain_dirty_bars()
        if dirty:
            self.store.upsert_bars(dirty)

    def _write_snapshot(self) -> None:
        now = clock.now_ist_or_none()
        if now is None:
            return
        with self._lock:
            unr = sum(p.unrealized_pnl for p in self.positions.values())
            eq = self.settings.capital.initial_capital + self.realized_pnl + unr
            n_pos = len(self.positions)
            mode = self.exec_mode
        self.store.insert_snapshot(
            now.floor("us").to_pydatetime().replace(tzinfo=None),
            now.strftime("%Y-%m-%d"),
            eq,
            self.realized_pnl,
            unr,
            n_pos,
            mode,
        )

    # ------------------------------------------------------------------ scanning
    def _orb_bars(self) -> int:
        return 3 if self.data_interval == "5m" else 15

    def scan_once(self) -> None:
        adv = 0
        total = 0
        for sym in self.symbols:
            ltp = self.bars.get_ltp(sym)
            pc = self.bars.get_prev_close(sym)
            if ltp and pc and pc > 0:
                total += 1
                if ltp >= pc:
                    adv += 1
        breadth_ratio = adv / total if total > 0 else 0.5

        orb_n = self._orb_bars()
        rows: list[dict[str, Any]] = []
        candidates: list[tuple[SignalCandidate, dict[str, Any], float | None]] = []
        now = clock.now_ist_or_none()
        mins_open = float(max(0, clock.minutes_of_day(now) - (9 * 60 + 15))) if now is not None else 60.0
        for item in self.universe:
            df = self.bars.get_bars_df(item.symbol, timeframe="1m")
            metrics, cand = evaluate_symbol(
                item.symbol,
                item.sector,
                df,
                self.settings.strategy,
                prev_close=self.bars.get_prev_close(item.symbol),
                breadth_ratio=breadth_ratio,
                orb_bars=orb_n,
                stock_daily_trend=self._stock_trend_map.get(item.symbol, 0),
                nifty_daily_trend=int(self.regime.get("nifty_trend", 0)),
            )
            ml_prob: float | None = None
            if metrics:
                if cand:
                    ml_prob = self.ml.score_signal(
                        side=cand.side,
                        setup=cand.setup,
                        score=cand.score,
                        metrics=metrics,
                        minutes_from_open=mins_open,
                        breadth_ratio=breadth_ratio,
                    )
                metrics["signal"] = f"{cand.side} {cand.setup}" if cand else ""
                metrics["signal_score"] = cand.score if cand else 0.0
                metrics["ml_prob"] = ml_prob
                rows.append(metrics)
            if cand:
                candidates.append((cand, metrics, ml_prob))

        rows.sort(key=lambda r: (r["signal_score"], abs(r["chg_pct"])), reverse=True)
        with self._lock:
            self.watchlist = rows
            self.last_scan_ts = now.strftime("%H:%M:%S") if now is not None else "--:--:--"

        # Auto-execution guardrail: ONLY when online IST clock is verified, market is open, and feed is live.
        live_auto_ok = (
            self.auto_exec
            and not self.killed
            and clock.is_market_open(self.settings.session)
            and self.feed_mode in ("KOTAK", "YF_LIVE")
        )

        now_m = time.monotonic()
        candidates.sort(key=lambda x: x[0].score, reverse=True)
        for cand, _metrics, ml_prob in candidates:
            if now_m - self._last_sig_ts.get(cand.symbol, 0.0) < 90.0:
                continue
            self._last_sig_ts[cand.symbol] = now_m
            sig_id = f"S{uuid.uuid4().hex[:8].upper()}"
            status = "DETECTED"

            allowed_ml, veto_msg = self.ml.should_allow(ml_prob)
            if not allowed_ml:
                status = f"VETO:{veto_msg}"
            elif live_auto_ok and self.exec_mode == "PAPER":
                ok, msg = self._execute_entry(
                    cand.symbol,
                    cand.side,
                    cand.sl,
                    cand.tp,
                    cand.setup,
                    price_hint=cand.price,
                )
                status = "EXECUTED" if ok else f"SKIPPED:{msg}"

            if now is not None:
                sig_doc = {
                    "signal_id": sig_id,
                    "ts": now.floor("us").to_pydatetime().replace(tzinfo=None),
                    "symbol": cand.symbol,
                    "sector": cand.sector,
                    "side": cand.side,
                    "setup": cand.setup,
                    "score": cand.score,
                    "price": cand.price,
                    "sl": cand.sl,
                    "tp": cand.tp,
                    "vwap": cand.vwap,
                    "rvol": cand.rvol,
                    "rsi": cand.rsi,
                    "reason": cand.reason,
                    "status": status,
                    "ml_prob": ml_prob,
                }
                self.store.insert_signal(sig_doc)
                ui_doc = dict(sig_doc)
                ui_doc["ts"] = now.strftime("%H:%M:%S")
                with self._lock:
                    self.signals_mem.appendleft(ui_doc)

    # ------------------------------------------------------------------ execution
    def _execute_entry(
        self,
        symbol: str,
        side: str,
        sl: float,
        tp: float,
        setup: str,
        *,
        price_hint: float = 0.0,
        qty_override: int | None = None,
    ) -> tuple[bool, str]:
        # Strict market-time guardrail
        now = clock.now_ist_or_none()
        if now is None or not clock.status()["synced"]:
            return False, "Blocked: online IST market clock unverified/stale (local clock never used)"

        with self._lock:
            exec_mode = self.exec_mode
        if exec_mode == "LIVE":
            if not clock.is_market_open(self.settings.session, now):
                return False, f"Blocked: market is closed in IST ({clock.session_phase(self.settings.session, now)})"
            if clock.minutes_of_day(now) >= clock.hhmm_to_minutes(self.settings.session.no_entry_after):
                return False, f"Blocked: past no-new-entry cutoff ({self.settings.session.no_entry_after} IST)"

        sym = symbol.upper()
        if sym not in self.sector_map:
            return False, f"Unknown symbol {sym}"
        sector = self.sector_map[sym]
        ltp = self.bars.get_ltp(sym) or price_hint
        if not ltp or ltp <= 0:
            return False, f"No price for {sym}"

        if sl <= 0:
            sl = round_tick(ltp * (0.992 if side == "BUY" else 1.008))
        if tp <= 0:
            risk_d = abs(ltp - sl)
            tp = round_tick(ltp + risk_d * 1.8 if side == "BUY" else ltp - risk_d * 1.8)

        with self._lock:
            open_dict = {s: asdict(p) for s, p in self.positions.items()}
            daily_pnl = self.realized_pnl + sum(p.unrealized_pnl for p in self.positions.values())
            trades_today = self.trades_today
            killed = self.killed

        dec = pre_trade_check(
            sym,
            sector,
            side,
            ltp,
            sl,
            tp,
            self.settings.capital,
            self.settings.costs,
            killed=killed,
            daily_pnl=daily_pnl,
            trades_today=trades_today,
            open_positions=open_dict,
        )
        if not dec.allowed:
            return False, dec.reason

        qty = int(qty_override) if qty_override and qty_override > 0 else dec.qty
        try:
            if exec_mode == "LIVE":
                if not self.kotak or not self.kotak.connected:
                    return False, "Kotak Neo not connected"
                lim_px = round_tick(ltp * (1.0015 if side == "BUY" else 0.9985))
                res = self.kotak.place(sym, side, qty, order_type="L", price=lim_px)
                fill = float(res["price"] or lim_px)
            else:
                res = self.paper.place(sym, side, qty, order_type="L", price=ltp)
                fill = float(res["price"])
        except Exception as e:
            self._record_event("ERR", "ORDER", f"Entry failed {side} {sym}: {e}")
            return False, str(e)

        pos = OpenPosition(
            symbol=sym,
            sector=sector,
            side=side,
            qty=qty,
            entry_price=fill,
            sl=round_tick(sl),
            tp=round_tick(tp),
            ltp=fill,
            setup=setup,
            mode=exec_mode,
            entry_ts=now.strftime("%Y-%m-%dT%H:%M:%S"),
            order_id=str(res["order_id"]),
            risk_amount=round(abs(fill - sl) * qty, 2),
        )
        with self._lock:
            self.positions[sym] = pos
            self.trades_today += 1
        self._persist_state()
        self._record_event(
            "TRADE",
            exec_mode,
            f"OPEN {side} {qty} {sym} @ {fill:.2f} (SL {pos.sl:.2f}, TP {pos.tp:.2f}) [{setup}]",
        )
        return True, f"Opened {side} {qty} {sym} @ {fill:.2f}"

    def manual_order(
        self,
        symbol: str,
        side: str,
        qty: int | None = None,
        sl: float = 0.0,
        tp: float = 0.0,
    ) -> tuple[bool, str]:
        if side not in ("BUY", "SELL"):
            return False, "Side must be BUY or SELL"
        return self._execute_entry(symbol, side, sl, tp, "MANUAL", qty_override=qty)

    def _check_positions_sl_tp(self) -> None:
        to_close: list[tuple[str, str, float]] = []
        with self._lock:
            for sym, p in self.positions.items():
                ltp = self.bars.get_ltp(sym)
                if not ltp:
                    continue
                p.ltp = ltp
                diff = (ltp - p.entry_price) if p.side == "BUY" else (p.entry_price - ltp)
                p.unrealized_pnl = round(diff * p.qty, 2)
                p.r_multiple = round((diff * p.qty) / p.risk_amount, 2) if p.risk_amount > 0 else 0.0

                if p.side == "BUY":
                    if ltp <= p.sl:
                        to_close.append((sym, "STOP_LOSS", ltp))
                    elif ltp >= p.tp:
                        to_close.append((sym, "TARGET", ltp))
                else:
                    if ltp >= p.sl:
                        to_close.append((sym, "STOP_LOSS", ltp))
                    elif ltp <= p.tp:
                        to_close.append((sym, "TARGET", ltp))

            daily_pnl = self.realized_pnl + sum(p.unrealized_pnl for p in self.positions.values())
            limit = -abs(self.settings.capital.initial_capital * (self.settings.capital.max_daily_loss_pct / 100.0))
            if not self.killed and daily_pnl <= limit:
                self.killed = True
                hit_kill = True
            else:
                hit_kill = False

        for sym, reason, _ in to_close:
            self.close_position(sym, reason=reason)

        if hit_kill:
            self._record_event("ERR", "RISK", f"DAILY LOSS KILL SWITCH TRIGGERED ({daily_pnl:.2f} <= {limit:.2f})")
            self.flatten_all(reason="KILL_SWITCH")

    def close_position(self, symbol: str, reason: str = "MANUAL_EXIT") -> tuple[bool, str]:
        now = clock.now_ist_or_none()
        if now is None:
            return False, "Online IST clock unavailable — refusing to record exit timestamp from local clock"
        sym = symbol.upper()
        with self._lock:
            pos = self.positions.get(sym)
            if not pos:
                return False, f"No open position for {sym}"
            exit_side = "SELL" if pos.side == "BUY" else "BUY"
            ltp = self.bars.get_ltp(sym) or pos.ltp

        try:
            if pos.mode == "LIVE" and self.kotak and self.kotak.connected:
                lim_px = round_tick(ltp * (1.002 if exit_side == "BUY" else 0.998))
                res = self.kotak.place(sym, exit_side, pos.qty, order_type="L", price=lim_px)
                exit_px = float(res["price"] or lim_px)
            else:
                res = self.paper.place(sym, exit_side, pos.qty, order_type="L", price=ltp)
                exit_px = float(res["price"])
        except Exception as e:
            self._record_event("ERR", "EXIT", f"Failed closing {sym}: {e}")
            return False, str(e)

        diff = (exit_px - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_px)
        gross = round(diff * pos.qty, 2)
        charges = estimate_charges(pos.entry_price, exit_px, pos.qty, self.settings.costs, pos.side)
        net = round(gross - charges, 2)
        r_mult = round(net / pos.risk_amount, 2) if pos.risk_amount > 0 else 0.0

        with self._lock:
            self.positions.pop(sym, None)
            self.realized_pnl = round(self.realized_pnl + net, 2)
            if net >= 0:
                self.wins_today += 1
            else:
                self.losses_today += 1

        self.store.insert_trade(
            {
                "trade_id": f"T{uuid.uuid4().hex[:8].upper()}",
                "trade_date": now.strftime("%Y-%m-%d"),
                "symbol": sym,
                "sector": pos.sector,
                "side": pos.side,
                "qty": pos.qty,
                "mode": pos.mode,
                "setup": pos.setup,
                "entry_ts": datetime.fromisoformat(pos.entry_ts),
                "exit_ts": now.floor("us").to_pydatetime().replace(tzinfo=None),
                "entry_price": pos.entry_price,
                "exit_price": exit_px,
                "sl": pos.sl,
                "tp": pos.tp,
                "gross_pnl": gross,
                "charges": charges,
                "net_pnl": net,
                "r_multiple": r_mult,
                "exit_reason": reason,
            }
        )
        self._persist_state()
        self._record_event(
            "TRADE",
            "EXIT",
            f"CLOSE {sym} @ {exit_px:.2f} | Net ₹{net:+.2f} ({r_mult:+.2f}R) [{reason}]",
        )
        return True, f"Closed {sym} @ {exit_px:.2f} (net ₹{net:+.2f})"

    def flatten_all(self, reason: str = "FLATTEN_ALL") -> dict[str, Any]:
        with self._lock:
            syms = list(self.positions.keys())
        closed = []
        errors = []
        for s in syms:
            ok, msg = self.close_position(s, reason=reason)
            (closed if ok else errors).append({"symbol": s, "msg": msg})
        return {"closed": closed, "errors": errors}

    def trigger_kill(self) -> dict[str, Any]:
        with self._lock:
            self.killed = True
            self.auto_exec = False
        res = self.flatten_all(reason="KILL_SWITCH")
        self._persist_state()
        self._record_event("ERR", "KILL", "Kill switch engaged — flattened all & halted orders")
        return res

    def reset_kill(self) -> None:
        with self._lock:
            self.killed = False
        self._persist_state()
        self._record_event("WARN", "KILL", "Kill switch reset")

    def set_auto_exec(self, enabled: bool) -> tuple[bool, str]:
        if enabled:
            if not clock.status()["synced"]:
                return False, "Online IST clock unverified — cannot enable auto execution"
            if not clock.is_market_open(self.settings.session):
                return False, f"Market closed ({clock.session_phase(self.settings.session)}) — auto execution blocked"
            if self.feed_mode not in ("KOTAK", "YF_LIVE"):
                return False, f"Auto execution requires a live feed (current: {self.feed_mode})"
        with self._lock:
            self.auto_exec = bool(enabled)
        self._record_event("INFO", "AUTO", f"Auto execution {'ENABLED' if enabled else 'DISABLED'} ({self.exec_mode})")
        return True, f"auto_exec={self.auto_exec}"

    def set_mode(
        self,
        feed_mode: str | None = None,
        exec_mode: str | None = None,
        confirm_phrase: str = "",
    ) -> tuple[bool, str]:
        if feed_mode:
            fm = feed_mode.upper()
            if fm not in ("YF", "YF_HIST", "YF_LIVE", "KOTAK", "SIM"):
                return False, "feed_mode must be YF, KOTAK, or SIM"
            if fm == "KOTAK":
                if not self.kotak or not self.kotak.connected:
                    return False, "Connect Kotak Neo first before switching feed to KOTAK"
                with self._lock:
                    self.feed_mode = "KOTAK"
                    self.bars.source = "KOTAK"
                self._record_event("INFO", "FEED", "Feed switched to KOTAK live SFeed")
            elif fm == "SIM":
                try:
                    self._seed_sim_history()
                except clock.ClockUnverified as e:
                    return False, str(e)
                with self._lock:
                    self.feed_mode = "SIM"
                    self.auto_exec = False
                self.scan_once()
                self._record_event("WARN", "FEED", "Switched to SIM (offline synthetic replay)")
            else:
                res = self.load_real_data(async_bg=False)
                if not res.get("ok"):
                    return False, res.get("error", "yfinance load failed")

        if exec_mode:
            em = exec_mode.upper()
            if em not in ("PAPER", "LIVE"):
                return False, "exec_mode must be PAPER or LIVE"
            if em == "LIVE":
                if not clock.status()["synced"]:
                    return False, "Online IST clock unverified — LIVE orders blocked"
                if not clock.is_market_open(self.settings.session):
                    return False, f"Market closed ({clock.session_phase(self.settings.session)}) — LIVE orders blocked"
                if not self.kotak or not self.kotak.connected:
                    return False, "Connect Kotak Neo first before enabling LIVE orders"
                if confirm_phrase != self.settings.execution.live_confirm_phrase:
                    return False, f"Confirmation phrase required: {self.settings.execution.live_confirm_phrase}"
            with self._lock:
                self.exec_mode = em
            self._record_event("WARN" if em == "LIVE" else "INFO", "MODE", f"Execution mode set to {em}")

        return True, f"feed={self.feed_mode}, exec={self.exec_mode}"

    # ------------------------------------------------------------------ Kotak Neo
    def connect_kotak(self, totp: str | None = None) -> dict[str, Any]:
        if not clock.sync():
            raise RuntimeError("Online IST clock unavailable — refusing Kotak login without verified market time")
        now_ist = clock.now_ist()
        today_str = now_ist.strftime("%Y-%m-%d")

        def _on_kotak_tick(sym: str, ltp: float, vol: float | None) -> None:
            self.bars.on_tick(sym, ltp, cum_volume=vol)
            self._check_positions_sl_tp()

        kb = KotakNeoBroker(
            segment=self.settings.execution.kotak_segment,
            product=self.settings.execution.kotak_product,
            on_tick=_on_kotak_tick,
        )
        info = kb.login(totp=totp)
        missing = kb.load_tokens(self.symbols)
        if not kb.sym2tok:
            raise RuntimeError("No configured universe symbols could be mapped to Kotak tokens")

        # Backfill real intraday bars & official previous closes so VWAP/ORB/EMA are live immediately
        self._record_event("INFO", "KOTAK", f"Backfilling real intraday bars for {today_str} (yfinance + Kotak)...")
        yf_res = fetch_yfinance_session(self.symbols, interval="1m", period="5d", source_tag="KOTAK")
        self.bars.reset("KOTAK")
        loaded_from_yf = 0
        if yf_res.get("ok"):
            for sym, (bars, prev_close) in yf_res["data"].items():
                self.bars.seed_bars(sym, bars, prev_close=prev_close)
                loaded_from_yf += 1
            self.session_date = yf_res["session_date"]
            self.data_interval = yf_res["interval"]

        # Enrich with Kotak same-day historical_data when market is open / trading day
        kotak_backfilled = 0
        if clock.is_trading_day(now_ist) and clock.minutes_of_day(now_ist) >= clock.hhmm_to_minutes(self.settings.session.market_open):
            k_bars = fetch_kotak_intraday(
                kb.client,
                self.settings.execution.kotak_segment,
                kb.sym2tok,
                today_str,
                interval="1min",
                pace_s=0.15,
            )
            for sym, bars in k_bars.items():
                if bars:
                    self.bars.seed_bars(sym, bars, prev_close=self.bars.get_prev_close(sym))
                    kotak_backfilled += 1
            if kotak_backfilled:
                self.session_date = today_str
                self.data_interval = "1m"

        kb.start_feed()
        with self._lock:
            if self.kotak:
                self.kotak.stop_feed()
            self.kotak = kb
            self.feed_mode = "KOTAK"
            self.data_loaded_count = max(loaded_from_yf, kotak_backfilled)
            self.data_missing = missing
            self.data_status = f"KOTAK live · {len(kb.sym2tok)}/{len(self.symbols)} tokens · backfill yf={loaded_from_yf} k={kotak_backfilled}"

        self.scan_once()
        self._record_event(
            "OK",
            "KOTAK",
            f"Streaming {len(kb.sym2tok)}/{len(self.symbols)} symbols (backfill: yf={loaded_from_yf}, kotak={kotak_backfilled})",
        )
        return {
            **info,
            "mapped": len(kb.sym2tok),
            "universe_count": len(self.symbols),
            "missing": missing,
            "backfill_yf": loaded_from_yf,
            "backfill_kotak": kotak_backfilled,
            "diag": kb.diag(),
        }

    def disconnect_kotak(self) -> None:
        with self._lock:
            if self.kotak:
                self.kotak.stop_feed()
            self.exec_mode = "PAPER"
            self.auto_exec = False
        self.load_real_data(async_bg=False)
        self._record_event("WARN", "KOTAK", "Disconnected Kotak Neo; reverted safely to yfinance / PAPER")

    # ------------------------------------------------------------------ ML Meta-Filter
    def ml_status(self) -> dict[str, Any]:
        return {
            **self.ml.status(),
            "busy": self._ml_busy,
            "task_msg": self._ml_task_msg,
            "dataset": self.store.bars_5m_summary(),
            "runs": self.store.recent_ml_runs(limit=6),
        }

    def run_ml_backfill(self, source: str = "yf", days: int = 180) -> dict[str, Any]:
        with self._lock:
            if self._ml_busy:
                return {"ok": False, "error": "Another ML task is already running"}
            self._ml_busy = True
            self._ml_task_msg = f"Backfilling 5m history ({source})..."
        try:
            if source == "kotak":
                if not self.kotak or not self.kotak.connected or not self.kotak.sym2tok:
                    return {"ok": False, "error": "Connect Kotak Neo first for multi-month Kotak backfill"}
                res = backfill_kotak_5m(
                    self.store,
                    self.kotak.client,
                    self.settings.execution.kotak_segment,
                    self.kotak.sym2tok,
                    days=days,
                )
            else:
                res = backfill_yfinance_5m(self.store, self.symbols, period=self.settings.ml.backfill_period)

            if res.get("ok"):
                s = res["summary"]
                msg = f"Backfill OK: {s['rows']} rows, {s['sessions']} sessions ({s['first_date']}..{s['last_date']})"
                self._ml_task_msg = msg
                self._record_event("OK", "ML", msg)
            else:
                self._ml_task_msg = f"Backfill failed: {res.get('error')}"
                self._record_event("ERR", "ML", self._ml_task_msg)
            return res
        finally:
            with self._lock:
                self._ml_busy = False

    def run_ml_train(self) -> dict[str, Any]:
        with self._lock:
            if self._ml_busy:
                return {"ok": False, "error": "Another ML task is already running"}
            self._ml_busy = True
            self._ml_task_msg = "Training walk-forward ML meta-filter..."
        try:
            res = train_meta_filter(self.store, self.settings, self.universe)
            if res.get("ok"):
                self.ml.reload()
                m = res["metrics"]
                msg = (
                    f"Trained {m['model_name']}: AUC {m['oos_auc']:.3f}, "
                    f"OOS unfilt PF {m['unfiltered']['pf']:.2f} vs filt PF {m['filtered']['pf']:.2f} "
                    f"({m['filtered']['trades']} trd)"
                )
                self._ml_task_msg = msg
                self._record_event("OK", "ML", msg)
            else:
                self._ml_task_msg = f"Train failed: {res.get('error')}"
                self._record_event("ERR", "ML", self._ml_task_msg)
            return res
        finally:
            with self._lock:
                self._ml_busy = False

    # ------------------------------------------------------------------ Edge Lab
    def edge_status(self) -> dict[str, Any]:
        latest = self.store.latest_edge_run()
        if latest is None:
            p = self.settings.models_path / "edge_lab_latest.json"
            if p.exists():
                import json
                latest = json.loads(p.read_text(encoding="utf-8"))
        return {
            "busy": self._edge_busy,
            "task_msg": self._edge_task_msg,
            "active_preset": self.active_preset,
            "strategy": self.settings.strategy.model_dump(),
            "report": latest,
        }

    def run_edge_sweep(self) -> dict[str, Any]:
        with self._lock:
            if self._edge_busy:
                return {"ok": False, "error": "Edge Lab sweep already running"}
            self._edge_busy = True
            self._edge_task_msg = "Running Train/OOS sweep over 60d bars..."
        try:
            res = run_edge_lab(self.store, self.settings, symbols=self.symbols)
            if res.get("ok"):
                best = res["results"][0]
                msg = (
                    f"Best Train: {best['preset_id']} | "
                    f"OOS PF {best['oos']['pf']:.2f}, Exp {best['oos']['exp_r']:+.3f}R [{best['verdict']}]"
                )
                self._edge_task_msg = msg
                self._record_event("OK" if best["verdict"] == "PASS" else "WARN", "EDGE", msg)
            else:
                self._edge_task_msg = f"Failed: {res.get('error')}"
                self._record_event("ERR", "EDGE", self._edge_task_msg)
            return res
        finally:
            with self._lock:
                self._edge_busy = False

    def apply_edge_preset(self, preset_id: str, *, _silent: bool = False) -> tuple[bool, str]:
        p = next((x for x in PRESETS if x.preset_id == preset_id), None)
        if p is None:
            return False, f"Unknown preset: {preset_id}"
        with self._lock:
            s = self.settings.strategy
            s.orb_breakout_enabled = "ORB_BRK" in p.setups
            s.vwap_pullback_enabled = "VWAP_PULLBACK" in p.setups
            s.momentum_enabled = "MOMENTUM" in p.setups
            s.market_direction_gate = p.market_direction_gate
            s.breadth_long_min = p.breadth_long_min
            s.breadth_short_max = p.breadth_short_max
            s.htf_stock_trend = p.htf_stock_trend
            s.htf_nifty_trend = p.htf_nifty_trend
            s.min_rvol = p.min_rvol
            s.atr_stop_mult = p.atr_stop_mult
            s.rr_target = p.rr_target
            s.entry_start_min = p.entry_start_min
            s.entry_end_min = p.entry_end_min
            s.allow_short = p.allow_short
            self.active_preset = p.preset_id
        if not _silent:
            self._persist_state()
            self.scan_once()
            msg = f"Applied preset {p.preset_id} ({p.label})"
            self._record_event("INFO", "EDGE", msg)
            return True, msg
        return True, p.preset_id

    # ------------------------------------------------------------------ Ops & Reconciliation
    def reconcile_positions(self) -> dict[str, Any]:
        if not self.kotak or not self.kotak.connected:
            self._last_recon_result = {"ok": False, "detail": "Kotak Neo not connected", "diffs": []}
            return self._last_recon_result
        try:
            broker_book = {k: v for k, v in self.kotak.net_positions().items() if v != 0}
            with self._lock:
                local_book = {
                    s: (p.qty if p.side == "BUY" else -p.qty)
                    for s, p in self.positions.items()
                    if p.mode == "LIVE"
                }
            all_syms = sorted(set(broker_book) | set(local_book))
            diffs = []
            for s in all_syms:
                bq = broker_book.get(s, 0)
                lq = local_book.get(s, 0)
                if bq != lq:
                    diffs.append({"symbol": s, "broker_qty": bq, "local_qty": lq})
            ok = len(diffs) == 0
            detail = "Broker & local LIVE positions match" if ok else f"{len(diffs)} mismatch(es) detected!"
            self._last_recon_result = {"ok": ok, "detail": detail, "diffs": diffs}
            if not ok:
                self._record_event("ERR", "RECON", f"{detail} {diffs}")
            return self._last_recon_result
        except Exception as e:
            self._last_recon_result = {"ok": False, "detail": f"Reconcile failed: {e}", "diffs": []}
            self._record_event("ERR", "RECON", self._last_recon_result["detail"])
            return self._last_recon_result

    def preflight_report(self, *, check_ip: bool = False) -> dict[str, Any]:
        edge_rep = self.store.latest_edge_run()
        edge_verdict = edge_rep.get("best_verdict", "NONE") if edge_rep else "NONE"
        return run_preflight_checks(
            self.settings,
            db_stats=self.store.stats(),
            ml_loaded=self.ml.status()["loaded"],
            ml_mode=self.ml.mode,
            edge_verdict=edge_verdict,
            lock_held=self.instance_lock.held,
            check_ip=check_ip,
        )

    # ------------------------------------------------------------------ queries
    def get_bars(self, symbol: str, timeframe: str = "1m", limit: int = 120) -> list[dict[str, Any]]:
        df = self.bars.get_bars_df(symbol.upper(), timeframe=timeframe)
        if df.empty:
            return []
        orb_n = 3 if (timeframe == "5m" or self.data_interval == "5m") else 15
        enr = enrich_bars(df, orb_bars=orb_n).tail(limit)
        out = []
        for _, r in enr.iterrows():
            ts = r["ts"]
            out.append(
                {
                    "ts": ts.strftime("%H:%M") if hasattr(ts, "strftime") else str(ts),
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": int(float(r["volume"])),
                    "vwap": round(float(r["vwap"]), 2),
                    "ema9": round(float(r["ema9"]), 2),
                    "ema21": round(float(r["ema21"]), 2),
                    "orb_high": round(float(r["orb_high"]), 2),
                    "orb_low": round(float(r["orb_low"]), 2),
                }
            )
        return out

    def state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            pos_list = [asdict(p) for p in self.positions.values()]
            unrealized = round(sum(p.unrealized_pnl for p in self.positions.values()), 2)
            equity = round(self.settings.capital.initial_capital + self.realized_pnl + unrealized, 2)
            daily_pnl = round(self.realized_pnl + unrealized, 2)
            loss_limit = round(self.settings.capital.initial_capital * (self.settings.capital.max_daily_loss_pct / 100.0), 2)
            loss_buffer = round(loss_limit + daily_pnl, 2)
            total_closed = self.wins_today + self.losses_today
            win_rate = round((self.wins_today / total_closed) * 100.0, 1) if total_closed > 0 else 0.0
            adv = sum(1 for r in self.watchlist if r.get("chg_pct", 0) >= 0)
            dec = max(0, len(self.watchlist) - adv)
            notional = round(sum(p.entry_price * p.qty for p in self.positions.values()), 2)
            leverage_used = round(notional / self.settings.capital.initial_capital, 2)

            return {
                "clock": clock.clock_snapshot(self.settings.session),
                "data": {
                    "session_date": self.session_date,
                    "interval": self.data_interval,
                    "loaded": self.data_loaded_count,
                    "total": len(self.symbols),
                    "missing": self.data_missing[:8],
                    "status": self.data_status,
                    "loading": self._loading_data,
                },
                "engine": {
                    "running": self.running,
                    "killed": self.killed,
                    "feed_mode": self.feed_mode,
                    "exec_mode": self.exec_mode,
                    "auto_exec": self.auto_exec,
                    "last_scan": self.last_scan_ts,
                    "ticks_total": self.bars.tick_count,
                    "ticks_per_sec": self.ticks_per_sec,
                },
                "kpis": {
                    "capital": self.settings.capital.initial_capital,
                    "equity": equity,
                    "realized_pnl": self.realized_pnl,
                    "unrealized_pnl": unrealized,
                    "daily_pnl": daily_pnl,
                    "daily_loss_limit": loss_limit,
                    "daily_loss_buffer": loss_buffer,
                    "open_positions": len(pos_list),
                    "max_positions": self.settings.capital.max_positions,
                    "trades_today": self.trades_today,
                    "wins": self.wins_today,
                    "losses": self.losses_today,
                    "win_rate": win_rate,
                    "notional": notional,
                    "leverage_used": leverage_used,
                    "max_leverage": self.settings.capital.max_leverage,
                },
                "breadth": {"adv": adv, "dec": dec, "total": len(self.watchlist)},
                "kotak": {
                    "creds": kotak_creds_status(),
                    "diag": self.kotak.diag() if self.kotak else {"connected": False, "ws_state": "disconnected"},
                },
                "regime": self.regime,
                "ml": {
                    "loaded": self.ml.status()["loaded"],
                    "mode": self.ml.mode,
                    "min_prob": self.ml.min_prob,
                    "busy": self._ml_busy,
                    "task_msg": self._ml_task_msg,
                },
                "ops": {
                    "lock_held": self.instance_lock.held,
                    "active_preset": self.active_preset,
                    "reconcile": self._last_recon_result,
                    "auto_sq_date": self._auto_sq_date,
                },
                "positions": pos_list,
                "watchlist": self.watchlist,
                "signals": list(self.signals_mem)[:30],
                "events": list(self.events_mem)[:40],
                "db": self.store.stats(),
            }

    def _record_event(self, level: str, category: str, message: str) -> None:
        now = clock.now_ist_or_none()
        stamp_str = now.strftime("%H:%M:%S") if now is not None else "--:--:--"
        eid = f"E{uuid.uuid4().hex[:8].upper()}"
        self._log.info("%s | [%s] %s: %s", stamp_str, level, category, message)
        if now is not None:
            self.store.log_event(eid, now.floor("us").to_pydatetime().replace(tzinfo=None), level, category, message)
        with self._lock:
            self.events_mem.appendleft(
                {
                    "event_id": eid,
                    "ts": stamp_str,
                    "level": level,
                    "category": category,
                    "message": message,
                }
            )
