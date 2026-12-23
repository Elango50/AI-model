"""Kotak Neo v3.0.13 Bridge & MockNifty50Feed with STRICTLY GATED Live Ordering.

Safety interlocks on ALL mutating order calls (`place_limit_order`, `place_sl_order`,
`modify_sl_order`, `cancel_order`):
1. `live_orders_armed` defaults to `False` on EVERY launch (never persisted).
2. Arming requires explicit confirmation phrase (`ENABLE_LIVE_ORDERS`) + active Kotak session.
3. All prices are tick-rounded to ₹0.05; uses `L` / `SL` orders only (never `MKT` / `SL-M`).
4. Explicit `stCode` 100008 / 1037 static-IP error handling matching our Phase 0 audit.
5. Unfilled entry LIMIT orders are cancelled automatically after 4s so nothing lingers unmanaged.
"""
from __future__ import annotations

import asyncio
import math
import random
import socket
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd
import pyotp
import pytz

from core import clock
from core.config import UniverseItem, kotak_symbol, load_kotak_creds_runtime
from core.cost_tax_gate import round_tick

from .scrip_master import sync_scrip_master_to_duckdb

IST_TZ = pytz.timezone("Asia/Kolkata")
NIFTY_INDEX_SYM = "NIFTY 50"
LIVE_ARM_PHRASE = "ENABLE_LIVE_ORDERS"


def _norm_token(x: Any) -> str:
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s


class MockNifty50Feed:
    """Deterministic offline 5m simulator covering configured equities + NIFTY 50 index."""

    def __init__(self, universe: list[UniverseItem], seed: int = 2026):
        self.universe = list(universe)
        self.rng = random.Random(seed)
        self.prices: dict[str, float] = {}
        self.prev_close: dict[str, float] = {}
        self.drift: dict[str, float] = {}
        self.cursor = 0
        self._init_symbols()

    def _init_symbols(self) -> None:
        self.prev_close[NIFTY_INDEX_SYM] = 24800.0
        self.prices[NIFTY_INDEX_SYM] = 24845.0
        self.drift[NIFTY_INDEX_SYM] = 0.00018

        for item in self.universe:
            pc = round_tick(item.base_price)
            gap = self.rng.gauss(0.0015, 0.004)
            self.prev_close[item.symbol] = pc
            self.prices[item.symbol] = round_tick(pc * (1.0 + gap))
            self.drift[item.symbol] = self.rng.uniform(-0.0002, 0.00055)

    def seed_5m_history(self, bars_count: int = 20) -> dict[str, tuple[list[dict[str, Any]], float]]:
        now = clock.now_ist_or_none()
        if now is not None:
            end_dt = now.astimezone(IST_TZ).replace(second=0, microsecond=0, tzinfo=None)
        else:
            end_dt = datetime(2026, 12, 18, 11, 0)
        end_dt = end_dt - timedelta(minutes=end_dt.minute % 5)
        start_dt = end_dt - timedelta(minutes=5 * bars_count)

        out: dict[str, tuple[list[dict[str, Any]], float]] = {}
        all_syms = [NIFTY_INDEX_SYM] + [u.symbol for u in self.universe]

        for idx_i, sym in enumerate(all_syms):
            px = self.prices[sym]
            bars: list[dict[str, Any]] = []
            pv = 0.0
            vv = 0.0
            is_idx = sym == NIFTY_INDEX_SYM
            strong_trend = (not is_idx) and (idx_i % 6 == 1)
            dir_s = 1.0 if (strong_trend or self.drift[sym] >= 0) else -1.0

            for k in range(bars_count):
                ts = start_dt + timedelta(minutes=5 * k)
                vol_mult = 2.6 if (strong_trend and k >= bars_count - 4) else self.rng.uniform(0.8, 1.4)
                step = (0.0032 if (strong_trend and k >= bars_count - 4) else 0.0007) * dir_s
                ret = step + self.rng.gauss(0.0, 0.0028 if not is_idx else 0.0012)
                o = px
                c = max(10.0, round_tick(o * math.exp(ret)))
                wick = abs(o * self.rng.uniform(0.0012, 0.0030))
                h = round_tick(max(o, c) + wick)
                lo = round_tick(max(10.0, min(o, c) - wick))
                base_v = 250000.0 if is_idx else max(15000.0, 8_000_000.0 / max(px, 50.0))
                vol = round(base_v * vol_mult * self.rng.uniform(0.75, 1.35), 0)
                pv += ((h + lo + c) / 3.0) * vol
                vv += vol
                bars.append(
                    {
                        "trade_date": ts.strftime("%Y-%m-%d"),
                        "ts": ts,
                        "symbol": sym,
                        "open": o,
                        "high": h,
                        "low": lo,
                        "close": c,
                        "volume": vol,
                        "vwap": round(pv / vv, 2) if vv > 0 else c,
                    }
                )
                px = c
            self.prices[sym] = px
            out[sym] = (bars, self.prev_close[sym])
        return out

    def next_ticks(self, count: int = 12) -> list[tuple[str, float, float]]:
        syms = [NIFTY_INDEX_SYM] + [u.symbol for u in self.universe]
        out: list[tuple[str, float, float]] = []
        for _ in range(min(count, len(syms))):
            sym = syms[self.cursor % len(syms)]
            self.cursor += 1
            px = self.prices[sym]
            sigma = 0.0006 if sym == NIFTY_INDEX_SYM else 0.0012
            ret = self.drift.get(sym, 0.0) * 0.2 + self.rng.gauss(0.0, sigma)
            new_px = max(10.0, round_tick(px * math.exp(ret)))
            self.prices[sym] = new_px
            dv = round(max(100.0, 350000.0 / max(px, 50.0)) * self.rng.uniform(0.5, 2.0), 0)
            out.append((sym, new_px, dv))
        return out


class KotakNeoV3Bridge:
    """Production Kotak Neo v3.0.13 Bridge (Data + OrderFeed + Strictly Gated Live Ordering)."""

    def __init__(
        self,
        *,
        segment: str = "nse_cm",
        product: str = "MIS",
        on_tick: Callable[[str, float, float | None], None] | None = None,
        on_position_update: Callable[[dict[str, Any]], None] | None = None,
        on_order_update: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.segment = segment
        self.product = product
        self.on_tick = on_tick
        self.on_position_update = on_position_update
        self.on_order_update = on_order_update

        self.client = None
        self.connected = False
        self.live_orders_armed = False  # HARD SAFETY DEFAULT: ALWAYS DISARMED ON STARTUP
        self.sym2tok: dict[str, str] = {}
        self.tok2sym: dict[str, str] = {}
        self.ws_state = "disconnected"
        self.order_ws_state = "disconnected"
        self.last_tick_mono = 0.0
        self.last_watchdog_mono = 0.0
        self.ws_msgs = 0
        self.last_error = ""
        self._stop = False
        self._sfeed_thread: threading.Thread | None = None
        self._ofeed_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ auth & arming
    def login(self, totp: str | None = None) -> dict[str, Any]:
        creds = load_kotak_creds_runtime()
        missing = [k for k in ("consumer_key", "mobile", "ucc", "mpin") if not creds[k]]
        if missing:
            raise RuntimeError(f"Missing Kotak credentials in .env: {', '.join(missing)}")

        code = (totp or "").strip()
        if not code:
            if not creds["totp_secret"]:
                raise RuntimeError("Enter the 6-digit TOTP code or configure KOTAK_TOTP_SECRET in .env")
            code = pyotp.TOTP(creds["totp_secret"]).now()
        if not code.isdigit() or len(code) != 6:
            raise RuntimeError("TOTP must be a 6-digit numeric code")

        for host in ("mis.kotaksecurities.com", "sfeed.kotaksecurities.com"):
            try:
                socket.gethostbyname(host)
            except OSError as e:
                raise RuntimeError(f"DNS lookup failed for {host}: {e}") from e

        from neo_api_client import NeoAPI

        self.client = NeoAPI(
            consumer_key=creds["consumer_key"],
            environment=creds.get("environment", "prod"),
        )
        r1 = self.client.totp_login(mobile_number=creds["mobile"], ucc=creds["ucc"], totp=code)
        self._raise_if_error(r1, "TOTP login")
        r2 = self.client.totp_validate(mpin=creds["mpin"])
        self._raise_if_error(r2, "MPIN validation")
        self.connected = True
        self.live_orders_armed = False
        return {"connected": True, "live_orders_armed": False, "environment": creds.get("environment", "prod")}

    def arm_live_orders(self, confirm_phrase: str) -> tuple[bool, str]:
        if not self.connected:
            return False, "Connect Kotak Neo first"
        if confirm_phrase.strip() != LIVE_ARM_PHRASE:
            return False, f"Exact confirmation phrase required: {LIVE_ARM_PHRASE}"
        self.live_orders_armed = True
        return True, "LIVE orders ARMED for this session"

    def disarm_live_orders(self) -> None:
        self.live_orders_armed = False

    def _require_armed(self) -> None:
        if not self.connected or not self.client:
            raise RuntimeError("Kotak Neo is not connected")
        if not self.live_orders_armed:
            raise RuntimeError("LIVE ordering is DISARMED — confirm ENABLE_LIVE_ORDERS first")

    @staticmethod
    def _raise_if_error(r: Any, step: str) -> None:
        if isinstance(r, dict):
            code = str(r.get("stCode", ""))
            if code == "100008":
                raise RuntimeError(f"{step} rejected (stCode 100008): outbound IP not whitelisted in Kotak Neo > Trade API")
            if code == "1037":
                raise RuntimeError(f"{step} rejected (stCode 1037): session IP mismatch — log in again from this machine")
            err = r.get("Error") or r.get("error") or r.get("Error Message") or r.get("errMsg")
            if err:
                raise RuntimeError(f"{step} failed: {err}")
            if str(r.get("stat", "")).lower() == "not_ok":
                raise RuntimeError(f"{step} failed: {r}")

    # ------------------------------------------------------------------ scrip master & backfill
    def load_tokens_from_scrip_master(self, symbols: list[str]) -> list[str]:
        if not self.client:
            raise RuntimeError("Kotak client not connected")
        res = sync_scrip_master_to_duckdb(self.client, symbols, segment=self.segment)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "Scrip master sync failed"))
        self.sym2tok = dict(res["sym2tok"])
        self.tok2sym = {v: k for k, v in self.sym2tok.items()}
        return list(res.get("missing", []))

    @staticmethod
    def _rate_limited(r: Any) -> bool:
        if isinstance(r, dict) and r.get("data"):
            return False
        if isinstance(r, (list, tuple)):
            return False
        t = (" ".join(str(r.get(k, "")) for k in ("stCode", "stat", "Error", "error", "errMsg", "message", "emsg", "code")) if isinstance(r, dict) else str(r)).lower()
        return "429" in t or "rate limit" in t or "too many" in t

    def fetch_today_5m_backfill(self, trade_date: str, symbols: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
        """Today's 5m bars per symbol. Kotak rate-limits hard: pace requests and retry 429s with backoff
        (previously rate-limited symbols were silently skipped, leaving ~70% of the universe empty)."""
        if not self.client or not self.sym2tok:
            return {}
        out: dict[str, list[dict[str, Any]]] = {}
        for sym, tok in self.sym2tok.items():
            if symbols is not None and sym not in symbols:
                continue
            try:
                r = None
                for attempt in range(4):
                    try:
                        r = self.client.historical_data(
                            neosymbol=f"{self.segment}|{tok}",
                            interval="5min",
                            from_date=trade_date,
                            to_date=trade_date,
                        )
                    except Exception as e:  # noqa: BLE001
                        r = str(e)
                    if not self._rate_limited(r):
                        break
                    time.sleep(2.0 * (attempt + 1))
                candles = r.get("data", {}).get("candles") if isinstance(r, dict) else None
                if not candles:
                    continue
                df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
                idx = pd.to_datetime(df.pop("ts"), utc=False)
                idx = idx.dt.tz_localize(IST_TZ) if idx.dt.tz is None else idx.dt.tz_convert(IST_TZ)
                df.index = idx
                mins = df.index.hour * 60 + df.index.minute
                df = df[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
                bars = []
                pv = 0.0
                vv = 0.0
                for ts, row in df.iterrows():
                    h, lo, c, v = float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"])
                    pv += ((h + lo + c) / 3.0) * v
                    vv += v
                    bars.append(
                        {
                            "trade_date": trade_date,
                            "ts": ts.to_pydatetime().replace(tzinfo=None),
                            "symbol": sym,
                            "open": round(float(row["open"]), 2),
                            "high": round(h, 2),
                            "low": round(lo, 2),
                            "close": round(c, 2),
                            "volume": round(v, 0),
                            "vwap": round(pv / vv, 2) if vv > 0 else round(c, 2),
                        }
                    )
                if bars:
                    out[sym] = bars
            except Exception:
                continue
            time.sleep(0.7)  # Gentle Kotak pacing (prevents HTTP 429 rate limit)
        return out

    # ------------------------------------------------------------------ gated live ordering
    def place_limit_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        *,
        tag: str = "COPILOT",
        wait_fill_sec: float = 4.0,
        cancel_if_unfilled: bool = True,
    ) -> dict[str, Any]:
        """Place a tick-rounded DAY MIS Limit (`L`) order; auto-cancels if unfilled within wait_fill_sec."""
        self._require_armed()
        tx = "B" if side.upper() == "BUY" else "S"
        lim_px = round_tick(price)
        r = self.client.place_order(
            exchange_segment=self.segment,
            product=self.product,
            price=f"{lim_px:.2f}",
            order_type="L",
            quantity=str(int(qty)),
            validity="DAY",
            trading_symbol=kotak_symbol(symbol),
            transaction_type=tx,
            amo="NO",
            disclosed_quantity="0",
            trigger_price="0",
            tag=tag,
        )
        self._raise_if_error(r, f"LIMIT {side} {symbol}")
        oid = self._extract_oid(r)
        out = {
            "order_id": oid,
            "price": lim_px,
            "status": "open",
            "order_type": "L",
            "filled_quantity": 0,
            "unfilled_quantity": int(qty),
        }

        deadline = time.monotonic() + max(0.0, wait_fill_sec)
        while time.monotonic() < deadline:
            try:
                st = self.order_status(oid)
            except Exception as e:
                out.update(status="uncertain", error=f"Order status unavailable: {e}")
                return out
            out["filled_quantity"] = st["filled_quantity"]
            out["unfilled_quantity"] = st["unfilled_quantity"]
            if st["price"]:
                out["price"] = st["price"]
            if st["status"] == "complete":
                if out["filled_quantity"] == 0:
                    out["filled_quantity"] = int(qty)
                    out["unfilled_quantity"] = 0
                out.update(status="complete", price=st["price"] or lim_px)
                return out
            if st["status"] == "rejected":
                raise RuntimeError(f"Order {oid} rejected: {st}")
            time.sleep(0.5)

        if cancel_if_unfilled:
            try:
                self.cancel_order(oid)
            except Exception as e:
                out["cancel_error"] = str(e)
            try:
                st = self.order_status(oid)
            except Exception as e:
                out.update(status="uncertain", error=f"Post-cancel status unavailable: {e}")
                return out
            out["filled_quantity"] = st["filled_quantity"]
            out["unfilled_quantity"] = st["unfilled_quantity"]
            if st["price"]:
                out["price"] = st["price"]
            if st["status"] == "complete":
                if out["filled_quantity"] == 0:
                    out["filled_quantity"] = int(qty)
                    out["unfilled_quantity"] = 0
                out.update(status="complete", price=st["price"] or lim_px)
                return out
            if st["status"] == "cancelled":
                out["status"] = "partial" if st["filled_quantity"] > 0 else "cancelled_unfilled"
            else:
                out["status"] = "uncertain"
        else:
            st = self.order_status(oid)
            out["filled_quantity"] = st["filled_quantity"]
            out["unfilled_quantity"] = st["unfilled_quantity"]
            out["status"] = "partial" if st["filled_quantity"] > 0 else (
                "open" if st["status"] == "open" else "uncertain"
            )
        return out

    def place_sl_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        trigger: float,
        price: float,
        *,
        tag: str = "COPILOT-SL",
    ) -> dict[str, Any]:
        """Place a Stop-Loss LIMIT (`SL`) protective order (avoids undocumented SL-M)."""
        self._require_armed()
        tx = "B" if side.upper() == "BUY" else "S"
        trig_px = round_tick(trigger)
        lim_px = round_tick(price)
        r = self.client.place_order(
            exchange_segment=self.segment,
            product=self.product,
            price=f"{lim_px:.2f}",
            order_type="SL",
            quantity=str(int(qty)),
            validity="DAY",
            trading_symbol=kotak_symbol(symbol),
            transaction_type=tx,
            amo="NO",
            disclosed_quantity="0",
            trigger_price=f"{trig_px:.2f}",
            tag=tag,
        )
        self._raise_if_error(r, f"SL {side} {symbol}")
        oid = self._extract_oid(r)
        return {"order_id": oid, "trigger": trig_px, "price": lim_px, "status": "open", "order_type": "SL"}

    def modify_sl_order(self, order_id: str, trigger: float, price: float, qty: int) -> dict[str, Any]:
        self._require_armed()
        trig_px = round_tick(trigger)
        lim_px = round_tick(price)
        r = self.client.modify_order(
            order_id=str(order_id),
            price=f"{lim_px:.2f}",
            trigger_price=f"{trig_px:.2f}",
            quantity=str(int(qty)),
            order_type="SL",
            validity="DAY",
        )
        self._raise_if_error(r, f"MODIFY SL {order_id}")
        return {"order_id": str(order_id), "trigger": trig_px, "price": lim_px, "status": "modified"}

    def cancel_order(self, order_id: str) -> bool:
        self._require_armed()
        r = self.client.cancel_order(order_id=str(order_id))
        return not (isinstance(r, dict) and (r.get("error") or r.get("Error")))

    # ------------------------------------------------------------------ CNC (delivery) orders for the swing book
    # NOTE: written against the same neo_api_client.place_order contract as the MIS path but NOT yet exercised against the live
    # broker. Run a 1-share smoke test (entry, SL, cancel, exit) and confirm the CNC/AMO field values before real size.
    def place_cnc_limit(self, symbol: str, side: str, qty: int, price: float, *, amo: bool = True, tag: str = "SWING") -> dict[str, Any]:
        self._require_armed()
        r = self.client.place_order(
            exchange_segment=self.segment, product="CNC", price=f"{round_tick(price):.2f}", order_type="L",
            quantity=str(int(qty)), validity="DAY", trading_symbol=kotak_symbol(symbol),
            transaction_type="B" if side.upper() == "BUY" else "S", amo="YES" if amo else "NO",
            disclosed_quantity="0", trigger_price="0", tag=tag,
        )
        self._raise_if_error(r, f"CNC LIMIT {side} {symbol}")
        return {"order_id": self._extract_oid(r), "price": round_tick(price), "status": "open"}

    def place_cnc_sl(self, symbol: str, side: str, qty: int, trigger: float, price: float, *, tag: str = "SWING-SL") -> dict[str, Any]:
        self._require_armed()
        r = self.client.place_order(
            exchange_segment=self.segment, product="CNC", price=f"{round_tick(price):.2f}", order_type="SL",
            quantity=str(int(qty)), validity="DAY", trading_symbol=kotak_symbol(symbol),
            transaction_type="B" if side.upper() == "BUY" else "S", amo="NO",
            disclosed_quantity="0", trigger_price=f"{round_tick(trigger):.2f}", tag=tag,
        )
        self._raise_if_error(r, f"CNC SL {side} {symbol}")
        return {"order_id": self._extract_oid(r), "trigger": round_tick(trigger), "status": "open"}

    def holdings(self) -> list[dict[str, Any]]:
        if not self.client or not self.connected:
            return []
        r = self._read(self.client.holdings, "holdings")
        return (r.get("data") if isinstance(r, dict) else r) or []

    @staticmethod
    def _extract_oid(r: Any) -> str:
        d = r.get("data") if isinstance(r, dict) else None
        oid = str(r.get("nOrdNo") or (d.get("nOrdNo") if isinstance(d, dict) else ""))
        if not oid or oid == "None":
            raise RuntimeError(f"Unknown order response (no nOrdNo): {r}")
        return oid

    def order_status(self, oid: str) -> dict[str, Any]:
        for o in self.order_report():
            if str(o.get("nOrdNo")) == str(oid):
                st = str(o.get("ordSt", "")).lower()
                px = o.get("avgPrc") or o.get("prc")
                try:
                    filled_qty = max(0, int(float(o.get("fldQty") or 0)))
                except (TypeError, ValueError):
                    filled_qty = 0
                try:
                    unfilled_qty = max(0, int(float(o.get("unFldSz") or 0)))
                except (TypeError, ValueError):
                    unfilled_qty = 0
                status = (
                    "complete" if st in ("complete", "traded", "filled")
                    else "rejected" if st.startswith("reject")
                    else "cancelled" if st.startswith("cancel")
                    else "open"
                )
                return {
                    "status": status,
                    "price": float(px) if px not in (None, "", "0") else None,
                    "filled_quantity": filled_qty,
                    "unfilled_quantity": unfilled_qty,
                    "raw": st,
                }
        return {
            "status": "unknown",
            "price": None,
            "filled_quantity": 0,
            "unfilled_quantity": 0,
            "raw": "unknown",
        }

    # ------------------------------------------------------------------ streams & watchdog
    def start_streams(self) -> None:
        self._stop = False
        self._sfeed_thread = threading.Thread(target=lambda: asyncio.run(self._sfeed_loop()), daemon=True, name="kotak-sfeed")
        self._ofeed_thread = threading.Thread(target=lambda: asyncio.run(self._order_feed_loop()), daemon=True, name="kotak-ofeed")
        self._watchdog_thread = threading.Thread(target=self._rest_watchdog_loop, daemon=True, name="kotak-watchdog")
        self._sfeed_thread.start()
        self._ofeed_thread.start()
        self._watchdog_thread.start()

    def stop_streams(self) -> None:
        self._stop = True
        self.connected = False
        self.live_orders_armed = False
        self.ws_state = "stopped"
        self.order_ws_state = "stopped"

    async def _sfeed_loop(self) -> None:
        from neo_api_client.websocket.feed import WsToken

        toks = [WsToken(self.segment, t) for t in self.sym2tok.values()]
        while not self._stop:
            try:
                self.ws_state = "connecting"
                async with self.client.create_websocket() as ws:
                    for i in range(0, len(toks), 50):
                        await ws.subscribe_scrips(toks[i : i + 50])
                    self.ws_state = "subscribed"
                    async for msg in ws:
                        if self._stop:
                            break
                        tk = _norm_token(getattr(msg, "instrument_token", ""))
                        ltp = getattr(msg, "last_traded_price", None)
                        sym = self.tok2sym.get(tk)
                        if ltp is not None and sym and float(ltp) > 0:
                            vol = getattr(msg, "volume_traded_today", None)
                            self.ws_msgs += 1
                            self.last_tick_mono = time.monotonic()
                            if self.on_tick:
                                self.on_tick(sym, float(ltp), float(vol) if vol is not None else None)
            except Exception as e:
                self.ws_state = "reconnecting"
                self.last_error = f"sfeed: {type(e).__name__}: {e}"
                for _ in range(10):
                    if self._stop:
                        break
                    await asyncio.sleep(0.5)

    async def _order_feed_loop(self) -> None:
        while not self._stop:
            try:
                self.order_ws_state = "connecting"
                async with self.client.create_order_feed() as ofeed:
                    self.order_ws_state = "connected"
                    async for msg in ofeed:
                        if self._stop:
                            break
                        tname = type(msg).__name__
                        data = getattr(msg, "data", None) or msg
                        prod = str(getattr(data, "prod", "") or (data.get("prod", "") if isinstance(data, dict) else "")).upper()
                        if prod and prod not in ("MIS", "BO", "CO"):
                            continue
                        payload = data.model_dump() if hasattr(data, "model_dump") else (dict(data) if isinstance(data, dict) else {})
                        if "Position" in tname and self.on_position_update:
                            self.on_position_update(payload)
                        elif "Order" in tname and self.on_order_update:
                            self.on_order_update(payload)
            except Exception as e:
                self.order_ws_state = "reconnecting"
                self.last_error = f"order_feed: {type(e).__name__}: {e}"
                for _ in range(10):
                    if self._stop:
                        break
                    await asyncio.sleep(0.5)

    def _rest_watchdog_loop(self) -> None:
        while not self._stop:
            for _ in range(60):
                if self._stop:
                    return
                time.sleep(0.5)
            try:
                self.last_watchdog_mono = time.monotonic()
                for row in self.positions():
                    if str(row.get("prod", "")).upper() in ("MIS", "BO", "CO") and self.on_position_update:
                        self.on_position_update(row)
                for row in self.order_report():
                    if str(row.get("prod", "")).upper() in ("MIS", "BO", "CO") and self.on_order_update:
                        self.on_order_update(row)
            except Exception as e:
                self.last_error = f"watchdog: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ read-only REST
    @staticmethod
    def _session_dead(r: Any) -> bool:
        """True only for an actual auth failure. Looks at status/error fields, never at the data payload (prices and
        quantities contain digits such as 401 that must not be mistaken for an HTTP code)."""
        keys = ("1037", "invalid session", "session expired", "session has expired", "unauthorized", "invalid token", "http 401", "status code: 401")
        if isinstance(r, dict):
            d = r.get("data")
            if d:                                                    # real payload present: the call worked
                return False
            meta = " ".join(str(r.get(k, "")) for k in ("stCode", "stat", "Error", "error", "Error Message", "errMsg", "message", "emsg", "code")).lower()
            return any(k in meta for k in keys)
        if isinstance(r, (list, tuple)):
            return False
        return any(k in str(r).lower() for k in keys)

    def _read(self, fn: Callable[[], Any], step: str, *, attempts: int = 3, sleep: Callable[[float], None] = time.sleep) -> Any:
        """Retry a READ-ONLY broker call with backoff on rate limits and transient errors. Never used for orders
        (a blind retry of an order could double-fill). If the session has expired the bridge is marked disconnected,
        so live orders are refused and the UI asks for a fresh login instead of silently showing stale data."""
        last: Any = None
        for i in range(attempts):
            try:
                r = fn()
            except Exception as e:
                r = e
            if not isinstance(r, Exception) and not self._rate_limited(r) and not self._session_dead(r):
                return r
            last = r
            if self._session_dead(r):
                self.connected = False
                self.live_orders_armed = False
                self.last_error = f"{step}: Kotak session expired — log in again"
                raise RuntimeError(self.last_error)
            sleep(0.8 * (2 ** i) + random.random() * 0.3)
        self.last_error = f"{step}: gave up after {attempts} tries ({last})"
        if isinstance(last, Exception):
            raise last
        raise RuntimeError(self.last_error)

    def positions(self) -> list[dict[str, Any]]:
        if not self.client or not self.connected:
            return []
        r = self._read(self.client.positions, "positions")
        return (r.get("data") if isinstance(r, dict) else r) or []

    def order_report(self) -> list[dict[str, Any]]:
        if not self.client or not self.connected:
            return []
        r = self._read(self.client.order_report, "order_report")
        return (r.get("data") if isinstance(r, dict) else r) or []

    def funds(self) -> dict[str, Any]:
        if not self.client or not self.connected:
            return {}
        try:
            return self.client.limits() or {}
        except Exception as e:
            return {"error": str(e)}

    def diag(self) -> dict[str, Any]:
        stale_s = round(time.monotonic() - self.last_tick_mono, 1) if self.last_tick_mono > 0 else None
        return {
            "connected": self.connected,
            "live_orders_armed": self.live_orders_armed,
            "tokens_mapped": len(self.sym2tok),
            "ws_state": self.ws_state,
            "order_ws_state": self.order_ws_state,
            "ws_msgs": self.ws_msgs,
            "last_tick_age_s": stale_s,
            "last_error": self.last_error,
        }
