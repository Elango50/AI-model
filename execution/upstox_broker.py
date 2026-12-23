"""Upstox official API adapter for the swing (CNC / delivery) path. Same interface as KotakNeoV3Bridge's swing methods.

Contract verified against Upstox developer docs (2026-12-23): v3 place order (data.order_ids[]), v2 cancel/details/holdings/
positions/funds, OAuth code flow, access token expires 03:30 IST next day, order APIs need a registered static IP
(UDAPI1154 otherwise), orders share 10/sec - 500/min - 2000/30min.
Safety is identical to the Kotak bridge: starts DISARMED; arming needs the exact phrase; orders are NEVER auto-retried
(a retry could double-place); read calls retry on 429. Credentials come from process env (UPSTOX_API_KEY, UPSTOX_API_SECRET,
UPSTOX_REDIRECT_URI) - this module never logs them or the token."""
from __future__ import annotations

import gzip
import json
import os
import secrets
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

import requests

from core import clock
from core.cost_tax_gate import round_tick

ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / "data" / "upstox_token.json"
INSTR_FILE = ROOT / "data" / "upstox_instruments.json"
API = "https://api.upstox.com"
HFT = "https://api-hft.upstox.com"
INSTR_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
LIVE_ARM_PHRASE = "ENABLE_LIVE_ORDERS"
DEFAULT_REDIRECT = "http://127.0.0.1:8000/api/upstox/callback"


class UpstoxError(RuntimeError):
    def __init__(self, msg: str, code: str = "", http: int = 0):
        super().__init__(msg)
        self.code, self.http = code, http


def _expiry_after(issued: datetime) -> datetime:
    """Upstox access tokens expire at 03:30 the following day (docs do not state tz; IST assumed - conservative: also
    treat any 401/UDAPI100050 as expired)."""
    nxt = (issued + timedelta(days=1)).replace(hour=3, minute=30, second=0, microsecond=0)
    if issued.hour < 3 or (issued.hour == 3 and issued.minute < 30):
        nxt = issued.replace(hour=3, minute=30, second=0, microsecond=0)
    return nxt


class UpstoxBroker:
    name = "upstox"

    def __init__(self, *, session: requests.Session | None = None, token_file: Path = TOKEN_FILE, instr_file: Path = INSTR_FILE,
                 now: Callable[[], datetime] | None = None):
        self.http = session or requests.Session()
        self.token_file, self.instr_file = token_file, instr_file
        self._now = now or clock.now_ist_naive
        self.live_orders_armed = False          # HARD SAFETY DEFAULT
        self._token: str | None = None
        self._expires: datetime | None = None
        self._instr: dict[str, dict] = {}
        self._state: str | None = None
        self.last_error = ""
        self._load_token()

    # ------------------------------------------------------------------ auth (OAuth code flow; user logs in at Upstox)
    @staticmethod
    def creds() -> dict[str, str]:
        g = os.environ.get
        return {"key": g("UPSTOX_API_KEY", "").strip(), "secret": g("UPSTOX_API_SECRET", "").strip(),
                "redirect": g("UPSTOX_REDIRECT_URI", DEFAULT_REDIRECT).strip() or DEFAULT_REDIRECT}

    def creds_status(self) -> dict[str, bool]:
        c = self.creds()
        return {"api_key": bool(c["key"]), "api_secret": bool(c["secret"])}

    def login_url(self) -> str:
        c = self.creds()
        if not c["key"]:
            raise UpstoxError("UPSTOX_API_KEY is not set")
        self._state = secrets.token_urlsafe(16)
        return f"{API}/v2/login/authorization/dialog?" + urlencode(
            {"response_type": "code", "client_id": c["key"], "redirect_uri": c["redirect"], "state": self._state})

    def complete_login(self, code: str, state: str) -> None:
        if not self._state or not secrets.compare_digest(state or "", self._state):
            raise UpstoxError("login state mismatch (possible forged callback)")
        self._state = None
        c = self.creds()
        if not (c["key"] and c["secret"]):
            raise UpstoxError("UPSTOX_API_KEY / UPSTOX_API_SECRET not set")
        r = self.http.post(f"{API}/v2/login/authorization/token", data={
            "code": code, "client_id": c["key"], "client_secret": c["secret"], "redirect_uri": c["redirect"],
            "grant_type": "authorization_code"}, headers={"accept": "application/json"}, timeout=30)
        body = self._json(r)
        tok = body.get("access_token")
        if not tok:
            raise UpstoxError(f"token exchange failed: {self._err(body)}", http=r.status_code)
        now = self._now()
        self._token, self._expires = tok, _expiry_after(now)
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        self.token_file.write_text(json.dumps({"access_token": tok, "expires": self._expires.isoformat()}), encoding="utf-8")

    def _load_token(self) -> None:
        try:
            d = json.loads(self.token_file.read_text(encoding="utf-8"))
            self._token, self._expires = d["access_token"], datetime.fromisoformat(d["expires"])
        except Exception:
            self._token = self._expires = None

    @property
    def connected(self) -> bool:
        return bool(self._token and self._expires and self._now() < self._expires)

    def logout(self) -> None:
        self._token = self._expires = None
        self.live_orders_armed = False
        self.token_file.unlink(missing_ok=True)

    # ------------------------------------------------------------------ arming
    def arm_live_orders(self, confirm_phrase: str) -> tuple[bool, str]:
        if not self.connected:
            return False, "Connect Upstox first"
        if confirm_phrase.strip() != LIVE_ARM_PHRASE:
            return False, f"Exact confirmation phrase required: {LIVE_ARM_PHRASE}"
        self.live_orders_armed = True
        return True, "LIVE orders ARMED for this session (Upstox)"

    def disarm_live_orders(self) -> None:
        self.live_orders_armed = False

    def _require_armed(self) -> None:
        if not self.connected:
            raise RuntimeError("Upstox is not connected (token missing or expired)")
        if not self.live_orders_armed:
            raise RuntimeError("LIVE ordering is DISARMED - confirm ENABLE_LIVE_ORDERS first")

    # ------------------------------------------------------------------ http helpers
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Accept": "application/json", "Content-Type": "application/json"}

    @staticmethod
    def _json(r: requests.Response) -> Any:
        try:
            return r.json()
        except ValueError:
            return {"status": "error", "errors": [{"error_code": f"HTTP{r.status_code}", "message": (r.text or "")[:200]}]}

    @staticmethod
    def _err(body: Any) -> str:
        if isinstance(body, dict):
            es = body.get("errors") or []
            if es and isinstance(es[0], dict):
                return f"{es[0].get('error_code') or es[0].get('errorCode', '')}: {es[0].get('message', '')}"
        return str(body)[:200]

    def _check(self, r: requests.Response, step: str) -> Any:
        body = self._json(r)
        if r.status_code == 429:
            raise UpstoxError(f"{step}: rate limited (UDAPI10005)", "UDAPI10005", 429)
        if isinstance(body, dict) and body.get("status") == "error" or r.status_code >= 400:
            msg = self._err(body)
            code = msg.split(":")[0]
            if code == "UDAPI100050" or r.status_code == 401:
                self._token = None
                self.last_error = "session expired"
                raise UpstoxError(f"{step}: Upstox session expired - log in again", "UDAPI100050", r.status_code)
            if code == "UDAPI1154":
                raise UpstoxError(f"{step}: this machine's IP is not registered as your Upstox static IP", code, r.status_code)
            if code == "UDAPI100049":
                raise UpstoxError(f"{step}: Upstox restricted API access for this account ({msg})", code, r.status_code)
            raise UpstoxError(f"{step}: {msg}", code, r.status_code)
        return body

    def _read(self, path: str, step: str, params: dict | None = None, attempts: int = 3) -> Any:
        if not self.connected:
            raise UpstoxError(f"{step}: not connected")
        for i in range(attempts):
            try:
                return self._check(self.http.get(API + path, headers=self._headers(), params=params, timeout=30), step)
            except UpstoxError as e:
                if e.http == 429 and i < attempts - 1:
                    time.sleep(1.5 * (i + 1))
                    continue
                self.last_error = str(e)
                raise
            except requests.RequestException as e:
                if i == attempts - 1:
                    self.last_error = str(e)
                    raise UpstoxError(f"{step}: network error {e}") from e
                time.sleep(1.0 * (i + 1))
        raise UpstoxError(f"{step}: failed")

    # ------------------------------------------------------------------ instruments
    def load_instruments(self, refresh: bool = False) -> int:
        """symbol -> {key, tick}. Public file, refreshed by Upstox ~6 AM; cached on disk."""
        if not refresh and self.instr_file.exists():
            self._instr = json.loads(self.instr_file.read_text(encoding="utf-8"))
        if not self._instr:
            r = self.http.get(INSTR_URL, timeout=120)
            r.raise_for_status()
            rows = json.loads(gzip.decompress(r.content))
            self._instr = {x["trading_symbol"].upper(): {"key": x["instrument_key"], "tick": float(x.get("tick_size") or 5) / 100 if float(x.get("tick_size") or 5) >= 1 else float(x.get("tick_size"))}
                           for x in rows if x.get("segment") == "NSE_EQ" and x.get("instrument_type") == "EQ"}
            self.instr_file.parent.mkdir(parents=True, exist_ok=True)
            self.instr_file.write_text(json.dumps(self._instr), encoding="utf-8")
        return len(self._instr)

    def _instrument(self, symbol: str) -> dict:
        if not self._instr:
            self.load_instruments()
        i = self._instr.get(symbol.strip().upper())
        if not i:
            raise UpstoxError(f"{symbol}: not found in Upstox NSE equity instruments")
        return i

    # ------------------------------------------------------------------ orders (swing / CNC = product D)
    def _place(self, symbol: str, side: str, qty: int, price: float, trigger: float, order_type: str, amo: bool, tag: str) -> str:
        self._require_armed()
        ins = self._instrument(symbol)
        tick = ins.get("tick") or 0.05
        body = {"quantity": int(qty), "product": "D", "validity": "DAY", "price": round_tick(price, tick),
                "tag": tag[:40], "instrument_token": ins["key"], "order_type": order_type,
                "transaction_type": "BUY" if side.upper() == "BUY" else "SELL", "disclosed_quantity": 0,
                "trigger_price": round_tick(trigger, tick) if trigger else 0, "is_amo": bool(amo)}
        try:
            r = self.http.post(f"{HFT}/v3/order/place", headers=self._headers(), json=body, timeout=30)   # never retried
        except requests.RequestException as e:
            raise UpstoxError(f"place {side} {symbol}: network error - order state UNKNOWN, check the order book ({e})") from e
        data = self._check(r, f"place {side} {symbol}")
        ids = (data.get("data") or {}).get("order_ids") or ([(data.get("data") or {}).get("order_id")] if (data.get("data") or {}).get("order_id") else [])
        if not ids:
            raise UpstoxError(f"place {side} {symbol}: no order id in response {str(data)[:150]}")
        return str(ids[0])

    def place_cnc_limit(self, symbol: str, side: str, qty: int, price: float, *, amo: bool = True, tag: str = "SWING") -> dict[str, Any]:
        oid = self._place(symbol, side, qty, price, 0, "LIMIT", amo, tag)
        return {"order_id": oid, "price": price, "status": "open"}

    def place_cnc_sl(self, symbol: str, side: str, qty: int, trigger: float, price: float, *, tag: str = "SWING-SL") -> dict[str, Any]:
        oid = self._place(symbol, side, qty, price, trigger, "SL", False, tag)
        return {"order_id": oid, "trigger": trigger, "status": "open"}

    def cancel_order(self, order_id: str) -> bool:
        self._require_armed()
        try:
            r = self.http.delete(f"{HFT}/v2/order/cancel", headers=self._headers(), params={"order_id": str(order_id)}, timeout=30)
            self._check(r, f"cancel {order_id}")
            return True
        except UpstoxError as e:
            if e.code in ("UDAPI100040", "UDAPI100010"):     # already final / not found: not an open order any more
                return False
            raise

    @staticmethod
    def map_status(raw: str) -> str:
        s = (raw or "").lower()
        if s == "complete":
            return "complete"
        if s == "rejected":
            return "rejected"
        if s in ("cancelled", "cancelled after market order"):
            return "cancelled"
        return "open"

    def order_status(self, oid: str) -> dict[str, Any]:
        try:
            d = (self._read("/v2/order/details", "order details", {"order_id": str(oid)}) or {}).get("data") or {}
        except UpstoxError as e:
            if e.code == "UDAPI100010":
                return {"status": "unknown", "price": None, "filled_quantity": 0, "unfilled_quantity": 0, "raw": "unknown"}
            raise
        px = d.get("average_price")
        return {"status": self.map_status(d.get("status", "")), "price": float(px) if px else None,
                "filled_quantity": int(d.get("filled_quantity") or 0), "unfilled_quantity": int(d.get("pending_quantity") or 0),
                "raw": str(d.get("status", "")), "message": d.get("status_message")}

    # ------------------------------------------------------------------ portfolio
    def holdings(self) -> list[dict[str, Any]]:
        if not self.connected:
            return []
        return (self._read("/v2/portfolio/long-term-holdings", "holdings") or {}).get("data") or []

    def positions(self) -> list[dict[str, Any]]:
        if not self.connected:
            return []
        return (self._read("/v2/portfolio/short-term-positions", "positions") or {}).get("data") or []

    def funds(self) -> dict[str, Any]:
        if not self.connected:
            return {}
        try:
            return (self._read("/v2/user/get-funds-and-margin", "funds", {"segment": "SEC"}) or {}).get("data") or {}
        except UpstoxError as e:
            return {"error": str(e)}

    def diag(self) -> dict[str, Any]:
        return {"broker": "upstox", "connected": self.connected, "live_orders_armed": self.live_orders_armed,
                "token_expires": self._expires.isoformat() if self._expires else None, "instruments": len(self._instr),
                "last_error": self.last_error, **self.creds_status()}
