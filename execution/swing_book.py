"""Swing position book. PAPER replays daily bars with the SAME fill rules as the backtester (next-open limit entry with
max-chase cancel, gap-aware stop, stop-first, target, time stop). LIVE routes CNC orders through an injected broker.

Live lifecycle: AMO limit entry -> (filled) place CNC SL -> OPEN -> SL fills => CLOSED | target/time due => EXIT_DUE (alert,
manual exit or AUTO) -> EXITING -> CLOSED. DAY stop orders expire nightly, so `ensure_protection` must run every sync;
an unprotected live position is reported loudly.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Protocol

import pandas as pd

from ops import alerts
from . import portfolio_risk
from ops.store import Store
from research.costs import CostModel

MAX_OPEN_DEFAULT = 5
Gate = Callable[[str], tuple[bool, str]]


class Broker(Protocol):
    def place_cnc_limit(self, symbol: str, side: str, qty: int, price: float, *, amo: bool, tag: str) -> dict: ...
    def place_cnc_sl(self, symbol: str, side: str, qty: int, trigger: float, price: float, *, tag: str) -> dict: ...
    def order_status(self, oid: str) -> dict: ...
    def cancel_order(self, oid: str) -> bool: ...


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def evaluate_open(df: pd.DataFrame, sig_idx: int, entry_limit: float, stop: float, target: float, maxhold: int,
                  cost: CostModel) -> dict[str, Any]:
    """Pure replay used by PAPER. Returns {state: NOT_YET|CANCELLED|OPEN|CLOSED, ...}. Mirrors research.backtest."""
    n = len(df)
    if sig_idx + 1 >= n:
        return {"state": "NOT_YET"}
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    e_raw = o[sig_idx + 1]
    if e_raw > entry_limit:
        return {"state": "CANCELLED", "reason": f"opened {e_raw:.2f} above max-chase limit {entry_limit:.2f}", "date": df.index[sig_idx + 1]}
    if e_raw <= stop:
        return {"state": "CANCELLED", "reason": "opened at/below stop", "date": df.index[sig_idx + 1]}
    entry = e_raw * (1 + cost.slip())
    last = min(sig_idx + maxhold, n - 1)
    out = {"state": "OPEN", "entry_px": entry, "entry_date": df.index[sig_idx + 1], "mark": float(c[-1]), "days": n - 1 - sig_idx}
    for j in range(sig_idx + 1, last + 1):
        px, why = None, None
        if j > sig_idx + 1 and o[j] <= stop:
            px, why = o[j], "GAP_STOP"
        elif l[j] <= stop:
            px, why = stop, "STOP"
        elif h[j] >= target:
            px, why = target, "TARGET"
        elif j == sig_idx + maxhold:
            px, why = c[j], "TIME"
        if px is not None:
            out.update(state="CLOSED", exit_px=px * (1 - cost.slip()), exit_date=df.index[j], reason=why, days=j - sig_idx)
            return out
    return out


class SwingBook:
    def __init__(self, store: Store, cost: CostModel | None = None, max_open: int = MAX_OPEN_DEFAULT):
        self.s = store
        self.cost = cost or CostModel.cnc()
        self.max_open = max_open

    # ------------------------------------------------------------------ queries
    def positions(self, statuses: tuple[str, ...] | None = None) -> list[dict]:
        if statuses:
            q = ",".join("?" * len(statuses))
            return self.s.query(f"SELECT * FROM swing_positions WHERE status IN ({q}) ORDER BY id DESC", list(statuses))
        return self.s.query("SELECT * FROM swing_positions ORDER BY id DESC LIMIT 200")

    def active(self) -> list[dict]:
        return self.positions(("PENDING", "OPEN", "EXIT_DUE", "EXITING"))

    # ------------------------------------------------------------------ entry
    def enter(self, card: dict, signal_date: str, mode: str, gate: Gate, broker: Broker | None = None) -> tuple[bool, str, int | None]:
        mode = mode.upper()
        if mode not in ("PAPER", "LIVE"):
            return False, "mode must be PAPER or LIVE", None
        if card.get("decision") != "TAKE_AT_OPEN":
            return False, f"card decision is {card.get('decision')}; only TAKE_AT_OPEN cards can be entered", None
        ok, why = gate(mode)
        if not ok:
            return False, why, None
        today_s = datetime.now().date().isoformat()
        n_live = self.s.query("SELECT COUNT(*) n FROM swing_positions WHERE mode='LIVE' AND created LIKE ?", [today_s + "%"])[0]["n"]
        bad = portfolio_risk.order_guard(card, signal_date, mode, n_live, today_s) if mode == "LIVE" else []
        if bad:
            return False, "order guard: " + "; ".join(bad), None
        p = card["plan"]
        if int(p["qty"]) < 1:
            return False, "quantity is 0 at current capital/risk budget", None
        sym = card["symbol"]
        if any(a["symbol"] == sym for a in self.active()):
            return False, f"{sym} already has an active position/order", None
        if len(self.active()) >= self.max_open:
            return False, f"max open swing positions ({self.max_open}) reached", None
        if mode == "LIVE":
            if broker is None:
                return False, "no broker connection", None
            try:
                r = broker.place_cnc_limit(sym, "BUY", int(p["qty"]), float(p["entry_limit"]), amo=True, tag="SWING-IN")
            except Exception as e:
                alerts.send("swing_live_entry_failed", f"{sym}: {e}", severity="ERROR")
                return False, f"broker rejected entry: {e}", None
            oid = str(r["order_id"])
        else:
            oid = None
        cur = self.s.execute(
            "INSERT INTO swing_positions(symbol,mode,status,qty,entry_limit,stop,target,max_hold,signal_date,created,broker_entry_id)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [sym, mode, "PENDING", int(p["qty"]), float(p["entry_limit"]), float(p["stop_loss"]), float(p["target"]),
             int(p.get("time_stop_sessions", 10)), signal_date, _now(), oid])
        return True, f"{mode} entry queued for next open ({sym} x{p['qty']} limit {p['entry_limit']})", cur.lastrowid

    # ------------------------------------------------------------------ PAPER processing from daily bars
    def process_paper(self, data: dict[str, pd.DataFrame]) -> list[str]:
        events = []
        for pos in self.positions(("PENDING", "OPEN")):
            if pos["mode"] != "PAPER":
                continue
            df = data.get(pos["symbol"])
            if df is None or pd.Timestamp(pos["signal_date"]) not in df.index:
                continue
            i = int(df.index.get_loc(pd.Timestamp(pos["signal_date"])))
            r = evaluate_open(df, i, pos["entry_limit"], pos["stop"], pos["target"], pos["max_hold"], self.cost)
            if r["state"] == "NOT_YET":
                continue
            if r["state"] == "CANCELLED":
                self.s.execute("UPDATE swing_positions SET status='CANCELLED', exit_date=?, exit_reason=?, note=? WHERE id=?",
                               [str(r["date"].date()), "NO_FILL", r["reason"], pos["id"]])
                events.append(f"{pos['symbol']}: entry cancelled ({r['reason']})")
            elif r["state"] == "OPEN":
                self.s.execute("UPDATE swing_positions SET status='OPEN', entry_date=?, entry_px=? WHERE id=?",
                               [str(r["entry_date"].date()), r["entry_px"], pos["id"]])
            else:
                notional = r["entry_px"] * pos["qty"]
                charges = self.cost.fee_fraction() * notional
                pnl = (r["exit_px"] - r["entry_px"]) * pos["qty"] - charges
                self.s.execute(
                    "UPDATE swing_positions SET status='CLOSED', entry_date=?, entry_px=?, exit_date=?, exit_px=?, exit_reason=?,"
                    " net_pnl=?, charges=? WHERE id=?",
                    [str(r["entry_date"].date()), r["entry_px"], str(r["exit_date"].date()), r["exit_px"], r["reason"],
                     round(pnl, 2), round(charges, 2), pos["id"]])
                events.append(f"{pos['symbol']}: closed {r['reason']} net {pnl:+.0f}")
        return events

    def mark_to_market(self, data: dict[str, pd.DataFrame]) -> list[dict]:
        out = []
        for p in self.positions(("OPEN", "EXIT_DUE", "EXITING")):
            df = data.get(p["symbol"])
            if df is not None and p["entry_px"]:
                mark = float(df["close"].iloc[-1])
                out.append({**p, "mark": mark, "unrealized": round((mark - p["entry_px"]) * p["qty"], 2)})
        return out

    # ------------------------------------------------------------------ LIVE state machine
    def sync_live(self, broker: Broker, data: dict[str, pd.DataFrame], today: str) -> list[str]:
        ev: list[str] = []
        for pos in self.positions(("PENDING", "OPEN", "EXIT_DUE", "EXITING")):
            if pos["mode"] != "LIVE":
                continue
            sym, pid = pos["symbol"], pos["id"]
            try:
                if pos["status"] == "PENDING":
                    st = broker.order_status(pos["broker_entry_id"])
                    if st["status"] == "complete":
                        px = float(st.get("price") or pos["entry_limit"])
                        self.s.execute("UPDATE swing_positions SET status='OPEN', entry_date=?, entry_px=? WHERE id=?", [today, px, pid])
                        ev.append(f"{sym}: LIVE entry filled @ {px}")
                        pos.update(status="OPEN", entry_px=px)
                    elif st["status"] in ("rejected", "cancelled"):
                        self.s.execute("UPDATE swing_positions SET status='CANCELLED', exit_date=?, exit_reason='NO_FILL', note=? WHERE id=?",
                                       [today, f"broker {st['status']}", pid])
                        ev.append(f"{sym}: LIVE entry {st['status']}")
                        continue
                    else:
                        df = data.get(sym)
                        if df is not None and pd.Timestamp(pos["signal_date"]) in df.index and \
                                len(df) - 1 - int(df.index.get_loc(pd.Timestamp(pos["signal_date"]))) >= 1:
                            broker.cancel_order(pos["broker_entry_id"])   # next session passed without a fill: max-chase expired
                            self.s.execute("UPDATE swing_positions SET status='CANCELLED', exit_date=?, exit_reason='NO_FILL', note='unfilled after open' WHERE id=?", [today, pid])
                            ev.append(f"{sym}: unfilled entry cancelled")
                        continue
                if pos["status"] in ("OPEN", "EXIT_DUE"):
                    ev += self._live_protect_and_due(broker, pos, data, today)
                elif pos["status"] == "EXITING":
                    st = broker.order_status(pos["broker_exit_id"])
                    if st["status"] == "complete":
                        self._close_live(pos, float(st.get("price") or pos["entry_px"]), today, pos.get("exit_due") or "MANUAL")
                        ev.append(f"{sym}: LIVE exit filled")
            except Exception as e:
                alerts.send(f"swing_sync_{sym}", f"live sync error for {sym}: {e}", severity="ERROR")
                ev.append(f"{sym}: SYNC ERROR {e}")
        return ev

    def _live_protect_and_due(self, broker: Broker, pos: dict, data: dict, today: str) -> list[str]:
        ev, sym, pid = [], pos["symbol"], pos["id"]
        sl = pos.get("broker_sl_id")
        sl_state = broker.order_status(sl)["status"] if sl else "none"
        if sl_state == "complete":
            st = broker.order_status(sl)
            self._close_live(pos, float(st.get("price") or pos["stop"]), today, "STOP")
            return [f"{sym}: LIVE stop filled"]
        if sl_state != "open":                       # none / expired DAY order / cancelled -> re-place
            try:
                r = broker.place_cnc_sl(sym, "SELL", pos["qty"], pos["stop"], round(pos["stop"] * 0.995, 2), tag="SWING-SL")
                self.s.execute("UPDATE swing_positions SET broker_sl_id=? WHERE id=?", [str(r["order_id"]), pid])
                ev.append(f"{sym}: protective stop (re)placed")
            except Exception as e:
                alerts.send(f"swing_unprotected_{sym}", f"UNPROTECTED live swing position {sym}: stop placement failed: {e}")
                ev.append(f"{sym}: UNPROTECTED, stop placement failed: {e}")
        df = data.get(sym)
        if df is not None and pos["status"] == "OPEN" and pd.Timestamp(pos["signal_date"]) in df.index:
            i = int(df.index.get_loc(pd.Timestamp(pos["signal_date"])))
            since_entry_high = float(df["high"].iloc[i + 1:].max()) if len(df) > i + 1 else float("-inf")   # scan ALL bars, not just the latest
            held = len(df) - 1 - i
            why = "TARGET" if since_entry_high >= pos["target"] else ("TIME" if held >= pos["max_hold"] else None)
            if why:
                self.s.execute("UPDATE swing_positions SET status='EXIT_DUE', exit_due=? WHERE id=?", [why, pid])
                alerts.send(f"swing_exit_due_{sym}", f"{sym} exit due ({why}); exit from the Swing tab", severity="INFO", min_interval=3600)
                ev.append(f"{sym}: EXIT DUE ({why})")
        return ev

    def live_exit(self, pid: int, broker: Broker, last_close: float) -> tuple[bool, str]:
        rows = self.s.query("SELECT * FROM swing_positions WHERE id=?", [pid])
        if not rows or rows[0]["mode"] != "LIVE" or rows[0]["status"] not in ("OPEN", "EXIT_DUE"):
            return False, "no open LIVE position with that id"
        pos = rows[0]
        if pos.get("broker_sl_id"):
            try:
                broker.cancel_order(pos["broker_sl_id"])
                if broker.order_status(pos["broker_sl_id"])["status"] not in ("cancelled", "unknown"):
                    return False, "stop cancellation not confirmed; refusing to place exit (would double-sell)"
            except Exception as e:
                return False, f"could not cancel stop: {e}"
        r = broker.place_cnc_limit(pos["symbol"], "SELL", pos["qty"], round(last_close * 0.998, 2), amo=False, tag="SWING-OUT")
        self.s.execute("UPDATE swing_positions SET status='EXITING', broker_exit_id=?, exit_due=COALESCE(exit_due,'MANUAL') WHERE id=?",
                       [str(r["order_id"]), pid])
        return True, "exit order placed"

    def _close_live(self, pos: dict, exit_px: float, today: str, reason: str) -> None:
        notional = (pos["entry_px"] or exit_px) * pos["qty"]
        charges = self.cost.fee_fraction() * notional
        pnl = (exit_px - (pos["entry_px"] or exit_px)) * pos["qty"] - charges
        self.s.execute("UPDATE swing_positions SET status='CLOSED', exit_date=?, exit_px=?, exit_reason=?, net_pnl=?, charges=? WHERE id=?",
                       [today, exit_px, reason, round(pnl, 2), round(charges, 2), pos["id"]])

    # ------------------------------------------------------------------ paper manual exit
    def paper_exit(self, pid: int, price: float, today: str) -> tuple[bool, str]:
        rows = self.s.query("SELECT * FROM swing_positions WHERE id=? AND mode='PAPER' AND status IN ('OPEN','PENDING')", [pid])
        if not rows:
            return False, "no open PAPER position with that id"
        pos = rows[0]
        if pos["status"] == "PENDING":
            self.s.execute("UPDATE swing_positions SET status='CANCELLED', exit_date=?, exit_reason='MANUAL', note='cancelled by user' WHERE id=?", [today, pid])
            return True, "pending entry cancelled"
        self._close_live(pos, price * (1 - self.cost.slip()), today, "MANUAL")
        return True, "position closed at last close"

    def summary(self) -> dict:
        closed = self.s.query("SELECT net_pnl FROM swing_positions WHERE status='CLOSED' AND net_pnl IS NOT NULL")
        pnl = [r["net_pnl"] for r in closed]
        return {"closed": len(pnl), "net_pnl": round(sum(pnl), 2), "win_rate_pct": round(100 * sum(x > 0 for x in pnl) / len(pnl), 1) if pnl else None,
                "active": len(self.active())}
