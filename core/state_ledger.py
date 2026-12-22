"""Crash-resilient SQLite 2-Phase State Machine & ITR-3 Speculative Income Ledger.

States:
    SCREENER -> IN_TRADE -> COOLDOWN (12m) | LOCKED_FOR_DAY (-₹1,500 net OR 2 trades/day)

Persists across process restarts in `data/cockpit_state.sqlite`.
Indian Financial Year (Apr 1 -> Mar 31) ITR-3 Speculative Business Income ledger tracks:
    - Gross PnL
    - Deductible Charges (brokerage + STT + NSE+IPFT + SEBI + Stamp + GST)
    - Net Pre-Tax PnL
    - Estimated 31.2% Tax Payable
    - Net Post-Tax In-Hand PnL
    - Absolute Intraday Turnover (sum of |gross_pnl| for ITR-3)
    - Predicted vs Actual Fill Slippage
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .cost_tax_gate import CostTaxGate

VALID_STATES = ("SCREENER", "IN_TRADE", "COOLDOWN", "LOCKED_FOR_DAY")


def indian_fy_label(dt: datetime) -> str:
    """Return Indian FY label (Apr 1 -> Mar 31), e.g., FY2026-27."""
    yr = dt.year if dt.month >= 4 else dt.year - 1
    return f"FY{yr}-{str(yr + 1)[-2:]}"


class StateLedger:
    def __init__(self, db_path: Path, cfg: dict[str, Any], gate: CostTaxGate | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.gate = gate or CostTaxGate(cfg)
        disc = cfg.get("discipline", {})
        self.max_open = int(disc.get("max_open_positions", 1))
        self.max_trades_day = int(disc.get("max_trades_per_day", 2))
        self.daily_loss_lock = float(disc.get("daily_loss_lock_inr", -1500.0))
        self.cooldown_min = int(disc.get("cooldown_minutes", 12))

        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._con.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS cockpit_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    phase TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    trades_today INTEGER NOT NULL DEFAULT 0,
                    realized_net_pnl REAL NOT NULL DEFAULT 0.0,
                    cooldown_until TEXT,
                    locked_reason TEXT,
                    active_position_json TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS speculative_ledger (
                    trade_id TEXT PRIMARY KEY,
                    fy_label TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    product TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    planned_entry REAL NOT NULL,
                    actual_entry REAL NOT NULL,
                    actual_exit REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    target_price REAL NOT NULL,
                    entry_ts TEXT NOT NULL,
                    exit_ts TEXT NOT NULL,
                    held_minutes REAL NOT NULL,
                    gross_pnl REAL NOT NULL,
                    deductible_charges REAL NOT NULL,
                    net_pre_tax_pnl REAL NOT NULL,
                    est_tax_31_2 REAL NOT NULL,
                    net_post_tax_pnl REAL NOT NULL,
                    abs_turnover REAL NOT NULL,
                    pred_slippage REAL NOT NULL,
                    actual_slippage REAL NOT NULL,
                    exit_reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS state_transitions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    from_phase TEXT NOT NULL,
                    to_phase TEXT NOT NULL,
                    reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reflection_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    period_label TEXT NOT NULL,
                    trades_analyzed INTEGER NOT NULL,
                    avg_slippage_drift REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    summary TEXT NOT NULL
                );
                """
            )
            cur = self._con.execute("SELECT COUNT(*) FROM cockpit_state WHERE id = 1").fetchone()[0]
            if cur == 0:
                self._con.execute(
                    """
                    INSERT INTO cockpit_state (id, phase, trade_date, trades_today, realized_net_pnl, updated_at)
                    VALUES (1, 'SCREENER', '', 0, 0.0, '')
                    """
                )
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    # ------------------------------------------------------------------ state reading & rollover
    def get_state(self, now_dt: datetime | None = None) -> dict[str, Any]:
        with self._lock:
            row = dict(self._con.execute("SELECT * FROM cockpit_state WHERE id = 1").fetchone())
        pos = json.loads(row["active_position_json"]) if row.get("active_position_json") else None
        row["active_position"] = pos
        row.pop("active_position_json", None)

        if now_dt is not None:
            today = now_dt.strftime("%Y-%m-%d")
            if row["trade_date"] and row["trade_date"] != today:
                self._rollover_day(today, now_dt)
                return self.get_state(None)
            if row["phase"] == "COOLDOWN" and row.get("cooldown_until"):
                try:
                    cu = datetime.fromisoformat(row["cooldown_until"])
                    if now_dt >= cu:
                        self._set_phase("SCREENER", now_dt, "Cooldown elapsed", cooldown_until=None)
                        return self.get_state(None)
                except Exception:
                    pass
        return row

    def _rollover_day(self, today: str, now_dt: datetime) -> None:
        with self._lock:
            cur = dict(self._con.execute("SELECT * FROM cockpit_state WHERE id = 1").fetchone())
            old = cur["phase"]
            pos_json = cur["active_position_json"]
            self._con.execute(
                """
                UPDATE cockpit_state
                SET phase=?, trade_date=?, trades_today=0, realized_net_pnl=0.0,
                    cooldown_until=NULL, locked_reason=NULL, active_position_json=NULL, updated_at=?
                WHERE id = 1
                """,
                ["IN_TRADE" if pos_json else "SCREENER", today, now_dt.isoformat()],
            )
            if pos_json:
                self._con.execute(
                    "UPDATE cockpit_state SET active_position_json=? WHERE id = 1",
                    [pos_json],
                )
            self._con.execute(
                "INSERT INTO state_transitions (ts, from_phase, to_phase, reason) VALUES (?, ?, ?, ?)",
                [now_dt.isoformat(), old, "IN_TRADE" if pos_json else "SCREENER", f"New IST trading day {today}"],
            )
            self._con.commit()

    def _set_phase(
        self,
        to_phase: str,
        now_dt: datetime,
        reason: str,
        *,
        cooldown_until: str | None = None,
        locked_reason: str | None = None,
        active_pos: dict[str, Any] | None = None,
        keep_pos: bool = False,
        trades_today: int | None = None,
        realized_net_pnl: float | None = None,
        trade_date: str | None = None,
    ) -> None:
        if to_phase not in VALID_STATES:
            raise ValueError(f"Invalid phase: {to_phase}")
        with self._lock:
            cur = dict(self._con.execute("SELECT * FROM cockpit_state WHERE id = 1").fetchone())
            pos_json = cur["active_position_json"] if keep_pos else (json.dumps(active_pos) if active_pos else None)
            self._con.execute(
                """
                UPDATE cockpit_state
                SET phase=?, trade_date=?, trades_today=?, realized_net_pnl=?,
                    cooldown_until=?, locked_reason=?, active_position_json=?, updated_at=?
                WHERE id = 1
                """,
                [
                    to_phase,
                    trade_date if trade_date is not None else (cur["trade_date"] or now_dt.strftime("%Y-%m-%d")),
                    trades_today if trades_today is not None else cur["trades_today"],
                    realized_net_pnl if realized_net_pnl is not None else cur["realized_net_pnl"],
                    cooldown_until,
                    locked_reason,
                    pos_json,
                    now_dt.isoformat(),
                ],
            )
            if cur["phase"] != to_phase:
                self._con.execute(
                    "INSERT INTO state_transitions (ts, from_phase, to_phase, reason) VALUES (?, ?, ?, ?)",
                    [now_dt.isoformat(), cur["phase"], to_phase, reason],
                )
            self._con.commit()

    # ------------------------------------------------------------------ transitions
    def enter_trade(self, pos: dict[str, Any], now_dt: datetime, reason: str = "Position opened") -> tuple[bool, str]:
        st = self.get_state(now_dt)
        if st["phase"] == "LOCKED_FOR_DAY":
            return False, f"Blocked: LOCKED_FOR_DAY ({st.get('locked_reason')})"
        if st["phase"] == "COOLDOWN":
            return False, f"Blocked: COOLDOWN until {st.get('cooldown_until')}"
        if st["phase"] == "IN_TRADE" and st["active_position"] and st["active_position"]["symbol"] != pos["symbol"]:
            return False, f"Blocked: already IN_TRADE on {st['active_position']['symbol']} (max {self.max_open})"

        # Ensure defaults for Phase 2 warnings
        pos = dict(pos)
        pos.setdefault("entry_ts", now_dt.isoformat())
        pos.setdefault("hard_sl_open", False)
        pos.setdefault("unfld_sz", 0)
        pos.setdefault("partial_fill_since", now_dt.isoformat() if int(pos.get("unfld_sz", 0)) > 0 else None)
        pos.setdefault("max_r_seen", 0.0)
        pos.setdefault("planned_entry", pos["entry_price"])
        pos.setdefault("product", "MIS")

        self._set_phase(
            "IN_TRADE",
            now_dt,
            reason,
            active_pos=pos,
            trade_date=now_dt.strftime("%Y-%m-%d"),
        )
        return True, f"Locked into Phase 2 IN_TRADE: {pos['symbol']}"

    def update_active_position(self, updates: dict[str, Any], now_dt: datetime) -> dict[str, Any] | None:
        st = self.get_state(now_dt)
        pos = st.get("active_position")
        if not pos:
            return None
        pos.update(updates)
        # Track partial fill timer accurately
        if int(pos.get("unfld_sz", 0)) > 0:
            if not pos.get("partial_fill_since"):
                pos["partial_fill_since"] = now_dt.isoformat()
        else:
            pos["partial_fill_since"] = None
        self._set_phase("IN_TRADE", now_dt, "Position updated", active_pos=pos)
        return pos

    def clear_confirmed_unfilled_entry(self, order_id: str, now_dt: datetime) -> bool:
        st = self.get_state(now_dt)
        pos = st.get("active_position")
        if (
            st["phase"] != "IN_TRADE"
            or not pos
            or not pos.get("execution_uncertain")
            or str(pos.get("entry_order_id", "")) != str(order_id)
        ):
            return False
        self._set_phase(
            "SCREENER",
            now_dt,
            f"Broker confirmed entry order {order_id} cancelled with no fills",
            active_pos=None,
        )
        return True

    def close_active_trade(
        self,
        exit_price: float,
        now_dt: datetime,
        exit_reason: str = "MANUAL_EXIT",
        *,
        actual_charges_override: float | None = None,
    ) -> dict[str, Any]:
        st = self.get_state(now_dt)
        pos = st.get("active_position")
        if not pos:
            raise RuntimeError("No active position to close")

        side = pos["side"].upper()
        qty = int(pos["qty"])
        planned_entry = float(pos.get("planned_entry", pos["entry_price"]))
        actual_entry = float(pos["entry_price"])
        actual_exit = float(exit_price)

        rt = self.gate.compute_round_trip(side, actual_entry, actual_exit, qty, include_slippage=False)
        deductible = float(actual_charges_override) if actual_charges_override is not None else rt.deductible_charges
        net_pre_tax = round(rt.gross_pnl - deductible, 2)
        est_tax = round(max(0.0, net_pre_tax) * self.gate.tax_rate, 2)
        net_post_tax = round(net_pre_tax - est_tax, 2)
        abs_turnover = round(abs(actual_entry * qty) + abs(actual_exit * qty), 2)

        # Predicted vs actual slippage (entry click slip + modeled exit slip comparison)
        pred_slip = round((planned_entry + actual_exit) * qty * (self.gate.slippage_pct / 100.0), 2)
        entry_slip_dir = (actual_entry - planned_entry) if side == "BUY" else (planned_entry - actual_entry)
        actual_slip = round(max(0.0, entry_slip_dir * qty), 2)

        try:
            entry_dt = datetime.fromisoformat(pos["entry_ts"])
            if entry_dt.tzinfo is not None and now_dt.tzinfo is None:
                entry_dt = entry_dt.replace(tzinfo=None)
            elif entry_dt.tzinfo is None and now_dt.tzinfo is not None:
                now_cmp = now_dt.replace(tzinfo=None)
                held_min = round(max(0.0, (now_cmp - entry_dt).total_seconds() / 60.0), 2)
            else:
                held_min = round(max(0.0, (now_dt - entry_dt).total_seconds() / 60.0), 2)
        except Exception:
            held_min = 0.0

        trade_id = f"SL{uuid.uuid4().hex[:8].upper()}"
        fy = indian_fy_label(now_dt)
        td = now_dt.strftime("%Y-%m-%d")

        ledger_row = {
            "trade_id": trade_id,
            "fy_label": fy,
            "trade_date": td,
            "symbol": pos["symbol"],
            "side": side,
            "product": pos.get("product", "MIS"),
            "mode": pos.get("mode", "PAPER"),
            "qty": qty,
            "planned_entry": round(planned_entry, 2),
            "actual_entry": round(actual_entry, 2),
            "actual_exit": round(actual_exit, 2),
            "sl_price": round(float(pos.get("sl_price", 0.0)), 2),
            "target_price": round(float(pos.get("target_price", 0.0)), 2),
            "entry_ts": pos["entry_ts"],
            "exit_ts": now_dt.isoformat(),
            "held_minutes": held_min,
            "gross_pnl": rt.gross_pnl,
            "deductible_charges": round(deductible, 2),
            "net_pre_tax_pnl": net_pre_tax,
            "est_tax_31_2": est_tax,
            "net_post_tax_pnl": net_post_tax,
            "abs_turnover": abs_turnover,
            "pred_slippage": pred_slip,
            "actual_slippage": actual_slip,
            "exit_reason": exit_reason,
        }

        with self._lock:
            self._con.execute(
                """
                INSERT INTO speculative_ledger VALUES (
                    :trade_id, :fy_label, :trade_date, :symbol, :side, :product, :mode,
                    :qty, :planned_entry, :actual_entry, :actual_exit, :sl_price, :target_price,
                    :entry_ts, :exit_ts, :held_minutes, :gross_pnl, :deductible_charges,
                    :net_pre_tax_pnl, :est_tax_31_2, :net_post_tax_pnl, :abs_turnover,
                    :pred_slippage, :actual_slippage, :exit_reason
                )
                """,
                ledger_row,
            )
            self._con.commit()

        new_trades = int(st["trades_today"]) + 1
        new_realized = round(float(st["realized_net_pnl"]) + net_pre_tax, 2)

        if new_realized <= self.daily_loss_lock:
            reason = f"Daily net loss lock hit (₹{new_realized:.2f} <= ₹{self.daily_loss_lock:.2f})"
            self._set_phase(
                "LOCKED_FOR_DAY", now_dt, reason,
                locked_reason=reason, active_pos=None,
                trades_today=new_trades, realized_net_pnl=new_realized, trade_date=td,
            )
        elif new_trades >= self.max_trades_day:
            reason = f"Max trades/day reached ({new_trades}/{self.max_trades_day})"
            self._set_phase(
                "LOCKED_FOR_DAY", now_dt, reason,
                locked_reason=reason, active_pos=None,
                trades_today=new_trades, realized_net_pnl=new_realized, trade_date=td,
            )
        else:
            cu = (now_dt + timedelta(minutes=self.cooldown_min)).isoformat()
            self._set_phase(
                "COOLDOWN", now_dt, f"Post-trade {self.cooldown_min}m cooldown",
                cooldown_until=cu, active_pos=None,
                trades_today=new_trades, realized_net_pnl=new_realized, trade_date=td,
            )

        return {"trade": ledger_row, "state": self.get_state(now_dt)}

    def force_unlock_day(self, now_dt: datetime, reason: str = "Manual reset") -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                "SELECT active_position_json FROM cockpit_state WHERE id = 1"
            ).fetchone()
            if row and row[0]:
                raise ValueError("Cannot reset while a position is active; reconcile or close it first.")
            self._con.execute(
                """
                UPDATE cockpit_state
                SET phase='SCREENER', trade_date=?, trades_today=0, realized_net_pnl=0.0,
                    cooldown_until=NULL, locked_reason=NULL, active_position_json=NULL, updated_at=?
                WHERE id = 1
                """,
                [now_dt.strftime("%Y-%m-%d"), now_dt.isoformat()],
            )
            self._con.execute(
                "INSERT INTO state_transitions (ts, from_phase, to_phase, reason) VALUES (?, 'LOCKED_FOR_DAY', 'SCREENER', ?)",
                [now_dt.isoformat(), reason],
            )
            self._con.commit()
        return self.get_state(now_dt)

    # ------------------------------------------------------------------ ledger & FY ITR-3 summary
    def fy_summary(self, fy_label: str | None = None) -> dict[str, Any]:
        with self._lock:
            if fy_label:
                row = self._con.execute(
                    """
                    SELECT COUNT(*),
                           COALESCE(SUM(gross_pnl), 0),
                           COALESCE(SUM(deductible_charges), 0),
                           COALESCE(SUM(net_pre_tax_pnl), 0),
                           COALESCE(SUM(est_tax_31_2), 0),
                           COALESCE(SUM(net_post_tax_pnl), 0),
                           COALESCE(SUM(abs_turnover), 0),
                           COALESCE(SUM(pred_slippage), 0),
                           COALESCE(SUM(actual_slippage), 0),
                           COALESCE(SUM(CASE WHEN net_pre_tax_pnl > 0 THEN 1 ELSE 0 END), 0)
                    FROM speculative_ledger WHERE fy_label = ? AND mode != 'PAPER'
                    """,
                    [fy_label],
                ).fetchone()
            else:
                row = self._con.execute(
                    """
                    SELECT COUNT(*),
                           COALESCE(SUM(gross_pnl), 0),
                           COALESCE(SUM(deductible_charges), 0),
                           COALESCE(SUM(net_pre_tax_pnl), 0),
                           COALESCE(SUM(est_tax_31_2), 0),
                           COALESCE(SUM(net_post_tax_pnl), 0),
                           COALESCE(SUM(abs_turnover), 0),
                           COALESCE(SUM(pred_slippage), 0),
                           COALESCE(SUM(actual_slippage), 0),
                           COALESCE(SUM(CASE WHEN net_pre_tax_pnl > 0 THEN 1 ELSE 0 END), 0)
                    FROM speculative_ledger WHERE mode != 'PAPER'
                    """
                ).fetchone()
            paper = self._con.execute(
                "SELECT COUNT(*), COALESCE(SUM(net_pre_tax_pnl), 0), COALESCE(SUM(CASE WHEN net_pre_tax_pnl > 0 THEN 1 ELSE 0 END), 0) "
                "FROM speculative_ledger WHERE mode = 'PAPER'" + (" AND fy_label = ?" if fy_label else ""),
                [fy_label] if fy_label else [],
            ).fetchone()

        n = int(row[0] or 0)
        wins = int(row[9] or 0)
        return {
            "fy_label": fy_label or "ALL",
            "trades": n,
            "win_rate": round((wins / n) * 100.0, 1) if n else 0.0,
            "gross_pnl": round(float(row[1]), 2),
            "deductible_charges": round(float(row[2]), 2),
            "net_pre_tax_pnl": round(float(row[3]), 2),
            "est_tax_31_2": round(float(row[4]), 2),
            "net_post_tax_pnl": round(float(row[5]), 2),
            "abs_turnover": round(float(row[6]), 2),
            "pred_slippage": round(float(row[7]), 2),
            "actual_slippage": round(float(row[8]), 2),
            "slippage_drift": round(float(row[8]) - float(row[7]), 2),
            "paper_trades": int(paper[0] or 0),
            "paper_net_pre_tax": round(float(paper[1] or 0), 2),
            "paper_win_rate": round(100.0 * int(paper[2] or 0) / int(paper[0]), 1) if paper[0] else 0.0,
        }

    def recent_ledger(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM speculative_ledger ORDER BY exit_ts DESC LIMIT ?", [limit]
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_transitions(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM state_transitions ORDER BY seq DESC LIMIT ?", [limit]
            ).fetchall()
        return [dict(r) for r in rows]

    def save_lesson(self, period_label: str, trades_analyzed: int, avg_drift: float, net_pnl: float, summary: str, now_dt: datetime) -> str:
        lid = f"LS{uuid.uuid4().hex[:8].upper()}"
        with self._lock:
            self._con.execute(
                "INSERT INTO reflection_lessons VALUES (?, ?, ?, ?, ?, ?, ?)",
                [lid, now_dt.isoformat(), period_label, int(trades_analyzed), round(avg_drift, 2), round(net_pnl, 2), summary],
            )
            self._con.commit()
        return lid

    def recent_lessons(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM reflection_lessons ORDER BY created_at DESC LIMIT ?", [limit]
            ).fetchall()
        return [dict(r) for r in rows]
