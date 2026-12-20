"""Indian equity MIS cost model, sizing, and pre-trade risk gate."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import CapitalConfig, CostsConfig


@dataclass
class RiskDecision:
    allowed: bool
    qty: int
    risk_amount: float
    est_charges: float
    reason: str


def estimate_charges(entry_px: float, exit_px: float, qty: int, costs: CostsConfig, side: str = "BUY") -> float:
    """Compute realistic NSE intraday equity statutory + brokerage charges for a round trip."""
    if qty <= 0 or entry_px <= 0 or exit_px <= 0:
        return 0.0
    buy_val = entry_px * qty if side == "BUY" else exit_px * qty
    sell_val = exit_px * qty if side == "BUY" else entry_px * qty
    turnover = buy_val + sell_val

    brokerage = costs.brokerage_per_order * 2.0
    stt = sell_val * (costs.stt_sell_pct / 100.0)
    txn = turnover * (costs.exchange_txn_pct / 100.0)
    sebi = turnover * (costs.sebi_pct / 100.0)
    stamp = buy_val * (costs.stamp_buy_pct / 100.0)
    gst = (brokerage + txn + sebi) * (costs.gst_pct / 100.0)
    return round(brokerage + stt + txn + sebi + stamp + gst, 2)


def compute_qty(
    price: float,
    sl: float,
    capital_cfg: CapitalConfig,
    existing_notional: float = 0.0,
) -> tuple[int, float, str]:
    if price <= 0:
        return 0, 0.0, "invalid price"
    risk_per_share = abs(price - sl)
    if risk_per_share <= 0:
        return 0, 0.0, "invalid stop-loss distance"

    budget = capital_cfg.initial_capital * (capital_cfg.risk_per_trade_pct / 100.0)
    max_notional = max(0.0, capital_cfg.initial_capital * capital_cfg.max_leverage - existing_notional)
    if max_notional < price:
        return 0, 0.0, "leverage cap reached"

    qty_risk = math.floor(budget / risk_per_share)
    qty_lev = math.floor(max_notional / price)
    qty = min(qty_risk, qty_lev)

    if qty <= 0:
        if capital_cfg.allow_min_qty and qty_lev >= 1:
            one_share_risk_pct = (risk_per_share / capital_cfg.initial_capital) * 100.0
            if one_share_risk_pct <= capital_cfg.max_1share_risk_pct:
                return 1, risk_per_share, "ok (1-share minimum)"
        return 0, 0.0, "stop distance exceeds risk budget"

    return int(qty), round(qty * risk_per_share, 2), "ok"


def pre_trade_check(
    symbol: str,
    sector: str,
    side: str,
    price: float,
    sl: float,
    tp: float,
    capital_cfg: CapitalConfig,
    costs_cfg: CostsConfig,
    *,
    killed: bool,
    daily_pnl: float,
    trades_today: int,
    open_positions: dict[str, dict[str, Any]],
) -> RiskDecision:
    if killed:
        return RiskDecision(False, 0, 0.0, 0.0, "Kill switch is active")

    daily_loss_limit = -abs(capital_cfg.initial_capital * (capital_cfg.max_daily_loss_pct / 100.0))
    if daily_pnl <= daily_loss_limit:
        return RiskDecision(False, 0, 0.0, 0.0, f"Daily loss limit hit ({daily_pnl:.0f} <= {daily_loss_limit:.0f})")

    if symbol in open_positions:
        return RiskDecision(False, 0, 0.0, 0.0, f"Already open in {symbol}")

    if len(open_positions) >= capital_cfg.max_positions:
        return RiskDecision(False, 0, 0.0, 0.0, f"Max open positions ({capital_cfg.max_positions}) reached")

    if trades_today >= capital_cfg.max_trades_per_day:
        return RiskDecision(False, 0, 0.0, 0.0, f"Max trades/day ({capital_cfg.max_trades_per_day}) reached")

    # Correlation cap: sector + direction
    same_bucket = sum(
        1 for p in open_positions.values()
        if p.get("sector") == sector and p.get("side") == side
    )
    if same_bucket >= capital_cfg.max_per_sector_side:
        return RiskDecision(
            False, 0, 0.0, 0.0,
            f"Sector correlation cap ({capital_cfg.max_per_sector_side}) for {sector} {side}",
        )

    existing_notional = sum(float(p["entry_price"]) * int(p["qty"]) for p in open_positions.values())
    qty, risk_amt, msg = compute_qty(price, sl, capital_cfg, existing_notional)
    if qty <= 0:
        return RiskDecision(False, 0, 0.0, 0.0, msg)

    est_charges = estimate_charges(price, tp if tp > 0 else price, qty, costs_cfg, side)
    if est_charges > 0 and risk_amt < est_charges * costs_cfg.cost_gate_mult:
        return RiskDecision(
            False, 0, risk_amt, est_charges,
            f"Cost gate: 1R ₹{risk_amt:.0f} < {costs_cfg.cost_gate_mult:.1f}x charges ₹{est_charges:.0f}",
        )

    return RiskDecision(True, qty, risk_amt, est_charges, "approved")
