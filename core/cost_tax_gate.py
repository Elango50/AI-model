"""Exact NSE Intraday Charge, Slippage, 31.2% ITR-3 Tax & Risk-First Sizing Gate.

All rules are locked to config/trading_config.yaml:
- Brokerage: min(0.05%, ₹10) per executed order (each leg)
- STT: 0.025% on SELL leg only (symmetric for LONG and SHORT)
- NSE Txn + IPFT: 0.00307% on both legs
- SEBI Turnover Fee: 0.0001% on both legs
- Stamp Duty: 0.003% on BUY leg only
- GST: 18% on (Brokerage + NSE Txn + SEBI)
- Modeled Slippage: 0.03% per leg
- Tax: 31.2% speculative business income (ITR-3), charges deductible
- Hard Risk Cap: ₹1,000 net loss/trade under 2.0x MIS (₹2,00,000 max notional)
- Vetoes: Net Pre-Tax R:R < 2.2:1 OR Friction-to-Gross-Profit > 12%
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CFG_PATH = ROOT / "config" / "trading_config.yaml"


def load_trading_config(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_CFG_PATH
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def round_tick(price: float, tick: float = 0.05) -> float:
    return round(round(price / tick) * tick, 2)


@dataclass
class LegCharges:
    side: str               # BUY | SELL
    turnover: float
    brokerage: float
    stt: float
    nse_txn_ipft: float
    sebi: float
    stamp_duty: float
    gst: float
    slippage_cost: float
    total_statutory: float  # Excludes modeled slippage (for ITR-3 contract-note reconciliation)
    total_with_slip: float


@dataclass
class RoundTripBreakdown:
    entry_leg: LegCharges
    exit_leg: LegCharges
    gross_pnl: float
    deductible_charges: float     # Exact statutory + brokerage (excl. slippage)
    modeled_slippage: float
    net_pre_tax_pnl: float        # gross - deductible_charges - slippage
    net_pre_tax_no_slip: float    # gross - deductible_charges (actual ledger form)
    est_tax_31_2: float           # 31.2% on positive net_pre_tax_pnl
    net_post_tax_pnl: float


@dataclass
class TradeGateResult:
    approved: bool
    veto_reason: str
    symbol: str
    side: str                     # BUY | SELL
    qty: int
    entry_price: float
    max_chase_price: float
    sl_price: float
    target_price: float
    atr: float
    notional: float
    gross_risk: float
    net_loss_at_sl: float         # Includes ALL charges + slippage
    gross_profit_at_tp: float
    est_charges_at_tp: float      # Statutory + brokerage (excl. slippage)
    est_slippage_at_tp: float
    total_friction_at_tp: float   # Charges + slippage
    friction_to_gross_pct: float
    net_pre_tax_profit: float
    net_pre_tax_rr: float
    est_tax_at_tp: float
    net_post_tax_profit: float
    net_post_tax_rr: float
    cost_adjusted_be: float       # Breakeven price covering round-trip charges + slippage

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CostTaxGate:
    def __init__(self, cfg: dict[str, Any] | None = None):
        raw = cfg or load_trading_config()
        cap = raw.get("capital", {})
        ch = raw.get("charges", {})
        tx = raw.get("tax", {})

        self.capital = float(cap.get("total_capital", 100000.0))
        self.max_leverage = float(cap.get("max_leverage", 2.0))
        self.max_notional = self.capital * self.max_leverage
        self.max_risk_inr = float(cap.get("max_risk_per_trade", 1000.0))
        self.min_net_rr = float(cap.get("min_net_rr", 2.2))
        self.max_friction_pct = float(cap.get("max_friction_pct", 12.0))
        self.max_chase_atr_mult = float(cap.get("max_chase_atr_mult", 0.20))

        self.brokerage_pct = float(ch.get("brokerage_pct", 0.05))
        self.brokerage_cap = float(ch.get("brokerage_cap_inr", 10.0))
        self.stt_sell_pct = float(ch.get("stt_sell_pct", 0.025))
        self.nse_txn_ipft_pct = float(ch.get("nse_txn_ipft_pct", 0.00307))
        self.sebi_pct = float(ch.get("sebi_pct", 0.0001))
        self.stamp_buy_pct = float(ch.get("stamp_buy_pct", 0.003))
        self.gst_pct = float(ch.get("gst_pct", 18.0))
        self.slippage_pct = float(ch.get("slippage_pct_per_leg", 0.03))

        self.tax_rate = float(tx.get("effective_rate_pct", 31.2)) / 100.0

    def compute_leg(self, side: str, price: float, qty: int, include_slippage: bool = True) -> LegCharges:
        s = side.upper()
        if s not in ("BUY", "SELL"):
            raise ValueError(f"side must be BUY or SELL, got {side}")
        turnover = max(0.0, float(price) * int(qty))
        brokerage = min(self.brokerage_cap, turnover * (self.brokerage_pct / 100.0)) if turnover > 0 else 0.0
        stt = turnover * (self.stt_sell_pct / 100.0) if s == "SELL" else 0.0
        nse_txn = turnover * (self.nse_txn_ipft_pct / 100.0)
        sebi = turnover * (self.sebi_pct / 100.0)
        stamp = turnover * (self.stamp_buy_pct / 100.0) if s == "BUY" else 0.0
        gst = (brokerage + nse_txn + sebi) * (self.gst_pct / 100.0)
        slip = turnover * (self.slippage_pct / 100.0) if include_slippage else 0.0
        total_stat = brokerage + stt + nse_txn + sebi + stamp + gst
        return LegCharges(
            side=s,
            turnover=round(turnover, 4),
            brokerage=round(brokerage, 4),
            stt=round(stt, 4),
            nse_txn_ipft=round(nse_txn, 4),
            sebi=round(sebi, 4),
            stamp_duty=round(stamp, 4),
            gst=round(gst, 4),
            slippage_cost=round(slip, 4),
            total_statutory=round(total_stat, 4),
            total_with_slip=round(total_stat + slip, 4),
        )

    def compute_round_trip(
        self,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: int,
        include_slippage: bool = True,
    ) -> RoundTripBreakdown:
        s = side.upper()
        entry_leg = self.compute_leg(s, entry_price, qty, include_slippage=include_slippage)
        exit_side = "SELL" if s == "BUY" else "BUY"
        exit_leg = self.compute_leg(exit_side, exit_price, qty, include_slippage=include_slippage)

        gross = (exit_price - entry_price) * qty if s == "BUY" else (entry_price - exit_price) * qty
        deductible = entry_leg.total_statutory + exit_leg.total_statutory
        slip = entry_leg.slippage_cost + exit_leg.slippage_cost
        net_no_slip = gross - deductible
        net_pre_tax = gross - deductible - slip
        tax_due = max(0.0, net_pre_tax) * self.tax_rate
        net_post_tax = net_pre_tax - tax_due

        return RoundTripBreakdown(
            entry_leg=entry_leg,
            exit_leg=exit_leg,
            gross_pnl=round(gross, 2),
            deductible_charges=round(deductible, 2),
            modeled_slippage=round(slip, 2),
            net_pre_tax_pnl=round(net_pre_tax, 2),
            net_pre_tax_no_slip=round(net_no_slip, 2),
            est_tax_31_2=round(tax_due, 2),
            net_post_tax_pnl=round(net_post_tax, 2),
        )

    def cost_adjusted_breakeven(self, side: str, entry_price: float, qty: int) -> float:
        """Exact exit price where net PnL (incl. charges + slippage) equals ₹0."""
        if qty <= 0 or entry_price <= 0:
            return round_tick(entry_price)
        rt = self.compute_round_trip(side, entry_price, entry_price, qty, include_slippage=True)
        cost_per_share = (rt.deductible_charges + rt.modeled_slippage) / qty
        be = entry_price + cost_per_share if side.upper() == "BUY" else entry_price - cost_per_share
        return round_tick(be)

    def evaluate_trade(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        sl_price: float,
        target_price: float,
        atr: float,
    ) -> TradeGateResult:
        s = side.upper()
        entry = round_tick(entry_price)
        sl = round_tick(sl_price)
        tp = round_tick(target_price)
        chase = round_tick(entry + self.max_chase_atr_mult * atr) if s == "BUY" else round_tick(entry - self.max_chase_atr_mult * atr)

        def _veto(reason: str, qty: int = 0) -> TradeGateResult:
            return TradeGateResult(
                approved=False, veto_reason=reason, symbol=symbol, side=s, qty=qty,
                entry_price=entry, max_chase_price=chase, sl_price=sl, target_price=tp,
                atr=round(atr, 2), notional=round(entry * qty, 2), gross_risk=0.0,
                net_loss_at_sl=0.0, gross_profit_at_tp=0.0, est_charges_at_tp=0.0,
                est_slippage_at_tp=0.0, total_friction_at_tp=0.0, friction_to_gross_pct=0.0,
                net_pre_tax_profit=0.0, net_pre_tax_rr=0.0, est_tax_at_tp=0.0,
                net_post_tax_profit=0.0, net_post_tax_rr=0.0, cost_adjusted_be=entry,
            )

        if entry <= 0 or sl <= 0 or tp <= 0:
            return _veto("Invalid price/SL/TP")
        if s == "BUY" and (sl >= entry or tp <= entry):
            return _veto("Invalid BUY geometry (require SL < Entry < TP)")
        if s == "SELL" and (sl <= entry or tp >= entry):
            return _veto("Invalid SELL geometry (require TP < Entry < SL)")

        # Risk-first sizing capped strictly by 2.0x MIS notional AND ₹1,000 hard NET loss (incl. fees + slippage)
        max_qty_notional = math.floor(self.max_notional / entry)
        if max_qty_notional < 1:
            return _veto("Price exceeds 2.0x MIS notional cap (₹2,00,000)")

        risk_ps_gross = abs(entry - sl)
        est_qty = min(max_qty_notional, math.floor(self.max_risk_inr / max(risk_ps_gross, 0.01)))
        # Decrement down until NET loss at SL (including all charges + slippage) <= ₹1,000
        qty = max(0, est_qty)
        while qty >= 1:
            rt_sl = self.compute_round_trip(s, entry, sl, qty, include_slippage=True)
            if abs(rt_sl.net_pre_tax_pnl) <= self.max_risk_inr:
                break
            qty -= 1

        if qty < 1:
            return _veto("Even 1 share exceeds ₹1,000 hard net risk cap")

        rt_sl = self.compute_round_trip(s, entry, sl, qty, include_slippage=True)
        rt_tp = self.compute_round_trip(s, entry, tp, qty, include_slippage=True)

        net_loss_sl = abs(rt_sl.net_pre_tax_pnl)
        gross_risk = round(risk_ps_gross * qty, 2)
        gross_profit_tp = rt_tp.gross_pnl
        total_friction = round(rt_tp.deductible_charges + rt_tp.modeled_slippage, 2)
        friction_pct = round((total_friction / gross_profit_tp) * 100.0, 2) if gross_profit_tp > 0 else 999.0

        net_pre_tax_rr = round(rt_tp.net_pre_tax_pnl / net_loss_sl, 2) if net_loss_sl > 0 else 0.0
        net_post_tax_rr = round(rt_tp.net_post_tax_pnl / net_loss_sl, 2) if net_loss_sl > 0 else 0.0
        be = self.cost_adjusted_breakeven(s, entry, qty)

        veto = ""
        if rt_tp.net_pre_tax_pnl <= 0:
            veto = "Expected net profit <= ₹0 after charges & slippage"
        elif friction_pct > self.max_friction_pct:
            veto = f"Friction {friction_pct:.1f}% > {self.max_friction_pct:.1f}% max gross-profit cap"
        elif net_pre_tax_rr < self.min_net_rr:
            veto = f"Net Pre-Tax R:R {net_pre_tax_rr:.2f} < {self.min_net_rr:.2f} minimum"

        return TradeGateResult(
            approved=(veto == ""),
            veto_reason=veto,
            symbol=symbol,
            side=s,
            qty=qty,
            entry_price=entry,
            max_chase_price=chase,
            sl_price=sl,
            target_price=tp,
            atr=round(atr, 2),
            notional=round(entry * qty, 2),
            gross_risk=gross_risk,
            net_loss_at_sl=round(net_loss_sl, 2),
            gross_profit_at_tp=gross_profit_tp,
            est_charges_at_tp=rt_tp.deductible_charges,
            est_slippage_at_tp=rt_tp.modeled_slippage,
            total_friction_at_tp=total_friction,
            friction_to_gross_pct=friction_pct,
            net_pre_tax_profit=rt_tp.net_pre_tax_pnl,
            net_pre_tax_rr=net_pre_tax_rr,
            est_tax_at_tp=rt_tp.est_tax_31_2,
            net_post_tax_profit=rt_tp.net_post_tax_pnl,
            net_post_tax_rr=net_post_tax_rr,
            cost_adjusted_be=be,
        )
