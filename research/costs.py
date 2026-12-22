"""Round-trip cost models for Indian equity (CNC delivery for swing, MIS for intraday).

All figures are fractions of traded value unless noted. Defaults mirror config/trading_config.yaml charges and
are overridable; verify against your Kotak plan before trusting absolute numbers.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    product: str = "CNC"             # CNC (delivery) | MIS (intraday)
    notional: float = 50_000.0       # assumed rupee value per leg (brokerage cap + DP charge depend on it)
    brokerage_pct: float = 0.05      # % per leg, capped by brokerage_cap_inr
    brokerage_cap_inr: float = 10.0
    stt_buy_pct: float = 0.1         # CNC: both legs 0.1%; MIS: sell only 0.025%
    stt_sell_pct: float = 0.1
    txn_pct: float = 0.00307         # NSE txn + IPFT, both legs
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.015     # CNC 0.015%; MIS 0.003%
    gst_pct: float = 18.0
    dp_charge_inr: float = 15.34     # depository charge on CNC sell (flat, incl. GST)
    slippage_pct_per_leg: float = 0.05

    @classmethod
    def cnc(cls, **kw) -> "CostModel":
        return cls(product="CNC", **kw)

    @classmethod
    def mis(cls, **kw) -> "CostModel":
        base = dict(product="MIS", stt_buy_pct=0.0, stt_sell_pct=0.025, stamp_buy_pct=0.003,
                    dp_charge_inr=0.0, slippage_pct_per_leg=0.03)
        base.update(kw)
        return cls(**base)

    def fee_fraction(self) -> float:
        """Statutory + brokerage + DP cost of one round trip, EXCLUDING slippage, as a fraction of notional."""
        n = self.notional
        brk_leg = min(self.brokerage_pct / 100.0 * n, self.brokerage_cap_inr)
        brokerage = 2.0 * brk_leg
        txn = 2.0 * n * self.txn_pct / 100.0
        sebi = 2.0 * n * self.sebi_pct / 100.0
        gst = (brokerage + txn + sebi) * self.gst_pct / 100.0
        stt = n * (self.stt_buy_pct + self.stt_sell_pct) / 100.0
        stamp = n * self.stamp_buy_pct / 100.0
        total = brokerage + txn + sebi + gst + stt + stamp + self.dp_charge_inr
        return total / n

    def slip(self) -> float:
        return self.slippage_pct_per_leg / 100.0

    def total_fraction(self) -> float:
        return self.fee_fraction() + 2.0 * self.slip()
