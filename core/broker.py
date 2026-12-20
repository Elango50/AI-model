"""Backward-compatible broker classes used by the legacy CockpitEngine surface."""
from __future__ import annotations

from typing import Any, Callable

from feeds.broker_bridge import KotakNeoV3Bridge


class PaperBroker:
    def __init__(self, ltp_getter: Callable[[str], float | None], costs: Any = None):
        self.get_ltp = ltp_getter
        self.costs = costs

    def place(
        self,
        symbol: str,
        side: str,
        qty: int,
        *,
        order_type: str = "L",
        price: float = 0.0,
        trigger_price: float = 0.0,
        tag: str = "PAPER",
    ) -> dict[str, Any]:
        fill = float(price or self.get_ltp(symbol) or 0.0)
        if fill <= 0:
            raise RuntimeError(f"No paper fill price for {symbol}")
        return {
            "order_id": f"PAPER-{symbol}-{side}-{int(qty)}",
            "price": fill,
            "status": "complete",
            "order_type": order_type,
            "tag": tag,
        }


class KotakNeoBroker(KotakNeoV3Bridge):
    """Compatibility adapter with the older .place/.load_tokens/.start_feed API."""

    def __init__(
        self,
        *,
        segment: str = "nse_cm",
        product: str = "MIS",
        on_tick: Callable[[str, float, float | None], None] | None = None,
        on_position_update: Callable[[dict[str, Any]], None] | None = None,
        on_order_update: Callable[[dict[str, Any]], None] | None = None,
    ):
        super().__init__(
            segment=segment,
            product=product,
            on_tick=on_tick,
            on_position_update=on_position_update,
            on_order_update=on_order_update,
        )

    def load_tokens(self, symbols: list[str]) -> list[str]:
        return self.load_tokens_from_scrip_master(symbols)

    def start_feed(self) -> None:
        self.start_streams()

    def stop_feed(self) -> None:
        self.stop_streams()

    def place(
        self,
        symbol: str,
        side: str,
        qty: int,
        *,
        order_type: str = "L",
        price: float,
        trigger_price: float = 0.0,
        tag: str = "COPILOT",
    ) -> dict[str, Any]:
        if order_type.upper() == "SL":
            return self.place_sl_order(
                symbol,
                side,
                qty,
                trigger_price,
                price,
                tag=tag,
            )
        return self.place_limit_order(
            symbol,
            side,
            qty,
            price,
            tag=tag,
        )

    def net_positions(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for row in self.positions():
            trd_sym = str(row.get("trdSym", "")).upper()
            symbol = trd_sym[:-3] if trd_sym.endswith("-EQ") else trd_sym
            if not symbol:
                continue
            buy_qty = int(float(row.get("flBuyQty") or 0))
            sell_qty = int(float(row.get("flSellQty") or 0))
            result[symbol] = float(buy_qty - sell_qty)
        return result


__all__ = ["KotakNeoV3Bridge", "KotakNeoBroker", "PaperBroker"]
