from __future__ import annotations

from dataclasses import dataclass

from queueedge.exchange.exchange import Exchange, ExecutionReport, MarketData
from queueedge.exchange.types import Order, OrderStatus, OrderType, Side


@dataclass
class TrackedOrder:
    order: Order
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    remaining_quantity: int = 0
    cancel_pending: bool = False


class BaseAgent:
    """Strictly causal trading agent interacting solely via delayed exchange messages."""

    def __init__(self, agent_id: str, exchange: Exchange) -> None:
        self.agent_id: str = agent_id
        self.exchange: Exchange = exchange
        self.inventory: int = 0
        self.cash_ticks: int = 0
        self.last_market_data: MarketData | None = None
        self.orders: dict[str, TrackedOrder] = {}
        self.cancel_acks: int = 0
        self.cancel_rejects: int = 0
        self._order_seq: int = 0

        self.exchange.register_agent_callback(agent_id, self._handle_report)
        self.exchange.subscribe_market_data(agent_id, self._handle_market_data)

    def next_order_id(self) -> str:
        oid = f"{self.agent_id}_O{self._order_seq}"
        self._order_seq += 1
        return oid

    def send_limit(self, side: Side, price_ticks: int, quantity: int) -> str:
        oid = self.next_order_id()
        order = Order(
            order_id=oid,
            agent_id=self.agent_id,
            side=side,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            timestamp_ns=self.exchange.current_time_ns,
            price_ticks=price_ticks,
        )
        self.orders[oid] = TrackedOrder(order=order, remaining_quantity=quantity)
        self.exchange.submit_order(self.agent_id, order)
        return oid

    def send_market(self, side: Side, quantity: int) -> str:
        oid = self.next_order_id()
        order = Order(
            order_id=oid,
            agent_id=self.agent_id,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity,
            timestamp_ns=self.exchange.current_time_ns,
            price_ticks=None,
        )
        self.orders[oid] = TrackedOrder(order=order, remaining_quantity=quantity)
        self.exchange.submit_order(self.agent_id, order)
        return oid

    def send_cancel(self, order_id: str) -> None:
        tracked = self.orders.get(order_id)
        if tracked is None or tracked.cancel_pending:
            return
        if tracked.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED):
            return
        tracked.cancel_pending = True
        self.exchange.submit_cancel(self.agent_id, order_id)

    def _handle_market_data(self, md: MarketData, receipt_ns: int) -> None:
        self.last_market_data = md
        self.on_market_data(md, receipt_ns)

    def _handle_report(self, report: ExecutionReport, receipt_ns: int) -> None:
        tracked = self.orders.get(report.order_id)
        if tracked is not None:
            tracked.status = report.status
            tracked.filled_quantity = report.filled_quantity
            tracked.remaining_quantity = report.remaining_quantity
            if report.last_fill_quantity > 0 and report.last_fill_price is not None:
                sign = 1 if tracked.order.side == Side.BUY else -1
                self.inventory += sign * report.last_fill_quantity
                self.cash_ticks -= sign * report.last_fill_quantity * report.last_fill_price

        if report.report_type == "cancel_ack" and tracked is not None and tracked.cancel_pending:
            self.cancel_acks += 1
        elif report.report_type == "cancel_reject":
            self.cancel_rejects += 1

        self.on_execution_report(report, receipt_ns)

    def on_market_data(self, md: MarketData, receipt_ns: int) -> None:
        """Override in subclass to react to delayed market data."""

    def on_execution_report(self, report: ExecutionReport, receipt_ns: int) -> None:
        """Override in subclass to react to delayed execution reports."""
