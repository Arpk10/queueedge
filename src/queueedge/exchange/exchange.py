from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from queueedge.exchange.latency import LatencyModel
from queueedge.exchange.matching import MatchingEngine, OrderOutcome
from queueedge.exchange.order_book import OrderBook
from queueedge.exchange.scheduler import EventScheduler
from queueedge.exchange.types import (
    Event,
    EventType,
    Execution,
    Order,
    OrderStatus,
    Side,
)


@dataclass(frozen=True)
class CancelRequest:
    agent_id: str
    order_id: str
    submit_time_ns: int


@dataclass(frozen=True)
class ExecutionReport:
    """Message delivered to an agent after inbound latency."""

    agent_id: str
    order_id: str
    report_type: str
    status: OrderStatus
    filled_quantity: int
    remaining_quantity: int
    exchange_time_ns: int
    last_fill_price: int | None = None
    last_fill_quantity: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class MarketData:
    """Public top-of-book snapshot delivered to subscribed agents after inbound latency."""

    exchange_time_ns: int
    best_bid: int | None
    best_ask: int | None
    bid_size: int
    ask_size: int

    @property
    def mid_ticks(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return 0.5 * (self.best_bid + self.best_ask)
        return None


ReportCallback = Callable[[ExecutionReport, int], None]
MarketDataCallback = Callable[[MarketData, int], None]
TimerCallback = Callable[[int], None]


class Exchange:
    """Authoritative discrete-event exchange orchestrating clock, latency, book, and matching."""

    def __init__(
        self,
        latency_model: LatencyModel | None = None,
        scheduler: EventScheduler | None = None,
        matching_engine: MatchingEngine | None = None,
    ) -> None:
        self.latency_model: LatencyModel = (
            latency_model if latency_model is not None else LatencyModel()
        )
        self.scheduler: EventScheduler = (
            scheduler if scheduler is not None else EventScheduler()
        )
        self.matching_engine: MatchingEngine = (
            matching_engine if matching_engine is not None else MatchingEngine()
        )
        self._order_owners: dict[str, str] = {}
        self._agent_reports: dict[str, list[tuple[int, ExecutionReport]]] = {}
        self._report_callbacks: dict[str, ReportCallback] = {}
        self._md_subscribers: dict[str, MarketDataCallback | None] = {}
        self._agent_md_feed: dict[str, list[tuple[int, MarketData]]] = {}
        self._event_log: list[Event] = []
        self._last_tob: tuple[int | None, int | None, int, int] = (None, None, 0, 0)
        self._mid_history: list[tuple[int, float]] = []

    @property
    def current_time_ns(self) -> int:
        return self.scheduler.current_time_ns

    @property
    def order_book(self) -> OrderBook:
        return self.matching_engine.order_book

    @property
    def event_log(self) -> list[Event]:
        return list(self._event_log)

    @property
    def mid_history(self) -> list[tuple[int, float]]:
        return list(self._mid_history)

    def register_agent_callback(self, agent_id: str, callback: ReportCallback) -> None:
        self._report_callbacks[agent_id] = callback

    def subscribe_market_data(
        self, agent_id: str, callback: MarketDataCallback | None = None
    ) -> None:
        self._md_subscribers[agent_id] = callback

    def schedule_timer(self, timestamp_ns: int, callback: TimerCallback) -> Event:
        """Schedule an exogenous wakeup event (e.g., agent arrival or fundamental shock)."""
        return self.scheduler.schedule_new(
            timestamp_ns=timestamp_ns,
            event_type=EventType.MARKET_DATA,
            payload=("__timer__", callback),
        )

    def submit_order(self, agent_id: str, order: Order) -> Event:
        """Agent submits an order at current simulated time; arrival is delayed by outbound latency."""
        if order.agent_id != agent_id:
            raise ValueError(f"Order.agent_id ({order.agent_id}) != submitter ({agent_id})")
        outbound_delay = self.latency_model.sample_outbound(agent_id, "submit_order")
        arrival_ns = self.current_time_ns + outbound_delay
        return self.scheduler.schedule_new(
            timestamp_ns=arrival_ns,
            event_type=EventType.ORDER_ARRIVAL,
            payload=order,
        )

    def submit_cancel(self, agent_id: str, order_id: str) -> Event:
        """Agent submits a cancellation request; arrival is delayed by outbound latency."""
        outbound_delay = self.latency_model.sample_outbound(agent_id, "cancel_order")
        arrival_ns = self.current_time_ns + outbound_delay
        req = CancelRequest(
            agent_id=agent_id,
            order_id=order_id,
            submit_time_ns=self.current_time_ns,
        )
        return self.scheduler.schedule_new(
            timestamp_ns=arrival_ns,
            event_type=EventType.CANCEL_ARRIVAL,
            payload=req,
        )

    def process_event(self, event: Event) -> None:
        """Dispatch a single due event from the scheduler."""
        self._event_log.append(event)

        if event.event_type == EventType.ORDER_ARRIVAL:
            assert isinstance(event.payload, Order)
            self._handle_order_arrival(event.payload, event.timestamp_ns)
        elif event.event_type == EventType.CANCEL_ARRIVAL:
            assert isinstance(event.payload, CancelRequest)
            self._handle_cancel_arrival(event.payload, event.timestamp_ns)
        elif event.event_type == EventType.EXECUTION_REPORT:
            assert isinstance(event.payload, ExecutionReport)
            self._deliver_execution_report(event.payload, event.timestamp_ns)
        elif event.event_type == EventType.MARKET_DATA:
            if isinstance(event.payload, tuple) and event.payload[0] == "__timer__":
                cb: TimerCallback = event.payload[1]
                cb(event.timestamp_ns)
            elif isinstance(event.payload, tuple) and len(event.payload) == 2:
                recipient_id, md = event.payload
                assert isinstance(recipient_id, str) and isinstance(md, MarketData)
                self._deliver_market_data(recipient_id, md, event.timestamp_ns)

    def run(self, until_ns: int) -> list[Event]:
        """Advance simulation up to until_ns, processing all scheduled events in causal order."""
        return self.scheduler.run_until(until_ns, handler=self.process_event)

    def get_order_status(self, order_id: str) -> OrderStatus | None:
        return self.matching_engine.get_order_status(order_id)

    def get_order_remaining(self, order_id: str) -> int | None:
        return self.matching_engine.get_order_remaining(order_id)

    def get_agent_reports(self, agent_id: str) -> list[tuple[int, ExecutionReport]]:
        return list(self._agent_reports.get(agent_id, []))

    def get_agent_market_data(self, agent_id: str) -> list[tuple[int, MarketData]]:
        return list(self._agent_md_feed.get(agent_id, []))

    def get_market_snapshot(self, levels: int = 5) -> dict:
        return {
            "timestamp_ns": self.current_time_ns,
            "best_bid": self.order_book.best_bid(),
            "best_ask": self.order_book.best_ask(),
            "bids": self.order_book.depth(Side.BUY, levels=levels),
            "asks": self.order_book.depth(Side.SELL, levels=levels),
        }

    def get_trade_history(self) -> list[Execution]:
        return self.matching_engine.executions

    def _handle_order_arrival(self, order: Order, arrival_ns: int) -> None:
        proc_delay = self.latency_model.sample_exchange_processing()
        exec_time_ns = arrival_ns + proc_delay
        outcome: OrderOutcome = self.matching_engine.process_order(order, exec_time_ns)

        if outcome.status != OrderStatus.REJECTED:
            self._order_owners[order.order_id] = order.agent_id

        for execution in outcome.executions:
            passive_id = (
                execution.sell_order_id
                if order.side == Side.BUY
                else execution.buy_order_id
            )
            passive_agent = self._order_owners.get(passive_id)
            passive_outcome = self.matching_engine.get_outcome(passive_id)
            if passive_agent is not None and passive_outcome is not None:
                is_full = passive_outcome.remaining_quantity == 0
                passive_report = ExecutionReport(
                    agent_id=passive_agent,
                    order_id=passive_id,
                    report_type="fill" if is_full else "partial_fill",
                    status=passive_outcome.status,
                    filled_quantity=passive_outcome.filled_quantity,
                    remaining_quantity=passive_outcome.remaining_quantity,
                    exchange_time_ns=exec_time_ns,
                    last_fill_price=execution.price_ticks,
                    last_fill_quantity=execution.quantity,
                )
                self._schedule_report(passive_agent, exec_time_ns, passive_report)

        if outcome.status == OrderStatus.REJECTED:
            report_type = "reject"
        elif outcome.status == OrderStatus.FILLED:
            report_type = "fill"
        elif outcome.status == OrderStatus.PARTIALLY_FILLED:
            report_type = "partial_fill"
        elif outcome.status == OrderStatus.CANCELLED:
            report_type = "cancel_ack"
        else:
            report_type = "ack"

        last_exec = outcome.executions[-1] if outcome.executions else None
        aggressor_report = ExecutionReport(
            agent_id=order.agent_id,
            order_id=order.order_id,
            report_type=report_type,
            status=outcome.status,
            filled_quantity=outcome.filled_quantity,
            remaining_quantity=outcome.remaining_quantity,
            exchange_time_ns=exec_time_ns,
            last_fill_price=last_exec.price_ticks if last_exec else None,
            last_fill_quantity=last_exec.quantity if last_exec else 0,
            reason=outcome.reject_reason,
        )
        self._schedule_report(order.agent_id, exec_time_ns, aggressor_report)
        self._maybe_publish_market_data(exec_time_ns)

    def _handle_cancel_arrival(self, req: CancelRequest, arrival_ns: int) -> None:
        proc_delay = self.latency_model.sample_exchange_processing()
        exec_time_ns = arrival_ns + proc_delay

        owner = self._order_owners.get(req.order_id)
        if owner is None or owner != req.agent_id:
            report = ExecutionReport(
                agent_id=req.agent_id,
                order_id=req.order_id,
                report_type="cancel_reject",
                status=self.get_order_status(req.order_id) or OrderStatus.REJECTED,
                filled_quantity=0,
                remaining_quantity=self.get_order_remaining(req.order_id) or 0,
                exchange_time_ns=exec_time_ns,
                reason="Unknown order or unauthorized agent",
            )
            self._schedule_report(req.agent_id, exec_time_ns, report)
            return

        cancelled = self.matching_engine.process_cancel(req.order_id, exec_time_ns)
        outcome = self.matching_engine.get_outcome(req.order_id)
        filled_qty = outcome.filled_quantity if outcome else 0
        rem_qty = outcome.remaining_quantity if outcome else 0
        status = outcome.status if outcome else OrderStatus.REJECTED

        report = ExecutionReport(
            agent_id=req.agent_id,
            order_id=req.order_id,
            report_type="cancel_ack" if cancelled else "cancel_reject",
            status=status,
            filled_quantity=filled_qty,
            remaining_quantity=rem_qty,
            exchange_time_ns=exec_time_ns,
            reason=None if cancelled else "Order already filled or cancelled",
        )
        self._schedule_report(req.agent_id, exec_time_ns, report)
        if cancelled:
            self._maybe_publish_market_data(exec_time_ns)

    def _maybe_publish_market_data(self, exchange_time_ns: int) -> None:
        bb = self.order_book.best_bid()
        ba = self.order_book.best_ask()
        bid_sz = self.order_book.total_quantity(Side.BUY, bb) if bb is not None else 0
        ask_sz = self.order_book.total_quantity(Side.SELL, ba) if ba is not None else 0
        tob = (bb, ba, bid_sz, ask_sz)
        if tob == self._last_tob:
            return
        self._last_tob = tob

        md = MarketData(
            exchange_time_ns=exchange_time_ns,
            best_bid=bb,
            best_ask=ba,
            bid_size=bid_sz,
            ask_size=ask_sz,
        )
        if md.mid_ticks is not None:
            self._mid_history.append((exchange_time_ns, md.mid_ticks))

        for agent_id in self._md_subscribers:
            inbound_delay = self.latency_model.sample_inbound(agent_id, "market_data")
            self.scheduler.schedule_new(
                timestamp_ns=exchange_time_ns + inbound_delay,
                event_type=EventType.MARKET_DATA,
                payload=(agent_id, md),
            )

    def _schedule_report(
        self, agent_id: str, exec_time_ns: int, report: ExecutionReport
    ) -> None:
        inbound_delay = self.latency_model.sample_inbound(agent_id, report.report_type)
        receipt_ns = exec_time_ns + inbound_delay
        self.scheduler.schedule_new(
            timestamp_ns=receipt_ns,
            event_type=EventType.EXECUTION_REPORT,
            payload=report,
        )

    def _deliver_execution_report(
        self, report: ExecutionReport, receipt_ns: int
    ) -> None:
        self._agent_reports.setdefault(report.agent_id, []).append((receipt_ns, report))
        callback = self._report_callbacks.get(report.agent_id)
        if callback is not None:
            callback(report, receipt_ns)

    def _deliver_market_data(
        self, agent_id: str, md: MarketData, receipt_ns: int
    ) -> None:
        self._agent_md_feed.setdefault(agent_id, []).append((receipt_ns, md))
        callback = self._md_subscribers.get(agent_id)
        if callback is not None:
            callback(md, receipt_ns)
