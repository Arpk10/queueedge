from __future__ import annotations

from dataclasses import dataclass

from queueedge.exchange.order_book import OrderBook
from queueedge.exchange.types import (
    Execution,
    Order,
    OrderStatus,
    OrderType,
    PreventedSelfTrade,
    Side,
)


@dataclass(frozen=True)
class OrderOutcome:
    """Authoritative exchange disposition for a processed order."""

    order_id: str
    status: OrderStatus
    filled_quantity: int
    remaining_quantity: int
    executions: list[Execution]
    prevented_self_trades: list[PreventedSelfTrade]
    reject_reason: str | None = None


class MatchingEngine:
    """Price-time-priority matching engine with cancel-aggressor STP."""

    def __init__(self, order_book: OrderBook | None = None) -> None:
        self.order_book: OrderBook = order_book if order_book is not None else OrderBook()
        self._seen_order_ids: set[str] = set()
        self._execution_counter: int = 0
        self._executions: list[Execution] = []
        self._prevented_self_trades: list[PreventedSelfTrade] = []
        self._outcomes: dict[str, OrderOutcome] = {}

    @property
    def executions(self) -> list[Execution]:
        return list(self._executions)

    @property
    def prevented_self_trades(self) -> list[PreventedSelfTrade]:
        return list(self._prevented_self_trades)

    def get_outcome(self, order_id: str) -> OrderOutcome | None:
        return self._outcomes.get(order_id)

    def get_order_status(self, order_id: str) -> OrderStatus | None:
        resting = self.order_book.get_order(order_id)
        if resting is not None:
            return resting.status
        outcome = self._outcomes.get(order_id)
        return outcome.status if outcome is not None else None

    def get_order_remaining(self, order_id: str) -> int | None:
        resting = self.order_book.get_order(order_id)
        if resting is not None:
            return resting.remaining_quantity
        outcome = self._outcomes.get(order_id)
        return outcome.remaining_quantity if outcome is not None else None

    def process_order(self, order: Order, exchange_time_ns: int) -> OrderOutcome:
        """Dispatch a limit or market order into the matching engine."""
        if order.order_type == OrderType.LIMIT:
            return self.process_limit_order(order, exchange_time_ns)
        if order.order_type == OrderType.MARKET:
            return self.process_market_order(order, exchange_time_ns)
        raise ValueError(f"Unsupported order_type: {order.order_type}")

    def process_limit_order(
        self, order: Order, exchange_time_ns: int
    ) -> OrderOutcome:
        """Validate, match marketable portion, and rest or cancel remainder."""
        rejection = self._validate_order(order, require_price=True)
        if rejection is not None:
            return rejection

        self._seen_order_ids.add(order.order_id)
        executions, prevented, remaining, stp_triggered = self._match_loop(
            order, exchange_time_ns
        )
        filled = order.quantity - remaining

        if remaining == 0:
            status = OrderStatus.FILLED
        elif stp_triggered:
            status = OrderStatus.CANCELLED
            remaining = 0
        else:
            book_order = self.order_book.add_order(order, remaining_quantity=remaining)
            status = book_order.status

        outcome = OrderOutcome(
            order_id=order.order_id,
            status=status,
            filled_quantity=filled,
            remaining_quantity=remaining,
            executions=executions,
            prevented_self_trades=prevented,
        )
        self._outcomes[order.order_id] = outcome
        return outcome

    def process_market_order(
        self, order: Order, exchange_time_ns: int
    ) -> OrderOutcome:
        """Validate, execute against available liquidity, and cancel any unfilled remainder."""
        rejection = self._validate_order(order, require_price=False)
        if rejection is not None:
            return rejection

        self._seen_order_ids.add(order.order_id)
        executions, prevented, remaining, _ = self._match_loop(
            order, exchange_time_ns
        )
        filled = order.quantity - remaining

        status = OrderStatus.FILLED if remaining == 0 else OrderStatus.CANCELLED
        outcome = OrderOutcome(
            order_id=order.order_id,
            status=status,
            filled_quantity=filled,
            remaining_quantity=0,
            executions=executions,
            prevented_self_trades=prevented,
        )
        self._outcomes[order.order_id] = outcome
        return outcome

    def process_cancel(self, order_id: str, exchange_time_ns: int) -> bool:
        """Cancel a resting order if still live; return False if unknown or already terminal."""
        removed = self.order_book.remove_order(order_id)
        if removed is None:
            return False

        prior = self._outcomes.get(order_id)
        prior_filled = prior.filled_quantity if prior is not None else 0
        prior_execs = prior.executions if prior is not None else []
        prior_stp = prior.prevented_self_trades if prior is not None else []

        self._outcomes[order_id] = OrderOutcome(
            order_id=order_id,
            status=OrderStatus.CANCELLED,
            filled_quantity=prior_filled,
            remaining_quantity=0,
            executions=prior_execs,
            prevented_self_trades=prior_stp,
        )
        return True

    def match(self, incoming_order: Order, exchange_time_ns: int) -> list[Execution]:
        """Convenience wrapper returning only the executions generated by incoming_order."""
        outcome = self.process_order(incoming_order, exchange_time_ns)
        return outcome.executions

    def _validate_order(
        self, order: Order, require_price: bool
    ) -> OrderOutcome | None:
        reason: str | None = None
        if order.order_id in self._seen_order_ids:
            reason = f"Duplicate order_id: {order.order_id}"
        elif not isinstance(order.quantity, int) or isinstance(order.quantity, bool) or order.quantity <= 0:
            reason = f"Invalid quantity: {order.quantity}"
        elif require_price:
            if (
                order.price_ticks is None
                or not isinstance(order.price_ticks, int)
                or isinstance(order.price_ticks, bool)
                or order.price_ticks <= 0
            ):
                reason = f"Invalid limit price_ticks: {order.price_ticks}"
        else:
            if order.price_ticks is not None:
                reason = "Market order must not specify price_ticks"

        if reason is None:
            return None

        outcome = OrderOutcome(
            order_id=order.order_id,
            status=OrderStatus.REJECTED,
            filled_quantity=0,
            remaining_quantity=0,
            executions=[],
            prevented_self_trades=[],
            reject_reason=reason,
        )
        if order.order_id not in self._outcomes:
            self._outcomes[order.order_id] = outcome
        return outcome

    def _match_loop(
        self, incoming: Order, exchange_time_ns: int
    ) -> tuple[list[Execution], list[PreventedSelfTrade], int, bool]:
        executions: list[Execution] = []
        prevented: list[PreventedSelfTrade] = []
        remaining = incoming.quantity
        stp_triggered = False

        contra_side = Side.SELL if incoming.side == Side.BUY else Side.BUY

        while remaining > 0:
            best_contra_price = (
                self.order_book.best_ask()
                if incoming.side == Side.BUY
                else self.order_book.best_bid()
            )
            if best_contra_price is None:
                break

            if incoming.order_type == OrderType.LIMIT:
                assert incoming.price_ticks is not None
                if incoming.side == Side.BUY and best_contra_price > incoming.price_ticks:
                    break
                if incoming.side == Side.SELL and best_contra_price < incoming.price_ticks:
                    break

            level_queue = self.order_book.best_level(contra_side)
            assert level_queue is not None and len(level_queue) > 0
            resting = level_queue[0]

            if resting.agent_id == incoming.agent_id:
                stp_event = PreventedSelfTrade(
                    aggressor_order_id=incoming.order_id,
                    resting_order_id=resting.order_id,
                    agent_id=incoming.agent_id,
                    price_ticks=resting.price_ticks,
                    prevented_quantity=remaining,
                    timestamp_ns=exchange_time_ns,
                )
                prevented.append(stp_event)
                self._prevented_self_trades.append(stp_event)
                stp_triggered = True
                break

            trade_qty = min(remaining, resting.remaining_quantity)
            exec_price = resting.price_ticks

            buy_id = incoming.order_id if incoming.side == Side.BUY else resting.order_id
            sell_id = resting.order_id if incoming.side == Side.BUY else incoming.order_id

            execution = Execution(
                execution_id=self._execution_counter,
                buy_order_id=buy_id,
                sell_order_id=sell_id,
                price_ticks=exec_price,
                quantity=trade_qty,
                timestamp_ns=exchange_time_ns,
            )
            self._execution_counter += 1
            executions.append(execution)
            self._executions.append(execution)

            remaining -= trade_qty
            resting.remaining_quantity -= trade_qty

            if resting.remaining_quantity == 0:
                self.order_book.pop_front_at_best(contra_side)
                resting.status = OrderStatus.FILLED
                self._update_resting_outcome(resting, execution)
            else:
                resting.status = OrderStatus.PARTIALLY_FILLED
                self._update_resting_outcome(resting, execution)

        return executions, prevented, remaining, stp_triggered

    def _update_resting_outcome(self, resting, execution: Execution) -> None:
        prior = self._outcomes[resting.order_id]
        self._outcomes[resting.order_id] = OrderOutcome(
            order_id=resting.order_id,
            status=resting.status,
            filled_quantity=prior.filled_quantity + execution.quantity,
            remaining_quantity=resting.remaining_quantity,
            executions=[*prior.executions, execution],
            prevented_self_trades=prior.prevented_self_trades,
        )
