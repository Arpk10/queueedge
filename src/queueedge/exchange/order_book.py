from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass

from queueedge.exchange.types import Order, OrderStatus, OrderType, Side


@dataclass
class BookOrder:
    """Mutable exchange-internal representation of a resting order."""

    order: Order
    remaining_quantity: int
    arrival_sequence: int
    status: OrderStatus = OrderStatus.RESTING

    @property
    def order_id(self) -> str:
        return self.order.order_id

    @property
    def agent_id(self) -> str:
        return self.order.agent_id

    @property
    def side(self) -> Side:
        return self.order.side

    @property
    def price_ticks(self) -> int:
        assert self.order.price_ticks is not None
        return self.order.price_ticks


class OrderBook:
    """Single-instrument price-time-priority limit order book."""

    def __init__(self) -> None:
        self._bid_prices: list[int] = []
        self._ask_prices: list[int] = []
        self._bid_levels: dict[int, deque[BookOrder]] = {}
        self._ask_levels: dict[int, deque[BookOrder]] = {}
        self._orders: dict[str, BookOrder] = {}
        self._arrival_counter: int = 0

    def add_order(self, order: Order, remaining_quantity: int | None = None) -> BookOrder:
        """Insert a limit order at the tail of its price level FIFO queue."""
        if order.order_type != OrderType.LIMIT:
            raise ValueError("Only LIMIT orders can rest on the OrderBook")
        if order.price_ticks is None or order.price_ticks <= 0:
            raise ValueError("Resting limit order must have positive integer price_ticks")
        if order.order_id in self._orders:
            raise ValueError(f"Duplicate live order_id in book: {order.order_id}")

        rem = order.quantity if remaining_quantity is None else remaining_quantity
        if rem <= 0 or rem > order.quantity:
            raise ValueError(f"Invalid remaining_quantity {rem} for order {order.order_id}")

        status = (
            OrderStatus.RESTING
            if rem == order.quantity
            else OrderStatus.PARTIALLY_FILLED
        )
        book_order = BookOrder(
            order=order,
            remaining_quantity=rem,
            arrival_sequence=self._arrival_counter,
            status=status,
        )
        self._arrival_counter += 1

        prices, levels = self._side_containers(order.side)
        price = order.price_ticks
        if price not in levels:
            bisect.insort(prices, price)
            levels[price] = deque()
        levels[price].append(book_order)
        self._orders[order.order_id] = book_order
        return book_order

    def remove_order(self, order_id: str) -> BookOrder | None:
        """Remove a live order from the book by ID."""
        book_order = self._orders.pop(order_id, None)
        if book_order is None:
            return None

        prices, levels = self._side_containers(book_order.side)
        price = book_order.price_ticks
        level_queue = levels[price]
        level_queue.remove(book_order)

        if not level_queue:
            del levels[price]
            idx = bisect.bisect_left(prices, price)
            prices.pop(idx)

        return book_order

    def get_order(self, order_id: str) -> BookOrder | None:
        """Return the resting BookOrder if live, else None."""
        return self._orders.get(order_id)

    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def best_level(self, side: Side) -> deque[BookOrder] | None:
        """Return the FIFO queue at the top of book for the specified side."""
        if side == Side.BUY:
            best = self.best_bid()
            return self._bid_levels[best] if best is not None else None
        best = self.best_ask()
        return self._ask_levels[best] if best is not None else None

    def pop_front_at_best(self, side: Side) -> BookOrder:
        """Remove and return the highest-priority resting order on the given side."""
        prices, levels = self._side_containers(side)
        if not prices:
            raise IndexError(f"No resting orders on {side.value} side")

        best_price = prices[-1] if side == Side.BUY else prices[0]
        level_queue = levels[best_price]
        book_order = level_queue.popleft()
        del self._orders[book_order.order_id]

        if not level_queue:
            del levels[best_price]
            if side == Side.BUY:
                prices.pop()
            else:
                prices.pop(0)

        return book_order

    def depth(self, side: Side, levels: int = 5) -> list[tuple[int, int, int]]:
        """Return top N price levels as (price_ticks, total_quantity, order_count)."""
        if levels <= 0:
            return []
        if side == Side.BUY:
            target_prices = reversed(self._bid_prices[-levels:])
            book_levels = self._bid_levels
        else:
            target_prices = iter(self._ask_prices[:levels])
            book_levels = self._ask_levels

        snapshot: list[tuple[int, int, int]] = []
        for price in target_prices:
            q = book_levels[price]
            total_qty = sum(bo.remaining_quantity for bo in q)
            snapshot.append((price, total_qty, len(q)))
        return snapshot

    def queue_position(self, order_id: str) -> int | None:
        """Return 0-indexed FIFO position at the order's price level, or None."""
        book_order = self._orders.get(order_id)
        if book_order is None:
            return None
        _, levels = self._side_containers(book_order.side)
        level_queue = levels[book_order.price_ticks]
        for idx, candidate in enumerate(level_queue):
            if candidate.order_id == order_id:
                return idx
        return None

    def total_quantity(self, side: Side, price_ticks: int) -> int:
        """Return aggregate resting quantity at a given side and price level."""
        _, levels = self._side_containers(side)
        level_queue = levels.get(price_ticks)
        if not level_queue:
            return 0
        return sum(bo.remaining_quantity for bo in level_queue)

    def all_orders(self) -> list[BookOrder]:
        """Return all currently resting orders."""
        return list(self._orders.values())

    def _side_containers(
        self, side: Side
    ) -> tuple[list[int], dict[int, deque[BookOrder]]]:
        if side == Side.BUY:
            return self._bid_prices, self._bid_levels
        return self._ask_prices, self._ask_levels
