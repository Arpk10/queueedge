from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"


class OrderStatus(str, Enum):
    PENDING = "pending"
    RESTING = "resting"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class EventType(str, Enum):
    SUBMIT_ORDER = "submit_order"
    CANCEL_ORDER = "cancel_order"
    ORDER_ARRIVAL = "order_arrival"
    CANCEL_ARRIVAL = "cancel_arrival"
    EXECUTION_REPORT = "execution_report"
    MARKET_DATA = "market_data"


@dataclass(frozen=True)
class Order:
    order_id: str
    agent_id: str
    side: Side
    order_type: OrderType
    quantity: int
    timestamp_ns: int
    price_ticks: int | None = None


@dataclass(frozen=True)
class Execution:
    execution_id: int
    buy_order_id: str
    sell_order_id: str
    price_ticks: int
    quantity: int
    timestamp_ns: int


@dataclass(frozen=True)
class PreventedSelfTrade:
    aggressor_order_id: str
    resting_order_id: str
    agent_id: str
    price_ticks: int
    prevented_quantity: int
    timestamp_ns: int


@dataclass(frozen=True)
class Event:
    timestamp_ns: int
    sequence: int
    event_type: EventType
    payload: object
