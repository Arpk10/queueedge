from queueedge.exchange.order_book import OrderBook
from queueedge.exchange.types import Order, OrderType, Side


def limit_buy(order_id: str, price: int, quantity: int, agent_id: str = "mm1", ts: int = 0) -> Order:
    return Order(
        order_id=order_id,
        agent_id=agent_id,
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        timestamp_ns=ts,
        price_ticks=price,
    )


def limit_sell(order_id: str, price: int, quantity: int, agent_id: str = "mm1", ts: int = 0) -> Order:
    return Order(
        order_id=order_id,
        agent_id=agent_id,
        side=Side.SELL,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        timestamp_ns=ts,
        price_ticks=price,
    )


def test_t01_empty_book_returns_no_best_bid_ask():
    book = OrderBook()
    assert book.best_bid() is None
    assert book.best_ask() is None
    assert book.depth(Side.BUY) == []
    assert book.depth(Side.SELL) == []


def test_t02_first_buy_order_rests_correctly():
    book = OrderBook()
    book.add_order(limit_buy("B1", price=100, quantity=5))
    assert book.best_bid() == 100
    assert book.best_ask() is None
    assert book.total_quantity(Side.BUY, 100) == 5
    assert book.queue_position("B1") == 0


def test_t03_first_sell_order_rests_correctly():
    book = OrderBook()
    book.add_order(limit_sell("S1", price=102, quantity=8))
    assert book.best_ask() == 102
    assert book.best_bid() is None
    assert book.total_quantity(Side.SELL, 102) == 8
    assert book.queue_position("S1") == 0


def test_t04_higher_bid_takes_precedence():
    book = OrderBook()
    book.add_order(limit_buy("B1", price=100, quantity=5))
    book.add_order(limit_buy("B2", price=101, quantity=5))
    assert book.best_bid() == 101
    assert book.depth(Side.BUY, levels=2) == [(101, 5, 1), (100, 5, 1)]


def test_t05_lower_ask_takes_precedence():
    book = OrderBook()
    book.add_order(limit_sell("S1", price=105, quantity=5))
    book.add_order(limit_sell("S2", price=103, quantity=5))
    assert book.best_ask() == 103
    assert book.depth(Side.SELL, levels=2) == [(103, 5, 1), (105, 5, 1)]


def test_t06_earlier_order_gets_queue_priority():
    book = OrderBook()
    book.add_order(limit_buy("B1", price=100, quantity=5, agent_id="mm1"))
    book.add_order(limit_buy("B2", price=100, quantity=5, agent_id="mm2"))
    assert book.queue_position("B1") == 0
    assert book.queue_position("B2") == 1


def test_t07_later_order_cannot_jump_queue():
    book = OrderBook()
    book.add_order(limit_buy("B1", price=100, quantity=5, agent_id="mm1"))
    book.add_order(limit_buy("B2", price=100, quantity=5, agent_id="mm2"))
    book.add_order(limit_buy("B3", price=100, quantity=5, agent_id="mm3"))

    book.remove_order("B2")
    assert book.queue_position("B1") == 0
    assert book.queue_position("B2") is None
    assert book.queue_position("B3") == 1
