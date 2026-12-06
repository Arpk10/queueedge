from queueedge.exchange.matching import MatchingEngine
from queueedge.exchange.types import Order, OrderStatus, OrderType, Side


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


def market_buy(order_id: str, quantity: int, agent_id: str = "taker", ts: int = 0) -> Order:
    return Order(
        order_id=order_id,
        agent_id=agent_id,
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=quantity,
        timestamp_ns=ts,
        price_ticks=None,
    )


def market_sell(order_id: str, quantity: int, agent_id: str = "taker", ts: int = 0) -> Order:
    return Order(
        order_id=order_id,
        agent_id=agent_id,
        side=Side.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
        timestamp_ns=ts,
        price_ticks=None,
    )


def test_t08_market_buy_executes_against_best_ask():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=102, quantity=5, agent_id="mm1"), 100)
    engine.process_order(limit_sell("S2", price=101, quantity=5, agent_id="mm2"), 110)

    outcome = engine.process_order(market_buy("B1", quantity=3, agent_id="taker"), 120)
    assert outcome.status == OrderStatus.FILLED
    assert len(outcome.executions) == 1
    assert outcome.executions[0].sell_order_id == "S2"
    assert outcome.executions[0].price_ticks == 101
    assert outcome.executions[0].quantity == 3


def test_t09_market_sell_executes_against_best_bid():
    engine = MatchingEngine()
    engine.process_order(limit_buy("B1", price=99, quantity=5, agent_id="mm1"), 100)
    engine.process_order(limit_buy("B2", price=100, quantity=5, agent_id="mm2"), 110)

    outcome = engine.process_order(market_sell("S1", quantity=4, agent_id="taker"), 120)
    assert outcome.status == OrderStatus.FILLED
    assert outcome.executions[0].buy_order_id == "B2"
    assert outcome.executions[0].price_ticks == 100
    assert outcome.executions[0].quantity == 4


def test_t10_partial_fill_preserves_remaining_quantity_and_queue_priority():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=101, quantity=10, agent_id="mm1"), 100)
    engine.process_order(limit_sell("S2", price=101, quantity=10, agent_id="mm2"), 105)

    engine.process_order(market_buy("B1", quantity=4, agent_id="taker"), 120)

    resting_s1 = engine.order_book.get_order("S1")
    assert resting_s1 is not None
    assert resting_s1.remaining_quantity == 6
    assert resting_s1.status == OrderStatus.PARTIALLY_FILLED
    assert engine.order_book.queue_position("S1") == 0
    assert engine.order_book.queue_position("S2") == 1


def test_t11_full_fill_removes_order():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=101, quantity=5, agent_id="mm1"), 100)
    engine.process_order(market_buy("B1", quantity=5, agent_id="taker"), 110)

    assert engine.order_book.get_order("S1") is None
    assert engine.get_order_status("S1") == OrderStatus.FILLED
    assert engine.get_order_remaining("S1") == 0


def test_t12_market_order_remainder_is_cancelled():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=101, quantity=3, agent_id="mm1"), 100)
    outcome = engine.process_order(market_buy("B1", quantity=10, agent_id="taker"), 110)

    assert engine.order_book.get_order("S1") is None
    assert outcome.filled_quantity == 3
    assert outcome.remaining_quantity == 0
    assert outcome.status == OrderStatus.CANCELLED


def test_t13_limit_order_remainder_rests_and_crosses_at_resting_price():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=100, quantity=4, agent_id="mm1"), 100)

    outcome = engine.process_order(limit_buy("B1", price=102, quantity=9, agent_id="taker"), 110)
    assert outcome.filled_quantity == 4
    assert outcome.remaining_quantity == 5
    assert outcome.status == OrderStatus.PARTIALLY_FILLED
    assert outcome.executions[0].price_ticks == 100
    assert engine.order_book.best_bid() == 102
    assert engine.order_book.best_ask() is None


def test_t14_valid_cancellation_removes_resting_order():
    engine = MatchingEngine()
    engine.process_order(limit_buy("B1", price=100, quantity=5, agent_id="mm1"), 100)

    assert engine.process_cancel("B1", 150) is True
    assert engine.order_book.get_order("B1") is None
    assert engine.get_order_status("B1") == OrderStatus.CANCELLED
    assert engine.get_order_remaining("B1") == 0


def test_t15_unknown_cancellation_is_rejected():
    engine = MatchingEngine()
    assert engine.process_cancel("NON_EXISTENT", 150) is False


def test_t16_cancellation_after_fill_cannot_reverse_execution():
    engine = MatchingEngine()
    engine.process_order(limit_buy("B1", price=100, quantity=5, agent_id="mm1"), 100)
    engine.process_order(market_sell("S1", quantity=5, agent_id="taker"), 120)

    assert engine.process_cancel("B1", 150) is False
    assert engine.get_order_status("B1") == OrderStatus.FILLED
    assert len(engine.executions) == 1


def test_t17_cancellation_after_partial_fill_removes_remainder():
    engine = MatchingEngine()
    engine.process_order(limit_buy("B1", price=100, quantity=10, agent_id="mm1"), 100)
    engine.process_order(market_sell("S1", quantity=4, agent_id="taker"), 120)

    assert engine.process_cancel("B1", 150) is True
    assert engine.order_book.get_order("B1") is None
    assert engine.get_order_status("B1") == OrderStatus.CANCELLED
    assert engine.get_order_remaining("B1") == 0
    outcome = engine.get_outcome("B1")
    assert outcome is not None and outcome.filled_quantity == 4


def test_t20_self_trade_prevention_cancels_aggressor_and_preserves_resting():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=100, quantity=5, agent_id="mm1"), 100)
    engine.process_order(limit_sell("S2", price=100, quantity=5, agent_id="mm2"), 105)

    outcome = engine.process_order(limit_buy("B1", price=100, quantity=7, agent_id="mm1"), 120)

    assert outcome.status == OrderStatus.CANCELLED
    assert outcome.filled_quantity == 0
    assert outcome.remaining_quantity == 0
    assert len(outcome.prevented_self_trades) == 1
    assert outcome.prevented_self_trades[0].resting_order_id == "S1"
    assert engine.order_book.queue_position("S1") == 0
    assert engine.order_book.total_quantity(Side.SELL, 100) == 10


def test_t21_invalid_price_is_rejected():
    engine = MatchingEngine()
    bad_price_zero = engine.process_order(limit_buy("B_ZERO", price=0, quantity=5), 100)
    bad_price_neg = engine.process_order(limit_buy("B_NEG", price=-10, quantity=5), 101)
    assert bad_price_zero.status == OrderStatus.REJECTED
    assert bad_price_neg.status == OrderStatus.REJECTED
    assert engine.order_book.best_bid() is None


def test_t22_invalid_quantity_is_rejected():
    engine = MatchingEngine()
    bad_qty_zero = engine.process_order(limit_buy("B_Q0", price=100, quantity=0), 102)
    bad_qty_neg = engine.process_order(limit_buy("B_QNEG", price=100, quantity=-3), 103)
    assert bad_qty_zero.status == OrderStatus.REJECTED
    assert bad_qty_neg.status == OrderStatus.REJECTED
    assert engine.order_book.best_bid() is None


def test_t23_exchange_never_creates_negative_remaining_quantity():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=100, quantity=5, agent_id="mm1"), 100)
    engine.process_order(limit_buy("B1", price=101, quantity=12, agent_id="taker"), 110)

    resting_b1 = engine.order_book.get_order("B1")
    assert resting_b1 is not None
    assert resting_b1.remaining_quantity == 7
    for bo in engine.order_book.all_orders():
        assert bo.remaining_quantity > 0


def test_t24_no_crossed_resting_book_after_processing():
    engine = MatchingEngine()
    engine.process_order(limit_sell("S1", price=100, quantity=5, agent_id="mm1"), 100)
    engine.process_order(limit_sell("S2", price=101, quantity=5, agent_id="mm2"), 105)
    engine.process_order(limit_buy("B1", price=101, quantity=12, agent_id="taker"), 110)

    assert engine.order_book.best_ask() is None
    assert engine.order_book.best_bid() == 101


def test_t25_order_ids_cannot_be_reused():
    engine = MatchingEngine()
    first = engine.process_order(limit_buy("B1", price=100, quantity=5, agent_id="mm1"), 100)
    assert first.status == OrderStatus.RESTING

    dup_live = engine.process_order(limit_buy("B1", price=99, quantity=5, agent_id="mm1"), 110)
    assert dup_live.status == OrderStatus.REJECTED

    engine.process_cancel("B1", 120)
    dup_after_cancel = engine.process_order(limit_buy("B1", price=99, quantity=5, agent_id="mm1"), 130)
    assert dup_after_cancel.status == OrderStatus.REJECTED
