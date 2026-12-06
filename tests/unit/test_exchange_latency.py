from queueedge.exchange.exchange import Exchange
from queueedge.exchange.latency import FixedLatency, LatencyModel, LognormalLatency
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


def test_t19_identical_seeds_reproduce_identical_runs():
    def run_sim(seed: int):
        lat = LatencyModel(
            seed=seed,
            default_outbound=LognormalLatency(base_ns=50, mu=3.0, sigma=0.8),
            default_inbound=LognormalLatency(base_ns=50, mu=3.0, sigma=0.8),
        )
        ex = Exchange(latency_model=lat)
        for i in range(10):
            ex.submit_order("mm1", limit_buy(f"B{i}", price=100 + (i % 3), quantity=5, agent_id="mm1"))
            ex.submit_order("mm2", limit_sell(f"S{i}", price=101 + (i % 3), quantity=5, agent_id="mm2"))
        ex.run(until_ns=10_000)
        return ex.get_trade_history(), ex.get_agent_reports("mm1"), ex.get_agent_reports("mm2")

    trades_1, rep1_a, rep2_a = run_sim(seed=12345)
    trades_2, rep1_b, rep2_b = run_sim(seed=12345)

    assert trades_1 == trades_2
    assert rep1_a == rep1_b
    assert rep2_a == rep2_b


def test_t27_inbound_latency_delays_agent_notification():
    lat = LatencyModel(
        default_outbound=FixedLatency(100),
        default_inbound=FixedLatency(250),
    )
    ex = Exchange(latency_model=lat)
    ex.submit_order("mm1", limit_buy("B1", price=100, quantity=5, agent_id="mm1"))

    ex.run(until_ns=150)
    assert ex.order_book.best_bid() == 100
    assert ex.get_agent_reports("mm1") == []

    ex.run(until_ns=350)
    reports = ex.get_agent_reports("mm1")
    assert len(reports) == 1
    receipt_ns, report = reports[0]
    assert receipt_ns == 350
    assert report.exchange_time_ns == 100
    assert report.report_type == "ack"


def test_t28_outbound_latency_changes_exchange_arrival_order_and_cancel_race():
    lat = LatencyModel()
    lat.register_agent("slow_mm", outbound=FixedLatency(300), inbound=FixedLatency(50))
    lat.register_agent("fast_taker", outbound=FixedLatency(50), inbound=FixedLatency(50))
    ex = Exchange(latency_model=lat)

    ex.submit_order("slow_mm", limit_buy("B1", price=100, quantity=5, agent_id="slow_mm"))
    ex.run(until_ns=400)
    assert ex.order_book.best_bid() == 100

    ex.submit_cancel("slow_mm", "B1")
    ex.submit_order("fast_taker", limit_sell("S1", price=100, quantity=5, agent_id="fast_taker"))

    ex.run(until_ns=1_000)

    trades = ex.get_trade_history()
    assert len(trades) == 1
    assert trades[0].timestamp_ns == 450
    assert ex.get_order_status("B1") == OrderStatus.FILLED

    mm_reports = [r.report_type for _, r in ex.get_agent_reports("slow_mm")]
    assert mm_reports == ["ack", "fill", "cancel_reject"]
