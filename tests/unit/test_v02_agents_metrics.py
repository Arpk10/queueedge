import pytest

from queueedge.agents.participants import (
    FundamentalProcess,
    InformedTaker,
    NoiseTrader,
    PassiveMarketMaker,
)
from queueedge.exchange.exchange import Exchange
from queueedge.exchange.latency import FixedLatency, LatencyModel
from queueedge.exchange.types import Order, OrderType, Side
from queueedge.metrics.markout import compute_agent_fill_markouts


def test_delayed_market_data_respects_inbound_latency():
    lat = LatencyModel(
        default_outbound=FixedLatency(50),
        default_inbound=FixedLatency(200),
    )
    ex = Exchange(latency_model=lat)
    fund = FundamentalProcess(initial_ticks=100, jump_rate_per_ns=0.0)
    mm = PassiveMarketMaker("mm", ex, fair_value_ticks=100.0, half_spread_ticks=1, quote_size=5)
    observer = NoiseTrader("obs", ex, fundamental=fund, arrival_rate_per_ns=0.0)

    mm.seed_initial_quotes()
    ex.run(until_ns=150)
    assert observer.last_market_data is None

    ex.run(until_ns=260)
    assert observer.last_market_data is not None
    assert observer.last_market_data.mid_ticks == 100.0


def test_slow_mm_suffers_adverse_selection_and_cancel_race_losses():
    lat = LatencyModel()
    lat.register_agent("slow_mm", outbound=FixedLatency(400), inbound=FixedLatency(250))
    lat.register_agent("fast_inf", outbound=FixedLatency(20), inbound=FixedLatency(20))
    lat.register_agent("anchor", outbound=FixedLatency(10), inbound=FixedLatency(10))

    ex = Exchange(latency_model=lat)
    # Deeper anchor ask at 106 ensures two-sided mid_ticks updates to 102.5 after 101 is sniped
    ex.submit_order(
        "anchor",
        Order("ANCHOR_S", "anchor", Side.SELL, OrderType.LIMIT, 10, 0, price_ticks=106),
    )
    mm = PassiveMarketMaker("slow_mm", ex, fair_value_ticks=100.0, half_spread_ticks=1, quote_size=5)
    inf = InformedTaker("fast_inf", ex, edge_threshold_ticks=0.5, sweep_quantity=5)

    mm.seed_initial_quotes()
    ex.run(until_ns=600)

    # At t = 600 ns, fundamental jumps to 105: fast_inf snipes 101 ask at t=620; MD arrives at slow_mm at t=870 before fill report at t=870
    inf.on_fundamental_jump(600, 105.0)
    ex.run(until_ns=1_400)

    assert mm.cancel_rejects >= 1
    assert mm.inventory == -5

    markouts = compute_agent_fill_markouts(ex, mm, horizons_ns=(0, 500))
    assert len(markouts) == 1
    fm = markouts[0]
    for h in (0, 500):
        assert fm.markouts[h] == pytest.approx(
            fm.half_spread_captured - fm.adverse_selection[h]
        )
