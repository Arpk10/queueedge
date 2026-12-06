from hypothesis import given, settings
from hypothesis import strategies as st

from queueedge.exchange.matching import MatchingEngine
from queueedge.exchange.types import Order, OrderType, Side

AGENTS = ["mm1", "mm2", "taker1", "taker2"]


@st.composite
def action_sequence(draw):
    n_actions = draw(st.integers(min_value=5, max_value=60))
    actions = []
    submitted_ids = []
    for idx in range(n_actions):
        kind = draw(st.sampled_from(["limit", "limit", "market", "cancel"]))
        if kind == "cancel" and submitted_ids:
            target_id = draw(st.sampled_from(submitted_ids))
            actions.append(("cancel", target_id, idx * 10))
        else:
            oid = f"O_{idx}"
            submitted_ids.append(oid)
            agent = draw(st.sampled_from(AGENTS))
            side = draw(st.sampled_from([Side.BUY, Side.SELL]))
            qty = draw(st.integers(min_value=1, max_value=25))
            if kind == "market":
                order = Order(
                    order_id=oid,
                    agent_id=agent,
                    side=side,
                    order_type=OrderType.MARKET,
                    quantity=qty,
                    timestamp_ns=idx * 10,
                    price_ticks=None,
                )
            else:
                price = draw(st.integers(min_value=95, max_value=105))
                order = Order(
                    order_id=oid,
                    agent_id=agent,
                    side=side,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    timestamp_ns=idx * 10,
                    price_ticks=price,
                )
            actions.append(("order", order, idx * 10))
    return actions


@settings(max_examples=200)
@given(actions=action_sequence())
def test_matching_invariants_across_random_streams(actions):
    engine = MatchingEngine()
    total_submitted_buy = 0
    total_submitted_sell = 0

    for kind, payload, ts in actions:
        if kind == "order":
            if payload.side == Side.BUY:
                total_submitted_buy += payload.quantity
            else:
                total_submitted_sell += payload.quantity
            engine.process_order(payload, ts)
        else:
            engine.process_cancel(payload, ts)

        best_bid = engine.order_book.best_bid()
        best_ask = engine.order_book.best_ask()
        if best_bid is not None and best_ask is not None:
            assert best_bid < best_ask

        for bo in engine.order_book.all_orders():
            assert 0 < bo.remaining_quantity <= bo.order.quantity

        for side in (Side.BUY, Side.SELL):
            prices, levels = engine.order_book._side_containers(side)
            for p in prices:
                seqs = [bo.arrival_sequence for bo in levels[p]]
                assert seqs == sorted(seqs)

    executed_qty = sum(e.quantity for e in engine.executions)
    assert executed_qty <= total_submitted_buy
    assert executed_qty <= total_submitted_sell
    for e in engine.executions:
        assert e.quantity > 0
        assert e.price_ticks > 0
