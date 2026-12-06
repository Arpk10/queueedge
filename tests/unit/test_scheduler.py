import pytest

from queueedge.exchange.scheduler import EventScheduler
from queueedge.exchange.types import Event, EventType


def test_t18_same_timestamp_events_are_deterministic():
    scheduler = EventScheduler()
    e1 = scheduler.schedule_new(100, EventType.ORDER_ARRIVAL, "first")
    e2 = scheduler.schedule_new(100, EventType.ORDER_ARRIVAL, "second")
    e3 = scheduler.schedule_new(100, EventType.CANCEL_ARRIVAL, "third")

    popped = [scheduler.pop_next().payload for _ in range(3)]
    assert popped == ["first", "second", "third"]
    assert (e1.sequence, e2.sequence, e3.sequence) == (0, 1, 2)


def test_t26_scheduler_rejects_events_in_the_past():
    scheduler = EventScheduler(initial_time_ns=500)
    with pytest.raises(ValueError, match="past"):
        scheduler.schedule_new(499, EventType.ORDER_ARRIVAL, "late")

    scheduler.schedule_new(600, EventType.ORDER_ARRIVAL, "ok")
    scheduler.run_until(600)
    assert scheduler.current_time_ns == 600

    with pytest.raises(ValueError, match="past"):
        scheduler.schedule(
            Event(timestamp_ns=550, sequence=99, event_type=EventType.MARKET_DATA, payload=None)
        )


def test_scheduler_run_until_advances_clock_and_preserves_future_events():
    scheduler = EventScheduler()
    scheduler.schedule_new(100, EventType.ORDER_ARRIVAL, "a")
    scheduler.schedule_new(250, EventType.ORDER_ARRIVAL, "b")
    scheduler.schedule_new(400, EventType.ORDER_ARRIVAL, "c")

    processed = scheduler.run_until(250)
    assert [e.payload for e in processed] == ["a", "b"]
    assert scheduler.current_time_ns == 250
    assert len(scheduler) == 1
    peeked = scheduler.peek_next()
    assert peeked is not None and peeked.payload == "c"
