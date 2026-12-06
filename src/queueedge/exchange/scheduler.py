from __future__ import annotations

import heapq
from collections.abc import Callable

from queueedge.exchange.types import Event, EventType


class EventScheduler:
    """Discrete-event priority queue ordered strictly by (timestamp_ns, sequence)."""

    def __init__(self, initial_time_ns: int = 0) -> None:
        if initial_time_ns < 0:
            raise ValueError("initial_time_ns must be non-negative")
        self._current_time_ns: int = initial_time_ns
        self._next_sequence: int = 0
        self._heap: list[tuple[int, int, Event]] = []

    @property
    def current_time_ns(self) -> int:
        return self._current_time_ns

    def schedule_new(
        self,
        timestamp_ns: int,
        event_type: EventType,
        payload: object,
    ) -> Event:
        """Create a new Event with a monotonically assigned sequence number and enqueue it."""
        if timestamp_ns < self._current_time_ns:
            raise ValueError(
                f"Cannot schedule event in the past: {timestamp_ns} < {self._current_time_ns}"
            )
        seq = self._next_sequence
        self._next_sequence += 1
        event = Event(
            timestamp_ns=timestamp_ns,
            sequence=seq,
            event_type=event_type,
            payload=payload,
        )
        heapq.heappush(self._heap, (event.timestamp_ns, event.sequence, event))
        return event

    def schedule(self, event: Event) -> None:
        """Insert a pre-constructed Event into the future event queue."""
        if event.timestamp_ns < self._current_time_ns:
            raise ValueError(
                f"Cannot schedule event in the past: {event.timestamp_ns} < {self._current_time_ns}"
            )
        if event.sequence >= self._next_sequence:
            self._next_sequence = event.sequence + 1
        heapq.heappush(self._heap, (event.timestamp_ns, event.sequence, event))

    def pop_next(self) -> Event:
        """Consume and return the earliest scheduled event, advancing current_time_ns."""
        if not self._heap:
            raise IndexError("pop_next from an empty EventScheduler")
        timestamp_ns, _, event = heapq.heappop(self._heap)
        if timestamp_ns < self._current_time_ns:
            raise RuntimeError(
                f"Clock monotonicity violation: {timestamp_ns} < {self._current_time_ns}"
            )
        self._current_time_ns = timestamp_ns
        return event

    def peek_next(self) -> Event | None:
        """Inspect the earliest event without consuming it."""
        if not self._heap:
            return None
        return self._heap[0][2]

    def run_until(
        self,
        timestamp_ns: int,
        handler: Callable[[Event], None] | None = None,
    ) -> list[Event]:
        """Process all events with event.timestamp_ns <= timestamp_ns."""
        if timestamp_ns < self._current_time_ns:
            raise ValueError(
                f"Target timestamp {timestamp_ns} is earlier than current time {self._current_time_ns}"
            )
        processed: list[Event] = []
        while self._heap and self._heap[0][0] <= timestamp_ns:
            event = self.pop_next()
            if handler is not None:
                handler(event)
            processed.append(event)
        self._current_time_ns = timestamp_ns
        return processed

    def __len__(self) -> int:
        return len(self._heap)
