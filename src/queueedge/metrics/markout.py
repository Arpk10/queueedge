from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

from queueedge.agents.base import BaseAgent
from queueedge.exchange.exchange import Exchange
from queueedge.exchange.types import Side


@dataclass(frozen=True)
class FillMarkout:
    execution_id: int
    timestamp_ns: int
    side: Side
    price_ticks: int
    quantity: int
    mid_at_fill: float
    half_spread_captured: float
    markouts: dict[int, float]
    adverse_selection: dict[int, float]


def mid_at_or_before(mid_history: list[tuple[int, float]], target_ns: int) -> float | None:
    if not mid_history:
        return None
    times = [t for t, _ in mid_history]
    idx = bisect.bisect_right(times, target_ns) - 1
    if idx < 0:
        return mid_history[0][1]
    return mid_history[idx][1]


def compute_agent_fill_markouts(
    exchange: Exchange,
    agent: BaseAgent,
    horizons_ns: tuple[int, ...] = (0, 100, 500, 2_000, 10_000),
) -> list[FillMarkout]:
    """Decompose every passive/active fill of `agent` into half-spread + adverse selection."""
    mid_hist = exchange.mid_history
    results: list[FillMarkout] = []

    for ex in exchange.get_trade_history():
        is_buy = ex.buy_order_id in agent.orders
        is_sell = ex.sell_order_id in agent.orders
        if not (is_buy or is_sell):
            continue

        side = Side.BUY if is_buy else Side.SELL
        sign = 1.0 if side == Side.BUY else -1.0
        m0 = mid_at_or_before(mid_hist, ex.timestamp_ns)
        if m0 is None:
            m0 = float(ex.price_ticks)

        half_spread = sign * (m0 - ex.price_ticks)
        markouts: dict[int, float] = {}
        adv_sel: dict[int, float] = {}

        for h in horizons_ns:
            mh = mid_at_or_before(mid_hist, ex.timestamp_ns + h)
            if mh is None:
                mh = m0
            markouts[h] = sign * (mh - ex.price_ticks)
            adv_sel[h] = sign * (m0 - mh)

        results.append(
            FillMarkout(
                execution_id=ex.execution_id,
                timestamp_ns=ex.timestamp_ns,
                side=side,
                price_ticks=ex.price_ticks,
                quantity=ex.quantity,
                mid_at_fill=m0,
                half_spread_captured=half_spread,
                markouts=markouts,
                adverse_selection=adv_sel,
            )
        )
    return results


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via non-parametric percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, low, high
