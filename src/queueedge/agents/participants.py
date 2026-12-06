from __future__ import annotations

import numpy as np

from queueedge.agents.base import BaseAgent
from queueedge.exchange.exchange import Exchange, ExecutionReport, MarketData
from queueedge.exchange.types import OrderStatus, Side


class FundamentalProcess:
    """Exogenous jump-diffusion latent value process V_t on integer tick grid."""

    def __init__(
        self,
        initial_ticks: int = 10_000,
        jump_rate_per_ns: float = 1.5e-4,
        jump_std_ticks: float = 2.5,
        seed: int = 101,
    ) -> None:
        self.value_ticks: float = float(initial_ticks)
        self.jump_rate_per_ns = jump_rate_per_ns
        self.jump_std_ticks = jump_std_ticks
        self._rng = np.random.default_rng(seed)

    def schedule_jumps(
        self,
        exchange: Exchange,
        until_ns: int,
        on_jump: list,
    ) -> None:
        t = exchange.current_time_ns
        while t < until_ns and self.jump_rate_per_ns > 0:
            dt = round(float(self._rng.exponential(1.0 / self.jump_rate_per_ns)))
            t += max(1, dt)
            if t > until_ns:
                break
            shock = float(self._rng.normal(0.0, self.jump_std_ticks))
            if abs(shock) < 0.75:
                shock = 1.25 if shock >= 0 else -1.25

            def _make_cb(delta: float):
                def _cb(ts: int) -> None:
                    self.value_ticks += delta
                    for fn in on_jump:
                        fn(ts, self.value_ticks)

                return _cb

            exchange.schedule_timer(t, _make_cb(shock))


class NoiseTrader(BaseAgent):
    """Poisson liquidity taker/provider unaware of fundamental jumps."""

    def __init__(
        self,
        agent_id: str,
        exchange: Exchange,
        fundamental: FundamentalProcess,
        arrival_rate_per_ns: float = 2.5e-3,
        market_order_prob: float = 0.70,
        seed: int = 202,
    ) -> None:
        super().__init__(agent_id, exchange)
        self.fundamental = fundamental
        self.arrival_rate = arrival_rate_per_ns
        self.market_order_prob = market_order_prob
        self._rng = np.random.default_rng(seed)

    def schedule_arrivals(self, until_ns: int) -> None:
        t = self.exchange.current_time_ns
        while t < until_ns and self.arrival_rate > 0:
            dt = round(float(self._rng.exponential(1.0 / self.arrival_rate)))
            t += max(1, dt)
            if t > until_ns:
                break
            self.exchange.schedule_timer(t, self._act)

    def _act(self, ts: int) -> None:
        side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
        qty = int(self._rng.integers(1, 4))
        if self._rng.random() < self.market_order_prob:
            self.send_market(side, qty)
        else:
            ref = (
                self.last_market_data.mid_ticks
                if self.last_market_data and self.last_market_data.mid_ticks is not None
                else self.fundamental.value_ticks
            )
            # Post at or outside current spread (1 to 3 ticks away) so noise doesn't collapse MM spread
            offset = int(self._rng.integers(1, 4))
            px = round(ref - offset) if side == Side.BUY else round(ref + offset)
            self.send_limit(side, max(1, px), qty)


class InformedTaker(BaseAgent):
    """Latency-sensitive arbitrageur sniping stale quotes when V_t crosses perceived BBO."""

    def __init__(
        self,
        agent_id: str,
        exchange: Exchange,
        edge_threshold_ticks: float = 0.75,
        sweep_quantity: int = 5,
    ) -> None:
        super().__init__(agent_id, exchange)
        self.edge_threshold = edge_threshold_ticks
        self.sweep_quantity = sweep_quantity
        self._latest_value: float | None = None

    def on_fundamental_jump(self, ts: int, new_value: float) -> None:
        self._latest_value = new_value
        self._evaluate_snipe()

    def on_market_data(self, md: MarketData, receipt_ns: int) -> None:
        self._evaluate_snipe()

    def _evaluate_snipe(self) -> None:
        if self._latest_value is None or self.last_market_data is None:
            return
        md = self.last_market_data
        if md.best_ask is not None and self._latest_value - md.best_ask >= self.edge_threshold:
            self.send_limit(Side.BUY, md.best_ask, self.sweep_quantity)
        elif md.best_bid is not None and md.best_bid - self._latest_value >= self.edge_threshold:
            self.send_limit(Side.SELL, md.best_bid, self.sweep_quantity)


class PassiveMarketMaker(BaseAgent):
    """Causal two-sided quoter reacting strictly to delayed public MarketData and fills."""

    def __init__(
        self,
        agent_id: str,
        exchange: Exchange,
        fair_value_ticks: float,
        half_spread_ticks: int = 2,
        quote_size: int = 5,
        inventory_skew: float = 0.15,
    ) -> None:
        super().__init__(agent_id, exchange)
        self.fair_value = fair_value_ticks
        self.half_spread = half_spread_ticks
        self.quote_size = quote_size
        self.inventory_skew = inventory_skew
        self._active_bid_id: str | None = None
        self._active_ask_id: str | None = None
        self._quoted_bid_px: int | None = None
        self._quoted_ask_px: int | None = None
        self._last_state_ns: int = 0
        self._active_quote_ns: int = 0

    def seed_initial_quotes(self) -> None:
        self._requote()

    def on_market_data(self, md: MarketData, receipt_ns: int) -> None:
        self._accumulate_uptime(receipt_ns)
        if md.mid_ticks is not None:
            self.fair_value = md.mid_ticks
        self._requote()

    def on_execution_report(self, report: ExecutionReport, receipt_ns: int) -> None:
        self._accumulate_uptime(receipt_ns)
        if report.order_id == self._active_bid_id and report.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        ):
            self._active_bid_id = None
            self._quoted_bid_px = None
        if report.order_id == self._active_ask_id and report.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        ):
            self._active_ask_id = None
            self._quoted_ask_px = None

        # Update perceived fair value slightly on adverse fill before requoting
        if report.last_fill_price is not None and report.last_fill_quantity > 0:
            self.fair_value = 0.5 * self.fair_value + 0.5 * float(report.last_fill_price)

        if report.report_type in ("fill", "partial_fill", "cancel_ack", "ack"):
            self._requote()

    def quoting_uptime(self, horizon_ns: int) -> float:
        self._accumulate_uptime(horizon_ns)
        return self._active_quote_ns / max(1, horizon_ns)

    def _accumulate_uptime(self, current_ns: int) -> None:
        dt = max(0, current_ns - self._last_state_ns)
        if self._active_bid_id is not None or self._active_ask_id is not None:
            self._active_quote_ns += dt
        self._last_state_ns = current_ns

    def _target_quotes(self) -> tuple[int, int]:
        skewed_mid = self.fair_value - self.inventory_skew * self.inventory
        bid_px = max(1, round(skewed_mid - self.half_spread))
        ask_px = max(bid_px + 1, round(skewed_mid + self.half_spread))
        return bid_px, ask_px

    def _requote(self) -> None:
        target_bid, target_ask = self._target_quotes()

        if self._active_bid_id is not None and self._quoted_bid_px != target_bid:
            self.send_cancel(self._active_bid_id)
        elif self._active_bid_id is None:
            self._active_bid_id = self.send_limit(Side.BUY, target_bid, self.quote_size)
            self._quoted_bid_px = target_bid

        if self._active_ask_id is not None and self._quoted_ask_px != target_ask:
            self.send_cancel(self._active_ask_id)
        elif self._active_ask_id is None:
            self._active_ask_id = self.send_limit(Side.SELL, target_ask, self.quote_size)
            self._quoted_ask_px = target_ask
