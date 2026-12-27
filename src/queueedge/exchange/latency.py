from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class LatencyDistribution(Protocol):
    """Protocol for single-draw integer nanosecond delay generators."""

    def sample(self, rng: np.random.Generator) -> int:
        ...


@dataclass(frozen=True)
class FixedLatency:
    """Deterministic constant latency in integer nanoseconds."""

    delay_ns: int

    def __post_init__(self) -> None:
        if self.delay_ns < 0:
            raise ValueError("delay_ns must be non-negative")

    def sample(self, rng: np.random.Generator) -> int:
        return self.delay_ns


@dataclass(frozen=True)
class LognormalLatency:
    """Base deterministic floor plus lognormal jitter in integer nanoseconds."""

    base_ns: int
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if self.base_ns < 0 or self.sigma < 0:
            raise ValueError("base_ns and sigma must be non-negative")

    def sample(self, rng: np.random.Generator) -> int:
        jitter = round(float(rng.lognormal(mean=self.mu, sigma=self.sigma)))
        return self.base_ns + max(0, jitter)


@dataclass(frozen=True)
class AgentLatencyProfile:
    """Outbound and inbound latency distributions for a specific agent."""

    outbound: LatencyDistribution
    inbound: LatencyDistribution


class LatencyModel:
    """Manages independent seeded RNG streams per agent and direction."""

    def __init__(
        self,
        seed: int = 42,
        default_outbound: LatencyDistribution = FixedLatency(100),
        default_inbound: LatencyDistribution = FixedLatency(100),
        exchange_processing: LatencyDistribution = FixedLatency(0),
    ) -> None:
        self._root_seed = seed
        self._default_profile = AgentLatencyProfile(
            outbound=default_outbound,
            inbound=default_inbound,
        )
        self._exchange_processing = exchange_processing
        self._agent_profiles: dict[str, AgentLatencyProfile] = {}
        self._streams: dict[tuple[str, str], np.random.Generator] = {}

    def register_agent(
        self,
        agent_id: str,
        outbound: LatencyDistribution,
        inbound: LatencyDistribution,
    ) -> None:
        self._agent_profiles[agent_id] = AgentLatencyProfile(
            outbound=outbound,
            inbound=inbound,
        )

    def sample_outbound(self, agent_id: str, message_type: str) -> int:
        profile = self._agent_profiles.get(agent_id, self._default_profile)
        rng = self._get_stream(agent_id, "outbound")
        return profile.outbound.sample(rng)

    def sample_inbound(self, agent_id: str, report_type: str) -> int:
        profile = self._agent_profiles.get(agent_id, self._default_profile)
        rng = self._get_stream(agent_id, "inbound")
        return profile.inbound.sample(rng)

    def sample_exchange_processing(self) -> int:
        rng = self._get_stream("__exchange__", "processing")
        return self._exchange_processing.sample(rng)

    def _get_stream(self, entity_id: str, channel: str) -> np.random.Generator:
        key = (entity_id, channel)
        if key not in self._streams:
            ss = np.random.SeedSequence(
                [self._root_seed, __import__("zlib").crc32(entity_id.encode()), __import__("zlib").crc32(channel.encode())]
            )
            self._streams[key] = np.random.default_rng(ss)
        return self._streams[key]
