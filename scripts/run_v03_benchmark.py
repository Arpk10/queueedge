from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from queueedge.agents.participants import (
    FundamentalProcess,
    InformedTaker,
    NoiseTrader,
    PassiveMarketMaker,
)
from queueedge.exchange.exchange import Exchange
from queueedge.exchange.latency import (
    FixedLatency,
    LatencyDistribution,
    LatencyModel,
    LognormalLatency,
)
from queueedge.metrics.markout import (
    bootstrap_mean_ci,
    compute_agent_fill_markouts,
)


def run_single_mm_episode(
    seed: int,
    mm_latency: LatencyDistribution,
    inf_latency_ns: int = 50,
    horizon_ns: int = 200_000,
    horizons_markout: tuple[int, ...] = (0, 100, 500, 2_000, 10_000),
) -> dict:
    lat = LatencyModel(
        seed=seed,
        default_outbound=FixedLatency(100),
        default_inbound=FixedLatency(100),
    )
    lat.register_agent("mm", outbound=mm_latency, inbound=mm_latency)
    lat.register_agent(
        "inf",
        outbound=FixedLatency(inf_latency_ns),
        inbound=FixedLatency(inf_latency_ns),
    )
    lat.register_agent("noise", outbound=FixedLatency(150), inbound=FixedLatency(150))

    ex = Exchange(latency_model=lat)
    fund = FundamentalProcess(
        initial_ticks=10_000,
        jump_rate_per_ns=2.5e-4,
        jump_std_ticks=2.5,
        seed=seed + 10_000,
    )
    mm = PassiveMarketMaker(
        "mm",
        ex,
        fair_value_ticks=10_000.0,
        half_spread_ticks=1,
        quote_size=5,
        inventory_skew=0.12,
    )
    inf = InformedTaker("inf", ex, edge_threshold_ticks=0.75, sweep_quantity=5)
    noise = NoiseTrader(
        "noise",
        ex,
        fundamental=fund,
        arrival_rate_per_ns=8e-4,
        market_order_prob=0.55,
        seed=seed + 20_000,
    )

    fund.schedule_jumps(
        ex,
        until_ns=horizon_ns,
        on_jump=[mm.on_fundamental_jump, inf.on_fundamental_jump],
    )
    noise.schedule_arrivals(until_ns=horizon_ns)
    mm.seed_initial_quotes()

    ex.run(until_ns=horizon_ns)

    final_mid = ex.mid_history[-1][1] if ex.mid_history else fund.value_ticks
    mtm_pnl = float(mm.cash_ticks) + float(mm.inventory) * final_mid

    fills = compute_agent_fill_markouts(ex, mm, horizons_ns=horizons_markout)
    n_fills = len(fills)
    total_vol = sum(f.quantity for f in fills)
    avg_half_spread = float(np.mean([f.half_spread_captured for f in fills])) if fills else 0.0
    avg_adv_2us = float(np.mean([f.adverse_selection[2_000] for f in fills])) if fills else 0.0
    avg_mk_2us = float(np.mean([f.markouts[2_000] for f in fills])) if fills else 0.0

    total_cancels = mm.cancel_acks + mm.cancel_rejects
    crwr = float(mm.cancel_acks / total_cancels) if total_cancels > 0 else 1.0

    return {
        "seed": seed,
        "mtm_pnl_ticks": mtm_pnl,
        "final_inventory": mm.inventory,
        "n_fills": n_fills,
        "total_volume": total_vol,
        "half_spread_ticks": avg_half_spread,
        "adverse_sel_2us_ticks": avg_adv_2us,
        "markout_2us_ticks": avg_mk_2us,
        "cancel_acks": mm.cancel_acks,
        "cancel_rejects": mm.cancel_rejects,
        "crwr": crwr,
    }


def run_queue_competition_episode(
    seed: int,
    fast_ns: int = 50,
    slow_ns: int = 250,
    horizon_ns: int = 200_000,
) -> dict:
    lat = LatencyModel(
        seed=seed,
        default_outbound=FixedLatency(100),
        default_inbound=FixedLatency(100),
    )
    lat.register_agent("mm_fast", outbound=FixedLatency(fast_ns), inbound=FixedLatency(fast_ns))
    lat.register_agent("mm_slow", outbound=FixedLatency(slow_ns), inbound=FixedLatency(slow_ns))
    lat.register_agent("inf", outbound=FixedLatency(50), inbound=FixedLatency(50))
    lat.register_agent("noise", outbound=FixedLatency(150), inbound=FixedLatency(150))

    ex = Exchange(latency_model=lat)
    fund = FundamentalProcess(
        initial_ticks=10_000,
        jump_rate_per_ns=2.5e-4,
        jump_std_ticks=2.5,
        seed=seed + 10_000,
    )
    mm_fast = PassiveMarketMaker("mm_fast", ex, fair_value_ticks=10_000.0, half_spread_ticks=1, quote_size=5)
    mm_slow = PassiveMarketMaker("mm_slow", ex, fair_value_ticks=10_000.0, half_spread_ticks=1, quote_size=5)
    inf = InformedTaker("inf", ex, edge_threshold_ticks=0.75, sweep_quantity=5)
    noise = NoiseTrader("noise", ex, fundamental=fund, arrival_rate_per_ns=8e-4, seed=seed + 20_000)

    fund.schedule_jumps(
        ex,
        until_ns=horizon_ns,
        on_jump=[mm_fast.on_fundamental_jump, mm_slow.on_fundamental_jump, inf.on_fundamental_jump],
    )
    noise.schedule_arrivals(until_ns=horizon_ns)
    mm_fast.seed_initial_quotes()
    mm_slow.seed_initial_quotes()

    ex.run(until_ns=horizon_ns)
    final_mid = ex.mid_history[-1][1] if ex.mid_history else fund.value_ticks

    fast_fills = compute_agent_fill_markouts(ex, mm_fast, horizons_ns=(2_000,))
    slow_fills = compute_agent_fill_markouts(ex, mm_slow, horizons_ns=(2_000,))

    return {
        "seed": seed,
        "fast_pnl": float(mm_fast.cash_ticks) + float(mm_fast.inventory) * final_mid,
        "slow_pnl": float(mm_slow.cash_ticks) + float(mm_slow.inventory) * final_mid,
        "fast_adv_sel": float(np.mean([f.adverse_selection[2_000] for f in fast_fills])) if fast_fills else 0.0,
        "slow_adv_sel": float(np.mean([f.adverse_selection[2_000] for f in slow_fills])) if slow_fills else 0.0,
        "fast_crwr": mm_fast.cancel_acks / max(1, mm_fast.cancel_acks + mm_fast.cancel_rejects),
        "slow_crwr": mm_slow.cancel_acks / max(1, mm_slow.cancel_acks + mm_slow.cancel_rejects),
    }


def main() -> None:
    seeds = list(range(1, 31))  # 30 paired Common Random Number seeds
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Experiment 1: Latency Sweep
    latencies_ns = [50, 100, 250, 500, 1_000, 2_500]
    exp1_rows = []
    for d_ns in latencies_ns:
        ep_metrics = [
            run_single_mm_episode(seed=s, mm_latency=FixedLatency(d_ns))
            for s in seeds
        ]
        df_ep = pd.DataFrame(ep_metrics)
        mean_pnl, ci_lo, ci_hi = bootstrap_mean_ci(df_ep["mtm_pnl_ticks"].to_numpy())
        exp1_rows.append(
            {
                "mm_latency_ns": d_ns,
                "mean_pnl": round(mean_pnl, 2),
                "pnl_ci95_low": round(ci_lo, 2),
                "pnl_ci95_high": round(ci_hi, 2),
                "half_spread": round(float(df_ep["half_spread_ticks"].mean()), 4),
                "adv_sel_2us": round(float(df_ep["adverse_sel_2us_ticks"].mean()), 4),
                "markout_2us": round(float(df_ep["markout_2us_ticks"].mean()), 4),
                "crwr": round(float(df_ep["crwr"].mean()), 4),
                "inv_std": round(float(df_ep["final_inventory"].std()), 2),
            }
        )

    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1.to_csv(results_dir / "v03_exp1_latency_sweep.csv", index=False)

    # Experiment 2: Equal-Median (250 ns) Lognormal Tail Jitter Sweep
    sigmas = [0.0, 0.5, 1.0, 1.5]
    exp2_rows = []
    for sigma in sigmas:
        if sigma == 0.0:
            dist: LatencyDistribution = FixedLatency(250)
            p99_ns = 250
        else:
            # Median of Lognormal(mu, sigma) is exp(mu). Keep base=50ns, median jitter=200ns -> mu=ln(200)
            mu = math.log(200.0)
            dist = LognormalLatency(base_ns=50, mu=mu, sigma=sigma)
            p99_ns = round(50 + math.exp(mu + 2.3263 * sigma))

        ep_metrics = [
            run_single_mm_episode(seed=s, mm_latency=dist)
            for s in seeds
        ]
        df_ep = pd.DataFrame(ep_metrics)
        mean_pnl, ci_lo, ci_hi = bootstrap_mean_ci(df_ep["mtm_pnl_ticks"].to_numpy())
        exp2_rows.append(
            {
                "sigma": sigma,
                "p50_ns": 250,
                "p99_ns": p99_ns,
                "mean_pnl": round(mean_pnl, 2),
                "pnl_ci95_low": round(ci_lo, 2),
                "pnl_ci95_high": round(ci_hi, 2),
                "adv_sel_2us": round(float(df_ep["adverse_sel_2us_ticks"].mean()), 4),
                "crwr": round(float(df_ep["crwr"].mean()), 4),
                "inv_std": round(float(df_ep["final_inventory"].std()), 2),
            }
        )

    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2.to_csv(results_dir / "v03_exp2_jitter_sweep.csv", index=False)

    # Experiment 3: Queue-Priority Crowding (50ns Fast MM vs 250ns Slow MM)
    exp3_metrics = [run_queue_competition_episode(seed=s) for s in seeds]
    df_exp3 = pd.DataFrame(exp3_metrics)
    df_exp3.to_csv(results_dir / "v03_exp3_queue_crowding.csv", index=False)

    print("\n=== EXPERIMENT 1: SYMMETRIC LATENCY SWEEP (R=30 PAIRED SEEDS) ===")
    print(df_exp1.to_string(index=False))

    print("\n=== EXPERIMENT 2: EQUAL-MEDIAN (250ns) TAIL JITTER SWEEP ===")
    print(df_exp2.to_string(index=False))

    print("\n=== EXPERIMENT 3: QUEUE-PRIORITY CROWDING (FAST 50ns vs SLOW 250ns) ===")
    print(
        f"Fast MM Mean PnL: {df_exp3['fast_pnl'].mean():.2f} | "
        f"AdvSel(2us): {df_exp3['fast_adv_sel'].mean():.4f} | "
        f"CRWR: {df_exp3['fast_crwr'].mean():.4f}"
    )
    print(
        f"Slow MM Mean PnL: {df_exp3['slow_pnl'].mean():.2f} | "
        f"AdvSel(2us): {df_exp3['slow_adv_sel'].mean():.4f} | "
        f"CRWR: {df_exp3['slow_crwr'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
