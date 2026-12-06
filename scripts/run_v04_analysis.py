from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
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

HORIZONS_NS = (0, 100, 250, 500, 1_000, 2_500, 5_000, 10_000)


def run_single_mm_episode(
    seed: int,
    mm_latency: LatencyDistribution,
    inf_latency_ns: int = 50,
    horizon_ns: int = 250_000,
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
    lat.register_agent("noise", outbound=FixedLatency(120), inbound=FixedLatency(120))

    ex = Exchange(latency_model=lat)
    fund = FundamentalProcess(
        initial_ticks=10_000,
        jump_rate_per_ns=1.5e-4,
        jump_std_ticks=2.5,
        seed=seed + 10_000,
    )
    mm = PassiveMarketMaker(
        "mm",
        ex,
        fair_value_ticks=10_000.0,
        half_spread_ticks=2,
        quote_size=5,
        inventory_skew=0.15,
    )
    inf = InformedTaker("inf", ex, edge_threshold_ticks=0.75, sweep_quantity=5)
    noise = NoiseTrader(
        "noise",
        ex,
        fundamental=fund,
        arrival_rate_per_ns=2.5e-3,
        market_order_prob=0.70,
        seed=seed + 20_000,
    )

    fund.schedule_jumps(
        ex,
        until_ns=horizon_ns,
        on_jump=[inf.on_fundamental_jump],
    )
    noise.schedule_arrivals(until_ns=horizon_ns)
    mm.seed_initial_quotes()

    ex.run(until_ns=horizon_ns)

    final_mid = ex.mid_history[-1][1] if ex.mid_history else fund.value_ticks
    mtm_pnl = float(mm.cash_ticks) + float(mm.inventory) * final_mid
    uptime = mm.quoting_uptime(horizon_ns)

    fills = compute_agent_fill_markouts(ex, mm, horizons_ns=HORIZONS_NS)
    n_fills = len(fills)
    total_vol = sum(f.quantity for f in fills)
    avg_half_spread = float(np.mean([f.half_spread_captured for f in fills])) if fills else 0.0
    avg_adv_2500 = float(np.mean([f.adverse_selection[2_500] for f in fills])) if fills else 0.0
    avg_mk_2500 = float(np.mean([f.markouts[2_500] for f in fills])) if fills else 0.0

    mk_curve = {
        h: (float(np.mean([f.markouts[h] for f in fills])) if fills else 0.0)
        for h in HORIZONS_NS
    }

    total_cancels = mm.cancel_acks + mm.cancel_rejects
    crwr = float(mm.cancel_acks / total_cancels) if total_cancels > 0 else 1.0

    return {
        "seed": seed,
        "mtm_pnl_ticks": mtm_pnl,
        "pnl_per_lot": mtm_pnl / max(1, total_vol),
        "quoting_uptime": uptime,
        "final_inventory": mm.inventory,
        "n_fills": n_fills,
        "total_volume": total_vol,
        "half_spread_ticks": avg_half_spread,
        "adverse_sel_2500_ticks": avg_adv_2500,
        "markout_2500_ticks": avg_mk_2500,
        "crwr": crwr,
        **{f"mk_{h}": mk_curve[h] for h in HORIZONS_NS},
    }


def run_queue_competition_episode(
    seed: int,
    fast_ns: int = 50,
    slow_ns: int = 300,
    horizon_ns: int = 250_000,
) -> dict:
    lat = LatencyModel(
        seed=seed,
        default_outbound=FixedLatency(100),
        default_inbound=FixedLatency(100),
    )
    lat.register_agent("mm_fast", outbound=FixedLatency(fast_ns), inbound=FixedLatency(fast_ns))
    lat.register_agent("mm_slow", outbound=FixedLatency(slow_ns), inbound=FixedLatency(slow_ns))
    lat.register_agent("inf", outbound=FixedLatency(50), inbound=FixedLatency(50))
    lat.register_agent("noise", outbound=FixedLatency(120), inbound=FixedLatency(120))

    ex = Exchange(latency_model=lat)
    fund = FundamentalProcess(
        initial_ticks=10_000,
        jump_rate_per_ns=1.5e-4,
        jump_std_ticks=2.5,
        seed=seed + 10_000,
    )
    mm_fast = PassiveMarketMaker("mm_fast", ex, fair_value_ticks=10_000.0, half_spread_ticks=2, quote_size=5)
    mm_slow = PassiveMarketMaker("mm_slow", ex, fair_value_ticks=10_000.0, half_spread_ticks=2, quote_size=5)
    inf = InformedTaker("inf", ex, edge_threshold_ticks=0.75, sweep_quantity=5)
    noise = NoiseTrader("noise", ex, fundamental=fund, arrival_rate_per_ns=2.5e-3, seed=seed + 20_000)

    fund.schedule_jumps(ex, until_ns=horizon_ns, on_jump=[inf.on_fundamental_jump])
    noise.schedule_arrivals(until_ns=horizon_ns)
    mm_fast.seed_initial_quotes()
    mm_slow.seed_initial_quotes()

    ex.run(until_ns=horizon_ns)
    final_mid = ex.mid_history[-1][1] if ex.mid_history else fund.value_ticks

    fast_fills = compute_agent_fill_markouts(ex, mm_fast, horizons_ns=(2_500,))
    slow_fills = compute_agent_fill_markouts(ex, mm_slow, horizons_ns=(2_500,))

    return {
        "seed": seed,
        "fast_pnl": float(mm_fast.cash_ticks) + float(mm_fast.inventory) * final_mid,
        "slow_pnl": float(mm_slow.cash_ticks) + float(mm_slow.inventory) * final_mid,
        "fast_adv_sel": float(np.mean([f.adverse_selection[2_500] for f in fast_fills])) if fast_fills else 0.0,
        "slow_adv_sel": float(np.mean([f.adverse_selection[2_500] for f in slow_fills])) if slow_fills else 0.0,
        "fast_crwr": mm_fast.cancel_acks / max(1, mm_fast.cancel_acks + mm_fast.cancel_rejects),
        "slow_crwr": mm_slow.cancel_acks / max(1, mm_slow.cancel_acks + mm_slow.cancel_rejects),
    }


def make_figures(df_exp1: pd.DataFrame, df_exp2: pd.DataFrame, fig_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1: Post-Fill Markout Decay Curves across Latency Regimes
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    horizons_us = [h / 1000.0 for h in HORIZONS_NS]
    for _, row in df_exp1.iterrows():
        d_ns = int(row["mm_latency_ns"])
        y = [row[f"mk_{h}"] for h in HORIZONS_NS]
        ax.plot(horizons_us, y, marker="o", linewidth=2, label=f"MM Latency = {d_ns} ns")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Post-Fill Horizon τ (μs)", fontsize=11)
    ax.set_ylabel("Mean Realized Markout (ticks / lot)", fontsize=11)
    ax.set_title("QueueEdge v0.4: Passive Fill Markout Decay Across Latency Regimes", fontsize=12, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_markout_curves.png")
    plt.close(fig)

    # Figure 2: Cancel-Race Win Rate & Adverse Selection vs Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=180)
    ax1.errorbar(
        df_exp1["mm_latency_ns"],
        df_exp1["mean_pnl"],
        yerr=[
            df_exp1["mean_pnl"] - df_exp1["pnl_ci95_low"],
            df_exp1["pnl_ci95_high"] - df_exp1["mean_pnl"],
        ],
        fmt="-o",
        capsize=4,
        linewidth=2,
        color="#1f4e78",
    )
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax1.set_xscale("log")
    ax1.set_xlabel("Market Maker One-Way Latency (ns, log scale)", fontsize=10)
    ax1.set_ylabel("Terminal MtM PnL (ticks, 95% Bootstrap CI)", fontsize=10)
    ax1.set_title("A. Latency Arbitrage Break-Even Curve", fontsize=11, fontweight="bold", pad=28)

    ax2.plot(
        df_exp1["mm_latency_ns"],
        df_exp1["crwr"] * 100.0,
        "-s",
        linewidth=2,
        color="#b22222",
        label="Cancel-Race Win Rate (%)",
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("Market Maker One-Way Latency (ns, log scale)", fontsize=10)
    ax2.set_ylabel("Cancel-Race Win Rate (%)", fontsize=10)
    ax2.set_title("B. Cancel-Race Win Rate Decay", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_cancel_race_cliff.png")
    plt.close(fig)

    # Figure 3: Equal-Median Tail Jitter Impact
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=180)
    x_labels = [f"σ={s}\n(p99={int(p)}ns)" for s, p in zip(df_exp2["sigma"], df_exp2["p99_ns"])]
    ax1.bar(x_labels, df_exp2["mean_pnl"], color="#2e6b9e", alpha=0.88)
    ax1.errorbar(
        range(len(x_labels)),
        df_exp2["mean_pnl"],
        yerr=[
            df_exp2["mean_pnl"] - df_exp2["pnl_ci95_low"],
            df_exp2["pnl_ci95_high"] - df_exp2["mean_pnl"],
        ],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax1.set_ylabel("Mean MtM PnL (ticks)", fontsize=10)
    ax1.set_title("A. PnL Cost of Tail Jitter (Fixed Median = 250ns)", fontsize=11, fontweight="bold")

    ax2.bar(x_labels, df_exp2["inv_std"], color="#d95f02", alpha=0.88)
    ax2.set_ylabel("Terminal Inventory StdDev (lots)", fontsize=10)
    ax2.set_title("B. Inventory Risk Blow-Up Under Tail Spikes", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_jitter_vs_deterministic.png")
    plt.close(fig)


def main() -> None:
    seeds = list(range(1, 41))  # 40 paired Common Random Number seeds
    results_dir = Path("results")
    fig_dir = Path("paper/figures")
    results_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    latencies_ns = [50, 100, 250, 500, 1_000, 2_500]
    exp1_rows = []
    for d_ns in latencies_ns:
        ep_metrics = [
            run_single_mm_episode(seed=s, mm_latency=FixedLatency(d_ns))
            for s in seeds
        ]
        df_ep = pd.DataFrame(ep_metrics)
        mean_pnl, ci_lo, ci_hi = bootstrap_mean_ci(df_ep["mtm_pnl_ticks"].to_numpy())
        row = {
            "mm_latency_ns": d_ns,
            "mean_pnl": round(mean_pnl, 2),
            "pnl_ci95_low": round(ci_lo, 2),
            "pnl_ci95_high": round(ci_hi, 2),
            "pnl_per_lot": round(float(df_ep["pnl_per_lot"].mean()), 4),
            "uptime": round(float(df_ep["quoting_uptime"].mean()), 3),
            "half_spread": round(float(df_ep["half_spread_ticks"].mean()), 4),
            "adv_sel_2500": round(float(df_ep["adverse_sel_2500_ticks"].mean()), 4),
            "markout_2500": round(float(df_ep["markout_2500_ticks"].mean()), 4),
            "crwr": round(float(df_ep["crwr"].mean()), 4),
            "inv_std": round(float(df_ep["final_inventory"].std()), 2),
        }
        for h in HORIZONS_NS:
            row[f"mk_{h}"] = float(df_ep[f"mk_{h}"].mean())
        exp1_rows.append(row)

    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1.to_csv(results_dir / "v04_exp1_latency_sweep.csv", index=False)

    sigmas = [0.0, 0.5, 1.0, 1.5]
    exp2_rows = []
    for sigma in sigmas:
        if sigma == 0.0:
            dist: LatencyDistribution = FixedLatency(250)
            p99_ns = 250
        else:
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
                "adv_sel_2500": round(float(df_ep["adverse_sel_2500_ticks"].mean()), 4),
                "crwr": round(float(df_ep["crwr"].mean()), 4),
                "inv_std": round(float(df_ep["final_inventory"].std()), 2),
            }
        )

    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2.to_csv(results_dir / "v04_exp2_jitter_sweep.csv", index=False)

    exp3_metrics = [run_queue_competition_episode(seed=s) for s in seeds]
    df_exp3 = pd.DataFrame(exp3_metrics)
    df_exp3.to_csv(results_dir / "v04_exp3_queue_crowding.csv", index=False)

    make_figures(df_exp1, df_exp2, fig_dir)

    print("\n=== V0.4 EXPERIMENT 1: CAUSAL LATENCY SWEEP (R=40 PAIRED SEEDS) ===")
    display_cols = [
        "mm_latency_ns",
        "mean_pnl",
        "pnl_ci95_low",
        "pnl_ci95_high",
        "pnl_per_lot",
        "uptime",
        "half_spread",
        "adv_sel_2500",
        "markout_2500",
        "crwr",
        "inv_std",
    ]
    print(df_exp1[display_cols].to_string(index=False))

    print("\n=== V0.4 EXPERIMENT 2: EQUAL-MEDIAN (250ns) TAIL JITTER SWEEP ===")
    print(df_exp2.to_string(index=False))

    print("\n=== V0.4 EXPERIMENT 3: QUEUE-PRIORITY CROWDING (FAST 50ns vs SLOW 300ns) ===")
    print(
        f"Fast MM Mean PnL: {df_exp3['fast_pnl'].mean():.2f} | "
        f"AdvSel(2.5us): {df_exp3['fast_adv_sel'].mean():.4f} | "
        f"CRWR: {df_exp3['fast_crwr'].mean():.4f}"
    )
    print(
        f"Slow MM Mean PnL: {df_exp3['slow_pnl'].mean():.2f} | "
        f"AdvSel(2.5us): {df_exp3['slow_adv_sel'].mean():.4f} | "
        f"CRWR: {df_exp3['slow_crwr'].mean():.4f}"
    )
    print("\nSaved figures to paper/figures/fig1_markout_curves.png, fig2_cancel_race_cliff.png, fig3_jitter_vs_deterministic.png")


if __name__ == "__main__":
    main()
