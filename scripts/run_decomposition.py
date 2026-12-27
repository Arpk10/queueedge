import csv
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path[:0] = ["src", "scripts"]
import run_v04_analysis as R
from queueedge.exchange.latency import FixedLatency

OUT_DIR = Path("results/v05_controls")
FIG_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(1, 41))


def main() -> None:
    rows = []
    grid = {
        50: (50, 75, 100, 200, 250, 400),
        200: (50, 100, 200, 225, 250, 400),
    }
    for taker, mm_list in grid.items():
        for mm in mm_list:
            ep = [R.run_single_mm_episode(s, FixedLatency(mm), inf_latency_ns=taker) for s in SEEDS]
            def mean(k: str) -> float:
                return float(np.mean([float(r[k]) for r in ep]))

            pnl = mean("mtm_pnl_ticks")
            pnl_lot = mean("pnl_per_lot")
            mk0 = mean("mk_0")
            mk2500 = mean("mk_2500")
            mk5000 = mean("mk_5000")
            mk10000 = mean("mk_10000")
            crwr = mean("crwr")

            rows.append({
                "taker_ns": taker,
                "mm_ns": mm,
                "delta_ns": mm - taker,
                "mean_pnl": round(pnl, 4),
                "pnl_per_lot": round(pnl_lot, 4),
                "mk_0_half_spread": round(mk0, 4),
                "adv_0_to_2500": round(mk2500 - mk0, 4),
                "drift_2500_to_10000": round(mk10000 - mk2500, 4),
                "residual_gt_10000": round(pnl_lot - mk10000, 4),
                "mk_2500": round(mk2500, 4),
                "mk_5000": round(mk5000, 4),
                "mk_10000": round(mk10000, 4),
                "mean_crwr": round(crwr, 4),
            })

    csv_path = OUT_DIR / "decomposition_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")

    # Plot 2-panel figure for taker=50ns: (a) Step PnL & CRWR, (b) Per-lot Decomposition Waterfall
    sub = [r for r in rows if r["taker_ns"] == 50]
    deltas = [r["delta_ns"] for r in sub]
    x = np.arange(len(deltas))
    labels = [f"+{d}" if d >= 0 else f"{d}" for d in deltas]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    # Panel (a): PnL step vs Delta
    pnls = [r["mean_pnl"] for r in sub]
    ax1.plot(deltas, pnls, "-o", color="#1b4f72", linewidth=2.2, markersize=6, label="Mean MtM PnL (ticks)")
    ax1.axvline(0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Latency Disadvantage Δ = δ_MM − δ_taker (ns)")
    ax1.set_ylabel("Mean Terminal MtM PnL (ticks)")
    ax1.set_title("(a) Step-Function PnL Damage (taker = 50 ns)", fontweight="bold", fontsize=10, pad=10)
    ax1.legend(loc="lower left", fontsize=8, frameon=True)

    # Panel (b): Stacked bar decomposition of pnl_per_lot
    mk0_v = np.array([r["mk_0_half_spread"] for r in sub])
    adv25_v = np.array([r["adv_0_to_2500"] for r in sub])
    drift10_v = np.array([r["drift_2500_to_10000"] for r in sub])
    resid_v = np.array([r["residual_gt_10000"] for r in sub])
    pnl_lot_v = np.array([r["pnl_per_lot"] for r in sub])

    w = 0.56
    ax2.bar(x, mk0_v, width=w, color="#1b4f72", label="Half-Spread (mk_0)")
    ax2.bar(x, adv25_v, width=w, bottom=0, color="#c0392b", label="Adv. Sel. (0→2.5 µs)")
    neg_bot = adv25_v.copy()
    ax2.bar(x, drift10_v, width=w, bottom=neg_bot, color="#d35400", label="Drift (2.5→10 µs)")
    neg_bot += np.minimum(drift10_v, 0)
    ax2.bar(x, resid_v, width=w, bottom=neg_bot, color="#7f8c8d", label="Residual (>10 µs to MtM)")
    ax2.plot(x, pnl_lot_v, "ko-", linewidth=1.6, markersize=4.5, label="Net PnL / Lot")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Latency Disadvantage Δ (ns)")
    ax2.set_ylabel("Ticks per Lot")
    ax2.set_title("(b) Where the Money Goes (Per-Lot Decomposition)", fontweight="bold", fontsize=10, pad=10)
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_step_decomposition.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_step_decomposition.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'fig_step_decomposition.png'} and .pdf")


if __name__ == "__main__":
    main()
