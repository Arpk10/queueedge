import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = Path("results/v05_controls/decomposition_sweep.csv")
FIG_DIR = Path("paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

with open(CSV_PATH, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    r["taker_ns"] = int(r["taker_ns"])
    r["mm_ns"] = int(r["mm_ns"])
    r["delta_ns"] = int(r["delta_ns"])
    for k in (
        "mean_pnl", "pnl_per_lot", "mk_0_half_spread", "adv_0_to_2500",
        "drift_2500_to_10000", "residual_gt_10000", "mk_2500", "mk_5000",
        "mk_10000", "mean_crwr"
    ):
        r[k] = float(r[k])
    r["retained_pct"] = (r["mk_2500"] / r["mk_0_half_spread"]) * 100.0

# --- Fig 1: Edge Retention vs Delta (two baselines: taker=50ns and taker=200ns) ---
fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=300)
for taker, color, marker, label in (
    (50, "#1b4f72", "o", "Informed taker = 50 ns"),
    (200, "#c0392b", "s", "Informed taker = 200 ns"),
):
    sub = sorted([r for r in rows if r["taker_ns"] == taker], key=lambda x: x["delta_ns"])
    xs = [r["delta_ns"] for r in sub]
    ys = [r["retained_pct"] for r in sub]
    ax.plot(xs, ys, f"-{marker}", color=color, linewidth=2.1, markersize=6, label=label)

ax.axhline(0.0, color="black", linewidth=0.9, linestyle="-")
ax.axvline(0.0, color="gray", linewidth=0.9, linestyle=":")
ax.set_xlabel("Relative Latency Disadvantage Δ = δ_MM − δ_taker (ns)")
ax.set_ylabel("Edge Retention at 2.5 µs (%)")
ax.set_title("Edge Retention vs. Relative Latency (Two Taker Baselines)", fontweight="bold", fontsize=10.5, pad=10)
ax.legend(frameon=True, fontsize=8.5, loc="lower left")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_retention_vs_delta.png", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig1_retention_vs_delta.pdf", bbox_inches="tight")
plt.close(fig)

# --- Fig 2: Per-Lot PnL Waterfall at Delta=0 vs Delta=+200 (taker=50ns) ---
def get_cell(taker: int, delta: int) -> dict:
    return next(r for r in rows if r["taker_ns"] == taker and r["delta_ns"] == delta)

c0 = get_cell(50, 0)
c200 = get_cell(50, 200)

cats = [
    "Half-Spread\n(mk_0)",
    "Fast AS\n(0→2.5 µs)",
    "Slow Bleed\n(2.5→10 µs)",
    "Drift to MtM\n(>10 µs)",
    "Net PnL\n/ Lot",
]

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), dpi=300, sharey=True)
for ax, cell, title in (
    (axes[0], c0, "Parity: Δ = 0 ns (taker = 50, mm = 50)"),
    (axes[1], c200, "Late: Δ = +200 ns (taker = 50, mm = 250)"),
):
    vals = [
        cell["mk_0_half_spread"],
        cell["adv_0_to_2500"],
        cell["drift_2500_to_10000"],
        cell["residual_gt_10000"],
        cell["pnl_per_lot"],
    ]
    running = 0.0
    bottoms, heights, colors = [], [], []
    for i, v in enumerate(vals):
        if i == 0:
            bottoms.append(0.0)
            heights.append(v)
            colors.append("#1b4f72")
            running = v
        elif i == len(vals) - 1:
            bottoms.append(min(0.0, v))
            heights.append(abs(v))
            colors.append("#2c3e50")
        else:
            if v >= 0:
                bottoms.append(running)
                heights.append(v)
                colors.append("#117864")
            else:
                bottoms.append(running + v)
                heights.append(abs(v))
                colors.append("#c0392b" if i == 1 else ("#d35400" if i == 2 else "#7f8c8d"))
            running += v

    x = np.arange(len(cats))
    bars = ax.bar(x, heights, bottom=bottoms, width=0.58, color=colors, edgecolor="black", linewidth=0.5)
    for xi, b, h, v in zip(x, bottoms, heights, vals):
        y_txt = (b + h + 0.04) if v >= 0 else (b - 0.08)
        va = "bottom" if v >= 0 else "top"
        ax.text(xi, y_txt, f"{v:+.2f}", ha="center", va=va, fontsize=8, fontweight="bold")

    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_title(title, fontweight="bold", fontsize=10, pad=10)

axes[0].set_ylabel("Ticks per Lot")
fig.suptitle("Where the Money Goes: Per-Lot PnL Waterfall (Zero Fees)", fontweight="bold", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_waterfall_delta0_delta200.png", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig2_waterfall_delta0_delta200.pdf", bbox_inches="tight")
plt.close(fig)

print("Generated fig1_retention_vs_delta and fig2_waterfall_delta0_delta200 in paper/figures/")
