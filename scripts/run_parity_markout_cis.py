import csv
import math
import sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["src", "scripts"]
import run_v04_analysis as R
from queueedge.exchange.latency import FixedLatency

OUT_DIR = Path("results/v05_controls")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(1, 41))


def boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    rows = []
    grid = {
        50: (50, 75, 100, 200, 250, 400),
        200: (50, 100, 200, 225, 250, 400),
    }
    for taker, mm_list in grid.items():
        for mm in mm_list:
            ep = [R.run_single_mm_episode(s, FixedLatency(mm), inf_latency_ns=taker) for s in SEEDS]
            pnl = np.array([float(r["mtm_pnl_ticks"]) for r in ep])
            mk = np.array([float(r["markout_2500_ticks"]) for r in ep])
            crwr = np.array([float(r["crwr"]) for r in ep])
            pnl_lo, pnl_hi = boot_ci(pnl)
            mk_lo, mk_hi = boot_ci(mk)
            rows.append({
                "taker_ns": taker,
                "mm_ns": mm,
                "mean_pnl": round(float(pnl.mean()), 4),
                "se_pnl": round(float(pnl.std(ddof=0) / math.sqrt(len(pnl))), 4),
                "pnl_ci_low": round(pnl_lo, 4),
                "pnl_ci_high": round(pnl_hi, 4),
                "mean_markout_2500": round(float(mk.mean()), 4),
                "markout_se": round(float(mk.std(ddof=0) / math.sqrt(len(mk))), 4),
                "markout_ci_low": round(mk_lo, 4),
                "markout_ci_high": round(mk_hi, 4),
                "mean_crwr": round(float(crwr.mean()), 4),
            })

    out_path = OUT_DIR / "parity_sweep_with_markout_ci.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
