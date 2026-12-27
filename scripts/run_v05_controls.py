import csv
import math
import sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["src", "scripts"]
import run_v04_analysis as R
from queueedge.exchange.latency import FixedLatency, LognormalLatency

OUT_DIR = Path("results/v05_controls")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(1, 41))  # 40 paired CRN seeds


def boot_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows: list[dict], key: str = "mtm_pnl_ticks") -> dict:
    pnl = np.array([float(r[key]) for r in rows])
    mk = np.array([float(r["markout_2500_ticks"]) for r in rows])
    crwr = np.array([float(r["crwr"]) for r in rows])
    lo, hi = boot_ci(pnl)
    return {
        "mean_pnl": round(float(pnl.mean()), 4),
        "se_pnl": round(float(pnl.std(ddof=0) / math.sqrt(len(pnl))), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "mean_markout_2500": round(float(mk.mean()), 4),
        "mean_crwr": round(float(crwr.mean()), 4),
    }


def write_csv(filename: str, rows: list[dict]) -> None:
    path = OUT_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def main() -> None:
    # 1. Latency-parity sweep (taker = 50 ns and 200 ns)
    parity_rows = []
    for taker in (50, 200):
        for mm in (50, 100, 200, 250, 400):
            ep = [R.run_single_mm_episode(s, FixedLatency(mm), inf_latency_ns=taker) for s in SEEDS]
            s = summarize(ep)
            parity_rows.append({"taker_ns": taker, "mm_ns": mm, **s})
    write_csv("parity_sweep.csv", parity_rows)

    # 2. Tail jitter sweep (median-fixed vs mean-matched at 250 ns)
    jitter_rows = []
    for sigma in (0.0, 0.5, 1.0, 1.5):
        for mode, mu in (
            ("median_fixed", math.log(200)),
            ("mean_matched", math.log(200) - (sigma ** 2) / 2.0),
        ):
            lat = LognormalLatency(base_ns=50, mu=mu, sigma=sigma)
            ep = [R.run_single_mm_episode(s, lat) for s in SEEDS]
            s = summarize(ep)
            jitter_rows.append({"mode": mode, "sigma": sigma, "mu": round(mu, 6), **s})
    write_csv("jitter_sweep.csv", jitter_rows)

    # 3. Paired crowding control: slow_with_fast (300 ns) vs slow_alone (300 ns)
    solo_ep = [R.run_single_mm_episode(s, FixedLatency(300)) for s in SEEDS]
    comp_ep = [R.run_queue_competition_episode(seed=s) for s in SEEDS]

    sample = comp_ep[0]
    slow_pnl_key = next(
        k for k in ("slow_mtm_pnl_ticks", "mtm_pnl_ticks_slow", "slow_pnl") if k in sample
    )
    paired_rows = []
    diffs = []
    for s, solo, comp in zip(SEEDS, solo_ep, comp_ep):
        d = float(comp[slow_pnl_key]) - float(solo["mtm_pnl_ticks"])
        diffs.append(d)
        paired_rows.append({
            "seed": s,
            "slow_with_pnl": round(float(comp[slow_pnl_key]), 4),
            "slow_alone_pnl": round(float(solo["mtm_pnl_ticks"]), 4),
            "diff_with_minus_alone": round(d, 4),
        })
    diffs_arr = np.array(diffs)
    lo, hi = boot_ci(diffs_arr)
    write_csv("crowding_paired_seeds.csv", paired_rows)
    write_csv("crowding_summary.csv", [{
        "mean_slow_with": round(float(np.mean([r["slow_with_pnl"] for r in paired_rows])), 4),
        "mean_slow_alone": round(float(np.mean([r["slow_alone_pnl"] for r in paired_rows])), 4),
        "mean_diff_with_minus_alone": round(float(diffs_arr.mean()), 4),
        "se_diff": round(float(diffs_arr.std(ddof=0) / math.sqrt(len(diffs_arr))), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }])


if __name__ == "__main__":
    main()
