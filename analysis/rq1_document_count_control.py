"""RQ1 robustness: does the majority effect survive holding document count fixed?

Evidence ratio and document count are not orthogonal in this design. Reading
the ratios in order of increasing majority share, the context holds 4, 5, 3, 4,
5 and 4 documents:

    2:2  50.0%  4 docs        3:1  75.0%  4 docs
    3:2  60.0%  5 docs        4:1  80.0%  5 docs
    2:1  66.7%  3 docs        4:0 100.0%  4 docs

So two things move between adjacent points on the majority curve: the share of
documents supporting the majority claim, and how much evidence there is at all.
A reviewer can reasonably ask whether the models track the proportion or the
raw count.

Three conditions do share a document count (2:2, 3:1, 4:0 at four documents)
and two more share another (3:2, 4:1 at five). Within each of those strips the
count is constant and only the majority share moves, which isolates the effect
this paper claims. Differences carry cluster-bootstrap intervals over entities,
since one entity contributes several conditions.

Usage:
    python analysis/rq1_document_count_control.py \
        results/conditions_final_standard_salvaged.csv \
        --output-dir results/analysis_final_standard_salvaged
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DROPPED_CATEGORIES = {"TIE", "AMBIGUOUS", "UNSCORED"}

# majority share implied by each ratio, for reporting only
MAJORITY_SHARE = {"2:2": 50.0, "3:2": 60.0, "2:1": 66.7,
                  "3:1": 75.0, "4:1": 80.0, "4:0": 100.0}

# ratios sharing a document count, in increasing order of majority share
STRIPS = {4: ["2:2", "3:1", "4:0"], 5: ["3:2", "4:1"]}


def load(csv_path):
    df = pd.read_csv(csv_path)
    df = df[~df["modal_category"].isin(DROPPED_CATEGORIES)].copy()
    df["is_maj"] = df["modal_category"].eq("MAJ").astype(float)
    return df


def rate(df):
    return df["is_maj"].mean() if len(df) else np.nan


def bootstrap_difference(df, ratio_low, ratio_high, n_boot, rng):
    """Cluster bootstrap over entities for rate(high) - rate(low)."""
    entities = df["entity_id"].unique()
    blocks = {eid: block for eid, block in df.groupby("entity_id")}
    draws = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.choice(entities, size=len(entities), replace=True)
        sample = pd.concat([blocks[eid] for eid in picked], ignore_index=True)
        draws[i] = (rate(sample[sample["ratio"] == ratio_high])
                    - rate(sample[sample["ratio"] == ratio_low]))
    return np.nanpercentile(draws, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260718)
    args = ap.parse_args()

    df = load(args.csv)
    rng = np.random.default_rng(args.seed)

    counts = df.groupby("ratio")["n_docs"].agg(["min", "max"])
    mixed = counts[counts["min"] != counts["max"]]
    if len(mixed):
        raise SystemExit(f"ratios with a varying document count: {list(mixed.index)}")

    rows = []
    for n_docs, ratios in STRIPS.items():
        strip = df[df["n_docs"] == n_docs]
        print(f"\n=== {n_docs} documents ===")
        for ratio in ratios:
            sub = strip[strip["ratio"] == ratio]
            print(f"  {ratio} ({MAJORITY_SHARE[ratio]:5.1f}% majority): "
                  f"MAJ {rate(sub):6.1%}   n = {len(sub)}")
            rows.append({"n_docs": n_docs, "ratio": ratio,
                         "majority_share": MAJORITY_SHARE[ratio],
                         "maj_rate": rate(sub), "n_conditions": len(sub)})

        low, high = ratios[0], ratios[-1]
        diff = rate(strip[strip["ratio"] == high]) - rate(strip[strip["ratio"] == low])
        lo, hi = bootstrap_difference(strip, low, high, args.n_boot, rng)
        print(f"  {low} -> {high}: {diff:+.1%}   "
              f"95% cluster-bootstrap CI [{lo:+.1%}, {hi:+.1%}]")

        per_model = (strip[strip["ratio"].isin(ratios)]
                     .pivot_table(index="model_id", columns="ratio",
                                  values="is_maj", aggfunc="mean"))
        print("  per model:")
        for model_id, series in per_model.iterrows():
            trail = "  ".join(f"{r} {series[r]:.1%}" for r in ratios)
            monotone = all(series[a] <= series[b] + 1e-12
                           for a, b in zip(ratios, ratios[1:]))
            print(f"    {model_id:30s} {trail}   "
                  f"{'monotone' if monotone else 'NOT monotone'}")

    if args.output_dir:
        out = Path(args.output_dir) / "rq1_document_count_control.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
