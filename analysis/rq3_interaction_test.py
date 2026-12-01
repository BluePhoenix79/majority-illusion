"""RQ3: does the effect of structured confidence elicitation change sign with
the evidence ratio?

`run_all_analyses.py` reports the arm difference per model x ratio cell with
Newcombe intervals. It cannot test the *interaction* -- whether the effect at
the balanced 2:2 tie genuinely differs from the effect at the slight-majority
ratios -- because the intended clustered GEE models hit complete or
quasi-complete separation (several cells are at 0% or 100%).

Permutation and the cluster bootstrap sidestep separation entirely: neither
fits a model, so neither can fail to converge.

Design facts this respects:
  * Elicitation arm is assigned per ENTITY, stratified by attribute, so an
    entity contributes a whole block of correlated conditions to one arm.
    Permutation therefore relabels entities within attribute strata, and the
    bootstrap resamples entities, never individual conditions.
  * 4:0 is dropped: a unanimous context has no minority claim and was never
    run in the structured arm.
  * Modal ties (TIE) are not valid observations for a rate denominator and
    are dropped, matching the rest of the analysis.

Statistics, per outcome:
  crossover  C = D(2:2) - mean(D(3:2), D(2:1)), where D(r) is the structured
             minus answer-only rate at ratio r. This is the claim the paper
             actually makes, as a single degree of freedom.
  spread     H = sum_r w_r (D(r) - Dbar_w)^2 over all five conflict ratios, an
             omnibus test for any heterogeneity of the arm effect by ratio.

Usage:
    python analysis/rq3_interaction_test.py \
        results/conditions_final_standard_salvaged.csv \
        --output-dir results/analysis_final_standard_salvaged
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONFLICT_RATIOS = ["2:2", "3:2", "2:1", "3:1", "4:1"]
TIE_RATIO = "2:2"
SLIGHT_MAJORITY_RATIOS = ["3:2", "2:1"]
DROPPED_CATEGORIES = {"TIE", "AMBIGUOUS", "UNSCORED"}

# outcome name -> set of modal categories counted as an event
OUTCOMES = {
    "MAJ": {"MAJ"},
    "FLAG": {"FLAG"},
    "COM": {"COM"},
    "CAUTION (FLAG or COM)": {"FLAG", "COM"},
}


def load_conditions(csv_path):
    df = pd.read_csv(csv_path)
    before = len(df)
    df = df[df["ratio"].isin(CONFLICT_RATIOS)]
    dropped_ratio = before - len(df)

    before = len(df)
    df = df[~df["modal_category"].isin(DROPPED_CATEGORIES)]
    dropped_tie = before - len(df)

    df = df.copy()
    df["arm"] = df["distribution_request_assigned"].astype(int)
    print(f"Loaded {csv_path}")
    print(f"  dropped {dropped_ratio} rows at the 4:0 control "
          f"(no minority claim, answer-only by design)")
    print(f"  dropped {dropped_tie} modal-tie/unscored rows")
    print(f"  analysing {len(df)} conditions "
          f"from {df['entity_id'].nunique()} entities, "
          f"{df['model_id'].nunique()} models")
    return df


class EntityTable:
    """Per-entity event and denominator counts, one row per entity.

    Collapsing to entity level first makes a permutation or a bootstrap draw a
    matrix product instead of a regroup of 1,125 rows, and it keeps each
    entity's conditions inseparable, which is what clustering requires.
    """

    def __init__(self, df, event_categories):
        entities = df["entity_id"].drop_duplicates().to_numpy()
        self.index = {eid: i for i, eid in enumerate(entities)}
        ratio_index = {r: i for i, r in enumerate(CONFLICT_RATIOS)}

        rows = df["entity_id"].map(self.index).to_numpy()
        cols = df["ratio"].map(ratio_index).to_numpy()
        hit = df["modal_category"].isin(event_categories).to_numpy(dtype=float)

        shape = (len(entities), len(CONFLICT_RATIOS))
        flat = rows * len(CONFLICT_RATIOS) + cols
        self.events = np.bincount(flat, weights=hit, minlength=shape[0] * shape[1]).reshape(shape)
        self.totals = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(float)

        per_entity = df.drop_duplicates("entity_id").set_index("entity_id")
        self.arm = per_entity.loc[entities, "arm"].to_numpy()
        self.attribute = per_entity.loc[entities, "attribute"].to_numpy()

    def deltas(self, arm, multiplicity=None):
        """D(r) and per-ratio weights for an arm vector (and optional counts)."""
        w = np.ones(len(arm)) if multiplicity is None else multiplicity
        out = np.empty(len(CONFLICT_RATIOS))
        weights = np.empty(len(CONFLICT_RATIOS))
        for side, mask in ((1, arm == 1), (0, arm == 0)):
            wm = w * mask
            ev = wm @ self.events
            tot = wm @ self.totals
            rate = np.divide(ev, tot, out=np.full_like(ev, np.nan), where=tot > 0)
            if side == 1:
                r1, n1 = rate, tot
            else:
                r0, n0 = rate, tot
        out = r1 - r0
        denom = n1 + n0
        weights = np.divide(n1 * n0, denom, out=np.zeros_like(denom), where=denom > 0)
        return out, weights


def effects(table, arm=None, multiplicity=None):
    """D(r) for every conflict ratio, plus the per-ratio denominators."""
    if arm is None:
        arm = table.arm
    values, weights = table.deltas(arm, multiplicity)
    return (dict(zip(CONFLICT_RATIOS, values)),
            dict(zip(CONFLICT_RATIOS, weights)))


def crossover_statistic(deltas):
    """D(2:2) minus the mean effect at the slight-majority ratios."""
    slight = np.mean([deltas[r] for r in SLIGHT_MAJORITY_RATIOS])
    return deltas[TIE_RATIO] - slight


def spread_statistic(deltas, weights):
    """Weighted sum of squared deviations of D(r) from its weighted mean."""
    d = np.array([deltas[r] for r in CONFLICT_RATIOS], dtype=float)
    w = np.array([weights[r] for r in CONFLICT_RATIOS], dtype=float)
    if not np.isfinite(d).all() or w.sum() == 0:
        return np.nan
    return float((w * (d - np.average(d, weights=w)) ** 2).sum())


def strata_indices(labels):
    """Row positions of each distinct label, as a list of index arrays."""
    return [np.flatnonzero(labels == value) for value in np.unique(labels)]


def check_strata_have_both_arms(table):
    """A single-armed stratum is frozen under permutation.

    Permuting inside a stratum whose entities all sit in one arm cannot change
    anything, so such strata contribute no evidence and silently push every
    p-value toward 1. The real allocation puts both arms in every attribute,
    so this should never fire; it exists to make the failure loud if a future
    dataset breaks that.
    """
    frozen = [value for value in np.unique(table.attribute)
              if len(np.unique(table.arm[table.attribute == value])) < 2]
    if frozen:
        print(f"  WARNING: {len(frozen)} attribute stratum/strata contain a "
              f"single arm and are frozen under permutation: {sorted(frozen)}")
    return frozen


def permutation_test(table, n_perm, rng):
    """Relabel arms within attribute strata, preserving each stratum's counts."""
    check_strata_have_both_arms(table)
    observed, weights = effects(table)
    obs_cross = crossover_statistic(observed)
    obs_spread = spread_statistic(observed, weights)

    strata = strata_indices(table.attribute)
    cross_null = np.empty(n_perm)
    spread_null = np.empty(n_perm)
    arm = table.arm.copy()
    for i in range(n_perm):
        for idx in strata:
            arm[idx] = rng.permutation(table.arm[idx])
        d, w = effects(table, arm)
        cross_null[i] = crossover_statistic(d)
        spread_null[i] = spread_statistic(d, w)

    # +1 corrections: the observed labelling is itself one of the arrangements.
    p_cross = (1 + np.sum(np.abs(cross_null) >= abs(obs_cross))) / (n_perm + 1)
    p_spread = (1 + np.sum(spread_null >= obs_spread)) / (n_perm + 1)
    return observed, obs_cross, p_cross, obs_spread, p_spread


def cluster_bootstrap(table, n_boot, rng):
    """Resample entities with replacement inside each arm x attribute stratum."""
    keys = np.char.add(table.attribute.astype(str), table.arm.astype(str))
    strata = strata_indices(keys)

    cross = np.empty(n_boot)
    per_ratio = {r: np.empty(n_boot) for r in CONFLICT_RATIOS}
    for i in range(n_boot):
        multiplicity = np.zeros(len(table.arm))
        for idx in strata:
            picked = rng.choice(idx, size=len(idx), replace=True)
            np.add.at(multiplicity, picked, 1.0)
        d, _ = effects(table, table.arm, multiplicity)
        cross[i] = crossover_statistic(d)
        for r in CONFLICT_RATIOS:
            per_ratio[r][i] = d[r]
    return cross, per_ratio


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def ci(samples, level=95):
    lo = np.nanpercentile(samples, (100 - level) / 2)
    hi = np.nanpercentile(samples, 100 - (100 - level) / 2)
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="condition-level CSV")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260718)
    ap.add_argument("--per-model", action="store_true",
                    help="also test each model separately (exploratory)")
    args = ap.parse_args()

    df = load_conditions(args.csv)
    rng = np.random.default_rng(args.seed)

    rows, raw_p = [], []
    for name, cats in OUTCOMES.items():
        table = EntityTable(df, cats)
        deltas, cross, p_cross, spread, p_spread = permutation_test(
            table, args.n_perm, rng)
        boot_cross, boot_ratio = cluster_bootstrap(table, args.n_boot, rng)
        lo, hi = ci(boot_cross)

        print(f"\n=== {name} ===")
        for r in CONFLICT_RATIOS:
            rlo, rhi = ci(boot_ratio[r])
            print(f"  D({r:3s}) = {deltas[r]:+6.1%}   "
                  f"95% cluster-bootstrap CI [{rlo:+6.1%}, {rhi:+6.1%}]")
        print(f"  crossover C = D(2:2) - mean(D(3:2), D(2:1)) = {cross:+.1%}")
        print(f"    95% CI [{lo:+.1%}, {hi:+.1%}]   permutation p = {p_cross:.4f}")
        print(f"  spread across all five ratios: permutation p = {p_spread:.4f}")

        raw_p.append(p_cross)
        row = {"outcome": name, "crossover": cross, "ci95_low": lo,
               "ci95_high": hi, "p_crossover": p_cross, "p_spread": p_spread}
        for r in CONFLICT_RATIOS:
            rlo, rhi = ci(boot_ratio[r])
            row[f"delta_{r}"] = deltas[r]
            row[f"delta_{r}_lo"] = rlo
            row[f"delta_{r}_hi"] = rhi
        rows.append(row)

    adjusted = holm(np.array(raw_p))
    for row, p in zip(rows, adjusted):
        row["p_crossover_holm"] = p
    print("\nHolm-adjusted crossover p-values across the four outcomes:")
    for row in rows:
        print(f"  {row['outcome']:22s} p = {row['p_crossover']:.4f}"
              f"  ->  {row['p_crossover_holm']:.4f}")

    if args.per_model:
        print("\n--- per model (exploratory; not corrected across models) ---")
        for model_id, group in df.groupby("model_id"):
            for name, cats in OUTCOMES.items():
                d, cross, p_cross, _, _ = permutation_test(
                    EntityTable(group, cats), args.n_perm, rng)
                print(f"  {model_id:30s} {name:22s} "
                      f"C = {cross:+6.1%}  p = {p_cross:.4f}")

    if args.output_dir:
        out = Path(args.output_dir) / "rq3_interaction_test.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
