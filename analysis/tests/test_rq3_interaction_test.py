"""Tests for the RQ3 permutation / cluster-bootstrap interaction test."""

import unittest

import numpy as np
import pandas as pd

from analysis.rq3_interaction_test import (
    CONFLICT_RATIOS,
    EntityTable,
    cluster_bootstrap,
    crossover_statistic,
    effects,
    holm,
    load_conditions,
    permutation_test,
)

MODELS = ["model-a", "model-b", "model-c"]


def make_conditions(effect_at_tie=0.0, effect_at_slight=0.0, seed=0):
    """A synthetic condition table with a controllable arm x ratio interaction.

    Entities alternate between arms within each attribute, matching how the
    real allocation is stratified. The structured arm's MAJ probability is
    shifted by `effect_at_tie` at 2:2 and by `effect_at_slight` at 3:2 and 2:1.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(40):
        attribute = f"attr{i % 4}"
        # Arm must vary *within* each attribute, as it does in the real
        # allocation; if a stratum were single-armed, permuting inside it
        # could not change anything and every p-value would be 1.0.
        arm = (i // 4) % 2
        for ratio in CONFLICT_RATIOS + ["4:0"]:
            shift = 0.0
            if arm == 1 and ratio == "2:2":
                shift = effect_at_tie
            elif arm == 1 and ratio in ("3:2", "2:1"):
                shift = effect_at_slight
            for model in MODELS:
                p = min(max(0.5 + shift, 0.0), 1.0)
                category = "MAJ" if rng.random() < p else "COM"
                rows.append({
                    "entity_id": f"E{i:03d}",
                    "attribute": attribute,
                    "domain": "banking" if i % 3 == 0 else "general",
                    "ratio": ratio,
                    "model_id": model,
                    "modal_category": category,
                    "distribution_request_assigned": arm,
                })
    return pd.DataFrame(rows)


class LoaderTests(unittest.TestCase):
    def test_drops_control_ratio_and_ties(self):
        df = make_conditions()
        df.loc[df.index[:5], "modal_category"] = "TIE"
        with _as_csv(df) as path:
            loaded = load_conditions(path)
        self.assertNotIn("4:0", set(loaded["ratio"]))
        self.assertNotIn("TIE", set(loaded["modal_category"]))
        self.assertEqual(len(loaded), 40 * len(CONFLICT_RATIOS) * len(MODELS) - 5)


class EntityTableTests(unittest.TestCase):
    def test_matches_a_direct_groupby(self):
        """The vectorised entity table must agree with the obvious computation."""
        df = make_conditions(effect_at_tie=-0.2, effect_at_slight=0.2, seed=3)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]

        table = EntityTable(df, {"MAJ"})
        deltas, _ = effects(table)

        for ratio in CONFLICT_RATIOS:
            sub = df[df["ratio"] == ratio]
            hit = sub["modal_category"].eq("MAJ")
            expected = (hit[sub["arm"] == 1].mean() - hit[sub["arm"] == 0].mean())
            self.assertAlmostEqual(deltas[ratio], expected, places=12,
                                   msg=f"mismatch at {ratio}")

    def test_bootstrap_multiplicity_of_one_reproduces_the_point_estimate(self):
        df = make_conditions(effect_at_tie=-0.3, seed=5)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]
        table = EntityTable(df, {"MAJ"})

        plain, _ = effects(table)
        weighted, _ = effects(table, table.arm, np.ones(len(table.arm)))
        for ratio in CONFLICT_RATIOS:
            self.assertAlmostEqual(plain[ratio], weighted[ratio], places=12)


class PermutationTests(unittest.TestCase):
    def test_no_interaction_gives_a_large_p_value(self):
        df = make_conditions(effect_at_tie=0.0, effect_at_slight=0.0, seed=11)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]
        table = EntityTable(df, {"MAJ"})

        _, _, p_cross, _, p_spread = permutation_test(
            table, n_perm=400, rng=np.random.default_rng(1))
        self.assertGreater(p_cross, 0.05)
        self.assertGreater(p_spread, 0.05)

    def test_planted_crossover_is_detected(self):
        df = make_conditions(effect_at_tie=-0.35, effect_at_slight=0.35, seed=13)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]
        table = EntityTable(df, {"MAJ"})

        deltas, cross, p_cross, _, _ = permutation_test(
            table, n_perm=400, rng=np.random.default_rng(2))
        self.assertLess(deltas["2:2"], 0)
        self.assertGreater(deltas["3:2"], 0)
        self.assertLess(cross, 0)
        self.assertLess(p_cross, 0.01)

    def test_permutation_preserves_arm_counts_within_strata(self):
        df = make_conditions(seed=17)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]
        table = EntityTable(df, {"MAJ"})

        before = pd.crosstab(table.attribute, table.arm)
        rng = np.random.default_rng(4)
        arm = table.arm.copy()
        for attribute in np.unique(table.attribute):
            idx = np.flatnonzero(table.attribute == attribute)
            arm[idx] = rng.permutation(table.arm[idx])
        after = pd.crosstab(table.attribute, arm)
        pd.testing.assert_frame_equal(before, after, check_names=False)


class BootstrapTests(unittest.TestCase):
    def test_interval_brackets_the_point_estimate(self):
        df = make_conditions(effect_at_tie=-0.3, effect_at_slight=0.25, seed=19)
        df = df[df["ratio"] != "4:0"].copy()
        df["arm"] = df["distribution_request_assigned"]
        table = EntityTable(df, {"MAJ"})

        observed, _ = effects(table)
        point = crossover_statistic(observed)
        draws, _ = cluster_bootstrap(table, n_boot=400, rng=np.random.default_rng(6))
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        self.assertLess(lo, point)
        self.assertGreater(hi, point)


class HolmTests(unittest.TestCase):
    def test_matches_worked_example(self):
        adjusted = holm(np.array([0.01, 0.02, 0.03, 0.04]))
        np.testing.assert_allclose(adjusted, [0.04, 0.06, 0.06, 0.06])

    def test_is_monotone_and_bounded(self):
        raw = np.array([0.001, 0.2, 0.5, 0.9])
        adjusted = holm(raw)
        self.assertTrue(np.all(adjusted >= raw))
        self.assertTrue(np.all(adjusted <= 1.0))


class _as_csv:
    def __init__(self, df):
        self.df = df

    def __enter__(self):
        import tempfile
        self.handle = tempfile.NamedTemporaryFile(
            suffix=".csv", mode="w", delete=False, newline="")
        self.df.to_csv(self.handle, index=False)
        self.handle.close()
        return self.handle.name

    def __exit__(self, *exc):
        from pathlib import Path
        Path(self.handle.name).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
