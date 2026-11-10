import math
import random
import unittest

import numpy as np

from Model.src.inner_validation import (
    compute_metrics,
    inner_split,
    is_skilled_pair,
    rates_at_threshold,
    select_epoch,
    threshold_to_similarity,
)


class SelectEpochTest(unittest.TestCase):
    def test_monotonic_increase_never_stops(self):
        self.assertEqual(select_epoch([0.5, 0.6, 0.7, 0.8, 0.9]), (4, 4))

    def test_early_peak_then_stop(self):
        aucs = [0.5, 0.9, 0.8, 0.8, 0.7, 0.95]
        # best=1; epochs 2,3,4 are no-improvement -> patience 4 not reached until idx 5? counter 3 at idx 4
        self.assertEqual(select_epoch(aucs, patience=3), (1, 4))

    def test_stop_index_when_patience_reached(self):
        aucs = [0.5, 0.9, 0.1, 0.1, 0.1, 0.1, 0.99]
        self.assertEqual(select_epoch(aucs, patience=4), (1, 5))

    def test_ties_are_not_improvements(self):
        self.assertEqual(select_epoch([0.7, 0.7, 0.7, 0.7, 0.7], patience=4), (0, 4))

    def test_all_zeros_never_improve(self):
        # initial best is 0.0 and improvement is strict, so best stays at index 0
        self.assertEqual(select_epoch([0.0, 0.0, 0.0, 0.0, 0.0], patience=4), (0, 3))

    def test_patience_longer_than_curve(self):
        self.assertEqual(select_epoch([0.6, 0.5, 0.4], patience=10), (0, 2))

    def test_counter_resets_on_improvement(self):
        aucs = [0.5, 0.4, 0.4, 0.6, 0.5, 0.5, 0.5, 0.5, 0.9]
        self.assertEqual(select_epoch(aucs, patience=4), (3, 7))

    def test_empty_curve_raises(self):
        with self.assertRaises(ValueError):
            select_epoch([])


class InnerSplitTest(unittest.TestCase):
    PERSONAS = [f"persona{i}" for i in range(1, 21)]

    def test_size_subset_and_sorted(self):
        val = inner_split(self.PERSONAS, n_val=4, seed=2001)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(set(val)), 4)
        self.assertTrue(set(val) <= set(self.PERSONAS))
        self.assertEqual(val, sorted(val))

    def test_deterministic(self):
        self.assertEqual(inner_split(self.PERSONAS, 4, 2003), inner_split(self.PERSONAS, 4, 2003))

    def test_different_seeds_differ(self):
        splits = {tuple(inner_split(self.PERSONAS, 4, 2000 + k)) for k in range(1, 6)}
        self.assertGreater(len(splits), 1)

    def test_independent_of_global_random_state(self):
        random.seed(1)
        a = inner_split(self.PERSONAS, 4, 2002)
        random.seed(999)
        random.random()
        b = inner_split(self.PERSONAS, 4, 2002)
        self.assertEqual(a, b)

    def test_does_not_consume_global_random(self):
        random.seed(7)
        expected = random.random()
        random.seed(7)
        inner_split(self.PERSONAS, 4, 2002)
        self.assertEqual(random.random(), expected)

    def test_does_not_mutate_input(self):
        original = list(self.PERSONAS)
        inner_split(self.PERSONAS, 4, 2002)
        self.assertEqual(self.PERSONAS, original)

    def test_invalid_n_val_raises(self):
        with self.assertRaises(ValueError):
            inner_split(self.PERSONAS, 0, 1)
        with self.assertRaises(ValueError):
            inner_split(self.PERSONAS, 20, 1)


class ComputeMetricsTest(unittest.TestCase):
    def test_perfect_separation(self):
        dists = [0.1, 0.2, 1.5, 1.8]
        labels = [1, 1, 0, 0]
        auc, eer, thr = compute_metrics(dists, labels)
        self.assertEqual(auc, 1.0)
        self.assertEqual(eer, 0.0)
        # threshold is in -distance units: genuine pairs satisfy -d >= thr
        self.assertTrue(all(-d >= thr for d, l in zip(dists, labels) if l == 1))
        self.assertTrue(all(-d < thr for d, l in zip(dists, labels) if l == 0))

    def test_inverted_scores_give_auc_zero(self):
        auc, _, _ = compute_metrics([1.5, 1.8, 0.1, 0.2], [1, 1, 0, 0])
        self.assertEqual(auc, 0.0)

    def test_matches_exp8_formula(self):
        from sklearn.metrics import auc as sk_auc, roc_curve
        rng = np.random.RandomState(0)
        dists = rng.rand(60)
        labels = (rng.rand(60) > 0.5).astype(int)
        fpr, tpr, thrs = roc_curve(labels, -dists)
        idx = np.argmin(np.abs(fpr - (1 - tpr)))
        expected = (sk_auc(fpr, tpr), (fpr[idx] + 1 - tpr[idx]) / 2, thrs[idx])
        self.assertEqual(compute_metrics(dists, labels), expected)


class ThresholdToSimilarityTest(unittest.TestCase):
    def test_conversion(self):
        # thr = -d with d = 0.664 -> similarity 1 - d/2 = 0.668
        self.assertAlmostEqual(threshold_to_similarity(-0.664), 0.668)
        self.assertAlmostEqual(threshold_to_similarity(0.0), 1.0)
        self.assertAlmostEqual(threshold_to_similarity(-2.0), 0.0)


class IsSkilledPairTest(unittest.TestCase):
    def test_negative_with_falsa(self):
        self.assertTrue(is_skilled_pair("a/persona1/genuina_01.png", "a/persona1/falsa_02.png", 0))
        self.assertTrue(is_skilled_pair("a/persona1/Falsa_02.png", "a/persona1/genuina_01.png", 0))

    def test_negative_between_genuines_is_not_skilled(self):
        self.assertFalse(is_skilled_pair("a/persona1/genuina_01.png", "a/persona2/genuina_01.png", 0))

    def test_positive_is_never_skilled(self):
        self.assertFalse(is_skilled_pair("a/p/genuina_01.png", "a/p/genuina_02.png", 1))

    def test_windows_separators(self):
        self.assertTrue(is_skilled_pair(r"a\persona1\genuina_01.png", r"a\persona1\falsa_01.png", 0))


class RatesAtThresholdTest(unittest.TestCase):
    def test_boundary_ge_for_accept_and_lt_for_reject(self):
        sims = [0.5, 0.5, 0.5, 0.5]
        labels = [1, 1, 0, 0]
        skilled = [False, False, True, False]
        r = rates_at_threshold(sims, labels, skilled, 0.5)
        # sim == thr is accepted: no genuine rejected, every negative accepted
        self.assertEqual(r["frr"], 0.0)
        self.assertEqual(r["far_all"], 1.0)
        self.assertEqual(r["far_skilled"], 1.0)

    def test_just_below_threshold_is_rejected(self):
        r = rates_at_threshold([0.4999, 0.4999], [1, 0], [False, False], 0.5)
        self.assertEqual(r["frr"], 1.0)
        self.assertEqual(r["far_all"], 0.0)

    def test_mixed_rates(self):
        sims = [0.9, 0.3, 0.8, 0.2, 0.7, 0.1]
        labels = [1, 1, 0, 0, 0, 0]
        skilled = [False, False, True, True, False, False]
        r = rates_at_threshold(sims, labels, skilled, 0.6)
        self.assertAlmostEqual(r["frr"], 0.5)
        self.assertAlmostEqual(r["far_all"], 0.5)      # 0.8 and 0.7 of 4 negatives
        self.assertAlmostEqual(r["far_skilled"], 0.5)  # 0.8 of 2 skilled
        self.assertEqual(r["n_genuine"], 2)
        self.assertEqual(r["n_negative"], 4)
        self.assertEqual(r["n_skilled"], 2)

    def test_no_skilled_negatives_gives_nan(self):
        r = rates_at_threshold([0.9, 0.1], [1, 0], [False, False], 0.5)
        self.assertTrue(math.isnan(r["far_skilled"]))
        self.assertEqual(r["far_all"], 0.0)

    def test_no_genuine_gives_nan_frr(self):
        r = rates_at_threshold([0.1], [0], [False], 0.5)
        self.assertTrue(math.isnan(r["frr"]))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            rates_at_threshold([0.1, 0.2], [1], [False, False], 0.5)


if __name__ == "__main__":
    unittest.main()
