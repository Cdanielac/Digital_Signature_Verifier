import math
import unittest

from sensitivity import BIAS_AUC_THRESHOLD, pooled_summary, summarize_fold, verdict


def _result():
    # val picks epoch idx 1; the test curve peaks at idx 2 -> positive bias
    history = [
        {"epoch": 1, "val_auc": 0.60, "val_eer": 0.4, "val_thr": -1.0, "test_auc": 0.70, "test_eer": 0.35, "test_thr": -1.0},
        {"epoch": 2, "val_auc": 0.80, "val_eer": 0.3, "val_thr": -0.8, "test_auc": 0.75, "test_eer": 0.30, "test_thr": -1.0},
        {"epoch": 3, "val_auc": 0.70, "val_eer": 0.3, "val_thr": -0.8, "test_auc": 0.85, "test_eer": 0.20, "test_thr": -1.0},
    ]
    return {
        "history": history,
        "val_best_idx": 1, "val_stop_idx": 2, "test_best_idx": 2, "test_stop_idx": 2,
        "val_selected": {
            # similarities 1 - d/2 -> 0.9, 0.5, 0.8, 0.2 ; val threshold -0.8 -> similarity 0.6
            "dists": [0.2, 1.0, 0.4, 1.6],
            "labels": [1, 1, 0, 0],
            "skilled": [False, False, True, False],
            "val_thr": -0.8,
        },
    }


class SummarizeFoldTest(unittest.TestCase):
    def test_epochs_are_one_based(self):
        s = summarize_fold(_result())
        self.assertEqual((s["val_epoch"], s["val_stop"], s["test_epoch"], s["test_stop"]), (2, 3, 3, 3))

    def test_metrics_and_bias(self):
        s = summarize_fold(_result())
        self.assertAlmostEqual(s["auc_val_selected"], 0.75)
        self.assertAlmostEqual(s["auc_test_selected"], 0.85)
        self.assertAlmostEqual(s["bias_auc"], 0.10)
        self.assertAlmostEqual(s["eer_val_selected"], 0.30)
        self.assertAlmostEqual(s["eer_test_selected"], 0.20)
        self.assertAlmostEqual(s["bias_eer"], 0.10)

    def test_threshold_rates(self):
        s = summarize_fold(_result())
        self.assertAlmostEqual(s["val_threshold_similarity"], 0.6)
        self.assertAlmostEqual(s["frr"], 0.5)           # genuine sims 0.9 and 0.5; 0.5 < 0.6
        self.assertAlmostEqual(s["far_all"], 0.5)       # negatives 0.8 (accepted) and 0.2
        self.assertAlmostEqual(s["far_skilled"], 1.0)   # the only skilled negative scores 0.8


class PooledSummaryTest(unittest.TestCase):
    def test_mean_std_and_bias_list(self):
        folds = [
            {"auc_val_selected": 0.80, "auc_test_selected": 0.84, "bias_auc": 0.04, "frr": 0.2, "far_skilled": math.nan},
            {"auc_val_selected": 0.70, "auc_test_selected": 0.72, "bias_auc": 0.02, "frr": 0.4, "far_skilled": 0.5},
        ]
        p = pooled_summary(folds)
        self.assertAlmostEqual(p["auc_val_selected"]["mean"], 0.75)
        self.assertAlmostEqual(p["auc_val_selected"]["std"], 0.05)
        self.assertAlmostEqual(p["mean_bias_auc"], 0.03)
        self.assertEqual(p["bias_auc_per_fold"], [0.04, 0.02])
        self.assertAlmostEqual(p["far_skilled"]["mean"], 0.5)  # NaN folds are ignored
        self.assertEqual(p["verdict"], "optimism_reported")

    def test_verdict_threshold_is_inclusive(self):
        self.assertEqual(BIAS_AUC_THRESHOLD, 0.02)
        self.assertEqual(verdict(0.02), "negligible")
        self.assertEqual(verdict(0.0), "negligible")
        self.assertEqual(verdict(-0.01), "negligible")
        self.assertEqual(verdict(0.0201), "optimism_reported")


if __name__ == "__main__":
    unittest.main()
