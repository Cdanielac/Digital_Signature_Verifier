import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from Model.src.inner_validation import select_epoch
from Model.src.train_inner import check_models_dir, train_with_inner_validation


class TinySiamese(nn.Module):
    """Minimal stand-in with the same parameter naming as SiameseResNet (backbone / fc)."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 4, 3, stride=4), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(4, 8)

    def forward_once(self, x):
        return F.normalize(self.fc(self.backbone(x)), p=2, dim=1)

    def forward(self, x1, x2):
        return self.forward_once(x1), self.forward_once(x2)


def _make_pairs(base, tag, n_pairs, rng):
    """Creates tiny PNGs and a pairs DataFrame mixing genuine, skilled and external negatives."""
    rows = []
    for i in range(n_pairs):
        paths = []
        folder = os.path.join(base, f"{tag}_{i}")
        os.makedirs(folder, exist_ok=True)
        for name in ("genuina_a", "genuina_b", "falsa_a"):
            path = os.path.join(folder, f"{name}.png")
            Image.fromarray(rng.randint(0, 255, (16, 16, 3), dtype=np.uint8)).save(path)
            paths.append(path)
        rows.append([paths[0], paths[1], 1])
        rows.append([paths[0], paths[2], 0])
    return pd.DataFrame(rows, columns=["img1", "img2", "label"])


class TrainWithInnerValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        rng = np.random.RandomState(0)
        cls.train = _make_pairs(cls._tmp.name, "tr", 4, rng)
        cls.val = _make_pairs(cls._tmp.name, "va", 3, rng)
        cls.test = _make_pairs(cls._tmp.name, "te", 3, rng)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run(self, models_dir, epochs=4, patience=2):
        torch.manual_seed(0)
        return train_with_inner_validation(
            self.train, self.val, self.test, device="cpu", epochs=epochs, patience=patience,
            batch_size=4, fold=3, models_dir=models_dir, model_factory=TinySiamese)

    def test_history_has_one_entry_per_epoch_with_val_and_test_metrics(self):
        with tempfile.TemporaryDirectory() as models_dir:
            result = self._run(models_dir)
        self.assertEqual(len(result["history"]), 4)
        for i, row in enumerate(result["history"], start=1):
            self.assertEqual(row["epoch"], i)
            for key in ("loss", "val_auc", "val_eer", "val_thr", "test_auc", "test_eer", "test_thr"):
                self.assertIn(key, row)

    def test_selected_epochs_match_select_epoch_on_both_curves(self):
        with tempfile.TemporaryDirectory() as models_dir:
            result = self._run(models_dir)
        history = result["history"]
        self.assertEqual((result["val_best_idx"], result["val_stop_idx"]),
                         select_epoch([r["val_auc"] for r in history], patience=2))
        self.assertEqual((result["test_best_idx"], result["test_stop_idx"]),
                         select_epoch([r["test_auc"] for r in history], patience=2))

    def test_checkpoint_saved_and_selected_test_scores_cover_every_test_pair(self):
        with tempfile.TemporaryDirectory() as models_dir:
            result = self._run(models_dir)
            self.assertTrue(os.path.isfile(os.path.join(models_dir, "siamese_resnet_fold3.pth")))
        scores = result["val_selected"]
        n_test = len(self.test)
        self.assertEqual(len(scores["dists"]), n_test)
        self.assertEqual(len(scores["labels"]), n_test)
        self.assertEqual(len(scores["skilled"]), n_test)
        self.assertEqual(int(sum(scores["skilled"])), 3)  # one genuina-falsa negative per test triple
        self.assertEqual(scores["val_thr"], result["history"][result["val_best_idx"]]["val_thr"])

    def test_trains_all_epochs_even_after_val_stop(self):
        with tempfile.TemporaryDirectory() as models_dir:
            result = self._run(models_dir, epochs=6, patience=1)
        self.assertEqual(len(result["history"]), 6)
        self.assertLessEqual(result["val_stop_idx"], 5)

    def test_refuses_exp8_models_dir(self):
        with self.assertRaises(ValueError):
            check_models_dir("Model/models")
        with self.assertRaises(ValueError):
            check_models_dir(os.path.join("Model", "models") + os.sep)
        check_models_dir("Model/models/sensitivity")  # does not raise


if __name__ == "__main__":
    unittest.main()
