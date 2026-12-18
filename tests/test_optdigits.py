"""Check the paired budgets and use of evaluation labels."""

import unittest

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from src.model import kmeans_plusplus, msls_g
from src.optdigits import compare_seed


class OptdigitsTest(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(51).normal(size=(96, 6))
        self.labels = np.arange(96) % 8

    def compare(self, labels):
        rows = compare_seed(self.points, labels, np.arange(96), 8, 2026, 4, 3)
        return {row["method"]: row for row in rows}

    def test_checkpoints_match_independent_short_and_long_searches(self):
        rows = self.compare(self.labels)
        self.assertEqual(set(rows), {"KM++", "SSLS-rounds", "SSLS-draws", "MSLS-G"})
        initial = kmeans_plusplus(self.points, 8, seed=2026)
        for method, p, rounds in (("KM++", 0, 0), ("SSLS-rounds", 1, 4),
                                  ("SSLS-draws", 1, 28), ("MSLS-G", 7, 4)):
            row = rows[method]
            self.assertEqual((row["p"], row["rounds"], row["draws"]), (p, rounds, p * rounds))
            centers = initial
            if p:
                centers = msls_g(self.points, initial, p, rounds, seed=[2026, p]).centers
            distances = cdist(self.points, centers, "sqeuclidean")
            self.assertAlmostEqual(row["before_lloyd"], distances.min(axis=1).sum())
            for _ in range(3):
                labels = distances.argmin(axis=1)
                centers = np.array([self.points[labels == j].mean(axis=0) if np.any(labels == j)
                                    else c for j, c in enumerate(centers)])
                distances = cdist(self.points, centers, "sqeuclidean")
            self.assertAlmostEqual(row["cost"], distances.min(axis=1).sum())
            self.assertAlmostEqual(row["ari"], adjusted_rand_score(self.labels, distances.argmin(axis=1)))

    def test_labels_have_no_effect_on_fit(self):
        original = self.compare(self.labels)
        shuffled = self.compare(np.random.default_rng(0).permutation(self.labels))
        for method, row in original.items():
            for key in ("initial", "before_lloyd", "cost", "silhouette"):
                self.assertAlmostEqual(row[key], shuffled[method][key])
        self.assertNotEqual(original["KM++"]["ari"], shuffled["KM++"]["ari"])
