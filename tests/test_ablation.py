"""Independent checks of paired ablation semantics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from src.ablation import _evaluate_batch, effects, evaluate, propose, run, search, run_seed
from src.model import msls_g


class AblationTest(unittest.TestCase):
    def test_sequential_counts_only_surviving_proposals(self):
        points = np.array([[0.], [5.], [10.], [10.], [10.], [10.], [10.]])
        centers = np.array([[0.]])
        distances = cdist(points, centers, "sqeuclidean")
        _, _, accepts, effective = _evaluate_batch(points, centers, distances, points[1:3], "S")
        self.assertEqual((accepts, effective), (2, 1))

    def test_repeated_initial_columns(self):
        points = np.arange(4.).reshape(-1, 1)
        centers = np.zeros((2, 1))
        distances = cdist(points, centers, "sqeuclidean")
        for strategy in "JS":
            _, _, _, effective = _evaluate_batch(points, centers, distances, points[-1:], strategy)
            self.assertEqual(effective, 1)

    def test_rerun_invalidates_only_derived_files(self):
        points = np.random.default_rng(1).normal(size=(512, 2))
        with TemporaryDirectory() as tmp, patch("src.ablation.DATASETS", {"tiny": 7}), \
                patch("src.ablation.download_data"), patch("src.ablation.load_features",
                                                            return_value=(points, {})):
            folder = Path(tmp) / "ablation" / "smoke"
            folder.mkdir(parents=True)
            for name in ("summary.csv", "convergence.png", "notes.txt"):
                (folder / name).touch()
            run("smoke", tmp, tmp)
            self.assertTrue((folder / "run.json").exists())
            self.assertTrue((folder / "notes.txt").exists())
            self.assertFalse((folder / "summary.csv").exists())
            self.assertFalse((folder / "convergence.png").exists())

    def setUp(self):
        self.x = np.random.default_rng(31).normal(size=(110, 3))
        self.c = self.x[:9].copy()
        self.draws = np.random.default_rng(44).random((12, 7))

    def test_dj_reproduces_original(self):
        ref = msls_g(self.x, self.c, 7, 12, seed=44)
        state, rows, _ = search(self.x, self.c, self.draws, "DJ", [0, 10])
        np.testing.assert_array_equal(state, ref.centers)
        np.testing.assert_allclose([r["cost"] for r in rows], ref.costs[1:])

    def test_single_candidate_equivalence(self):
        for sampling in "DU":
            joint, _, pairs = search(self.x, self.c, self.draws[:, :1], sampling + "J", range(12))
            seq, _, _ = search(self.x, self.c, self.draws[:, :1], sampling + "S", [])
            np.testing.assert_array_equal(joint, seq)
            self.assertTrue(all(r["delta"] == 0 for r in pairs))

    def test_sequential_is_frozen_and_matches_direct_exchanges(self):
        current = self.c.copy()
        nearest = cdist(self.x, current, "sqeuclidean").min(axis=1)
        batch = propose(self.x, nearest, self.draws[0], "D")
        with patch("src.ablation.propose", wraps=propose) as sampler:
            state, _, _ = search(self.x, self.c, self.draws[:1], "DS", [0])
            self.assertEqual(sampler.call_count, 1)
        for point in batch:
            pool = np.vstack((current, point))
            options = [np.delete(pool, i, axis=0) for i in range(len(pool))]
            current = min(options, key=lambda c: cdist(self.x, c, "sqeuclidean").min(axis=1).sum())
        np.testing.assert_array_equal(state, current)

    def test_duplicate_draws_and_positive_support(self):
        points = np.array([[0.], [1.], [1.], [4.]])
        nearest = np.array([0., 1., 1., 16.])
        draws = np.array([0.5, 0., 0.99, 0.5])
        np.testing.assert_array_equal(propose(points, nearest, draws, "U"), [[1.], [4.]])
        np.testing.assert_array_equal(propose(points, nearest, draws, "D"), [[4.], [1.]])

    def test_no_mutation_and_replay(self):
        distances = cdist(self.x, self.c, "sqeuclidean")
        batch = self.x[10:17].copy()
        for strategy in "JS":
            evaluate(self.x, self.c, distances, batch, strategy)
            np.testing.assert_array_equal(self.c, self.x[:9])
            np.testing.assert_array_equal(batch, self.x[10:17])
            np.testing.assert_array_equal(distances, cdist(self.x, self.c, "sqeuclidean"))

    def test_reproducible_monotone_traces(self):
        for variant in ("DJ", "DS", "UJ", "US"):
            state, rows, pairs = search(self.x, self.c, self.draws, variant, [0, 2])
            replay, _, _ = search(self.x, self.c, self.draws, variant, [])
            np.testing.assert_array_equal(state, replay)
            self.assertEqual(state.shape, self.c.shape)
            self.assertTrue(all(0 <= r["effective"] <= r["unique"] <= 7 for r in rows))
            self.assertTrue(np.all(np.diff([1.] + [r["normalized"] for r in rows]) <= 0))
            for pair in pairs:
                key = "joint" if variant[1] == "J" else "sequential"
                self.assertEqual(pair[key], rows[pair["state"]]["cost"])

    def test_zero_cost(self):
        for variant in ("DJ", "DS", "UJ", "US"):
            state, rows, _ = search(self.c, self.c, self.draws, variant, [0])
            np.testing.assert_array_equal(state, self.c)
            self.assertTrue(all(r["cost"] == r["effective"] == 0 for r in rows))

    def test_factorial_signs(self):
        self.assertEqual(effects(dict(DJ=1, DS=4, UJ=5, US=6)),
                         dict(sampling=3, joint=2, interaction=2))

    def test_shared_baseline_and_matched_state(self):
        result = run_seed(self.x, None, np.arange(110), 9, 2026, 3, 2, [0])
        self.assertEqual(result["endpoints"].initial.nunique(), 1)
        pairs = result["matched"].set_index("variant")
        for sampling in "DU":
            np.testing.assert_allclose(pairs.loc[sampling+"J"], pairs.loc[sampling+"S"])
