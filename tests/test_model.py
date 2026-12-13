"""Small numerical checks for the independent local-search implementation."""

import unittest

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.model import _greedy_survivors, kmeans_plusplus, lloyd, msls_g


class ModelTest(unittest.TestCase):
    def test_seeding_matches_direct_squared_distances(self):
        points = np.arange(30, dtype=float).reshape(15, 2)
        for seed in range(10):
            rng = np.random.default_rng(seed)
            chosen = [rng.integers(len(points))]
            for _ in range(5):
                delta = points[:, None, :] - points[chosen]
                weights = (delta ** 2).sum(axis=2).min(axis=1)
                chosen.append(rng.choice(len(points), p=weights / weights.sum()))
            np.testing.assert_array_equal(kmeans_plusplus(points, 6, seed=seed), points[chosen])

    def test_single_swap_matches_exhaustive_exchange(self):
        points = np.random.default_rng(17).normal(size=(80, 3))
        initial = points[:5]
        centers = initial.copy()
        rng = np.random.default_rng(3)
        expected = []
        for _ in range(20):
            weights = cdist(points, centers, "sqeuclidean").min(axis=1)
            candidate = points[rng.choice(len(points), p=weights / weights.sum())]
            pool = np.vstack([centers, candidate])
            options = [np.delete(pool, i, axis=0) for i in range(len(pool))]
            costs = [cdist(points, option, "sqeuclidean").min(axis=1).sum() for option in options]
            if min(costs) < weights.sum():
                centers = options[np.argmin(costs)]
            expected.append(min(costs))
        run = msls_g(points, initial, 1, 20, seed=3)
        np.testing.assert_allclose(run.costs[1:], expected, rtol=1e-12)

    def test_duplicate_proposals_preserve_center_count(self):
        points = np.array([[0.], [1.], [2.], [20.]])
        run = msls_g(points, points[:3], 3, 1, seed=9)
        self.assertEqual(len(np.unique(run.centers, axis=0)), 3)
        self.assertEqual(run.costs[-1], 1)

    def test_lloyd_matches_sklearn_at_each_iteration(self):
        points = np.random.default_rng(42).normal(size=(300, 4))
        initial = points[:6]
        run = lloyd(points, initial, 10)
        with threadpool_limits(limits=1):
            for step in range(1, 11):
                reference = KMeans(n_clusters=6, init=initial, n_init=1, max_iter=step,
                                   tol=0, algorithm="lloyd").fit(points)
                np.testing.assert_allclose(run.costs[step], reference.inertia_, rtol=1e-10)

    def test_cached_rank_matches_direct_deletion(self):
        rng = np.random.default_rng(21)
        for width in range(2, 16):
            for keep in range(1, width):
                # Discrete distances deliberately exercise ties and skipped ranks.
                distances = rng.integers(0, 50, (71, width)).astype(float)
                remaining = list(range(width))
                for _ in range(width - keep):
                    costs = {
                        center: distances[:, [i for i in remaining if i != center]].min(axis=1).sum()
                        for center in remaining
                    }
                    remaining.remove(min(costs, key=costs.get))
                np.testing.assert_array_equal(_greedy_survivors(distances, width - keep), remaining)

    def test_greedy_deletion_chapter_three_example(self):
        points = np.array([0, 2, 5, 6, 8, 12, 30]).reshape(-1, 1)
        pool = np.array([5, 12, 30, 0, 8]).reshape(-1, 1)
        distances = cdist(points, pool, metric="sqeuclidean")
        survivors = _greedy_survivors(distances, 2)
        np.testing.assert_array_equal(survivors, [0, 1, 2])
        self.assertEqual(distances[:, survivors].min(axis=1).sum(), 44)
        self.assertEqual(distances[:, [2, 3, 4]].min(axis=1).sum(), 33)

    def test_costs_do_not_increase_and_center_count_stays_fixed(self):
        points = np.array([0, 0, 1, 1, 4, 4, 8, 8, 12, 12]).reshape(-1, 1)
        centers = kmeans_plusplus(points, 3, seed=21)
        np.testing.assert_array_equal(kmeans_plusplus(points, 3, seed=21), centers)
        for p in (1, 2, 3):
            swap_run = msls_g(points, centers, p, 25, seed=1)
            self.assertEqual(swap_run.centers.shape, (3, 1))
            self.assertTrue(np.all(np.diff(swap_run.costs) <= 0))
            np.testing.assert_array_equal(swap_run.accepted, np.diff(swap_run.costs) < 0)
            lloyd_run = lloyd(points, swap_run.centers, 10)
            self.assertTrue(np.all(np.diff(lloyd_run.costs) <= 1e-12))

    def test_zero_cost_and_empty_clusters(self):
        points = np.ones((10, 2))
        centers = kmeans_plusplus(points, 4, seed=1)
        self.assertEqual(centers.shape, (4, 2))
        np.testing.assert_array_equal(msls_g(points, centers, 3, 3, seed=2).costs, np.zeros(4))
        np.testing.assert_array_equal(lloyd(points, centers, 3).costs, np.zeros(4))

    def test_checkpoint_matches_a_run_stopped_at_that_round(self):
        points = np.random.default_rng(12).normal(size=(200, 3))
        centers = kmeans_plusplus(points, 5, seed=12)
        stopped = msls_g(points, centers, 3, 15, seed=21)
        complete = msls_g(points, centers, 3, 50, seed=21, checkpoint_steps=(15,))
        np.testing.assert_array_equal(complete.checkpoints[15], stopped.centers)
        np.testing.assert_array_equal(complete.costs[:16], stopped.costs)
