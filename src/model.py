"""Euclidean k-means seeding, greedy multi-swaps, and Lloyd updates."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class OptimizationRun:
    """Result of one optimization phase.

    Attributes
    ----------
    centers : numpy.ndarray
        Final (k, d) centers.
    costs : numpy.ndarray
        k-means cost before the first step and after every step.
    seconds : numpy.ndarray
        Wall-clock duration of every step.
    accepted : numpy.ndarray of bool or None
        For local search, whether each proposed swap was accepted.
    checkpoints : dict
        Copies of the centers after the requested steps.
    """

    centers: np.ndarray
    costs: np.ndarray
    seconds: np.ndarray
    accepted: np.ndarray | None = None
    checkpoints: dict[int, np.ndarray] = field(default_factory=dict)


def _matrix(values, name):
    """Return values as a finite, nonempty float64 matrix or raise ValueError."""
    matrix = np.asarray(values, dtype=np.float64, order="C")
    if matrix.ndim != 2 or not all(matrix.shape) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a nonempty, finite, two-dimensional array")
    return matrix


def _distances(points, centers):
    """Return the (n, k) matrix of squared Euclidean distances."""
    return cdist(points, centers, metric="sqeuclidean")


def assign(points, centers):
    """Assign every point to its nearest center.

    Parameters
    ----------
    points : numpy.ndarray
        (n, d) data matrix.
    centers : numpy.ndarray
        (k, d) centers in the same feature space. Ties go to the earlier center.

    Returns
    -------
    labels : numpy.ndarray
        (n,) index of the nearest center for each point.
    distances : numpy.ndarray
        (n,) squared distance to that center. Their sum is the k-means cost.
    """
    distances = _distances(points, centers)
    labels = distances.argmin(axis=1)
    return labels, distances[np.arange(len(points)), labels]


def kmeans_plusplus(points, k, *, seed):
    """Choose k initial centers with k-means++ (D² sampling).

    The first center is a uniformly random row. Each later center is a row
    drawn with probability proportional to its squared distance to the
    nearest chosen center. If that cost reaches zero before k draws, the
    remaining slots are filled from unused rows.

    Parameters
    ----------
    points : array_like
        (n, d) data matrix.
    k : int
        Number of centers, 1 <= k <= n.
    seed : int, numpy.random.Generator or SeedSequence
        Source of randomness. The same seed gives the same centers.

    Returns
    -------
    numpy.ndarray
        (k, d) initial centers, all rows of points.
    """
    points = _matrix(points, "points")
    if not 1 <= k <= len(points):
        raise ValueError("k must be between 1 and the number of rows")

    rng = np.random.default_rng(seed)
    indices = [int(rng.integers(len(points)))]
    nearest = _distances(points, points[indices]).ravel()
    for _ in range(1, k):
        cost = nearest.sum()
        if cost == 0:
            unused = np.setdiff1d(np.arange(len(points)), indices)
            indices.extend(rng.choice(unused, size=k - len(indices), replace=False))
            break
        index = int(rng.choice(len(points), p=nearest / cost))
        indices.append(index)
        np.minimum(nearest, _distances(points, points[[index]]).ravel(), out=nearest)
    return points[indices]


def _greedy_survivors(distances, removals):
    """Greedily delete centers one at a time, as in MSLS-G.

    Each deletion removes the center whose removal increases the cost least,
    given the centers that remain.

    Parameters
    ----------
    distances : numpy.ndarray
        (n, m) squared distances from every point to the m candidate centers.
    removals : int
        Number of centers to delete, 0 < removals < m.

    Returns
    -------
    numpy.ndarray
        Sorted column indices of the m - removals surviving centers.
    """
    # Rank once, then update only rows whose first or second choice was deleted.
    rank = np.argsort(distances, axis=1, kind="stable").astype(np.int32)
    rows = np.arange(distances.shape[0])
    active = np.ones(distances.shape[1], dtype=bool)
    first = rank[:, 0].copy()
    second = rank[:, 1].copy()
    second_rank = np.ones(len(rows), dtype=np.int32)
    loss = distances[rows, second] - distances[rows, first]

    for step in range(removals):
        removal_cost = np.bincount(first, weights=loss, minlength=len(active))
        removal_cost[~active] = np.inf
        removed = removal_cost.argmin()
        active[removed] = False
        if step + 1 == removals:
            break

        affected = np.flatnonzero((first == removed) | (second == removed))
        promoted = affected[first[affected] == removed]
        first[promoted] = second[promoted]
        candidates = affected
        while candidates.size:
            second_rank[candidates] += 1
            second[candidates] = rank[candidates, second_rank[candidates]]
            candidates = candidates[~active[second[candidates]]]
        loss[affected] = distances[affected, second[affected]] - distances[affected, first[affected]]
    return np.flatnonzero(active)


def msls_g(points, initial_centers, p, rounds, *, seed, sampling="d2", checkpoint_steps=()):
    """Run greedy multi-swap local search (MSLS-G). With p=1 this is SSLS.

    In every round, draw p candidate points by D² sampling from the current
    solution, add them to the k centers, greedily delete p centers, and keep
    the new solution only if its cost is strictly lower.

    Parameters
    ----------
    points : array_like
        (n, d) data matrix.
    initial_centers : array_like
        (k, d) starting centers, usually from ``kmeans_plusplus``.
    p : int
        Swap size, 1 <= p <= k.
    rounds : int
        Number of local-search rounds.
    seed : int, numpy.random.Generator or SeedSequence
        Source of randomness for the candidate draws.
    sampling : str
        'd2' (the paper) or 'uniform' over points at positive distance,
        used for the ablation.
    checkpoint_steps : iterable of int
        Rounds after which a copy of the centers is stored.

    Returns
    -------
    OptimizationRun
        Final centers, cost after each round, round durations, accepted
        flags and the requested checkpoints.
    """
    points = _matrix(points, "points")
    centers = _matrix(initial_centers, "initial_centers").copy()
    if not 1 <= p <= len(centers) or rounds < 0:
        raise ValueError("Require 1 <= p <= k and rounds >= 0")
    if sampling not in {"d2", "uniform"}:
        raise ValueError("sampling must be 'd2' or 'uniform'")
    requested = frozenset(checkpoint_steps)
    if not requested.issubset(range(rounds + 1)):
        raise ValueError("Checkpoint steps must be between zero and rounds")
    checkpoints = {0: centers.copy()} if 0 in requested else {}

    rng = np.random.default_rng(seed)
    distances = _distances(points, centers)
    nearest = distances.min(axis=1)
    costs = np.empty(rounds + 1)
    costs[0] = nearest.sum()
    seconds = np.zeros(rounds)
    accepted = np.zeros(rounds, dtype=bool)

    for step in range(rounds):
        start = perf_counter()
        costs[step + 1] = costs[step]
        if costs[step] > 0:
            if sampling == "d2":
                incoming = points[rng.choice(len(points), size=p, p=nearest / costs[step])]
            else:
                incoming = points[rng.choice(np.flatnonzero(nearest > 0), size=p)]
            # Repeated draws of the same location contribute one candidate to the union.
            _, indices = np.unique(incoming, axis=0, return_index=True)
            incoming = incoming[np.sort(indices)]
            pool = np.concatenate((centers, incoming))
            pool_distances = np.column_stack((distances, _distances(points, incoming)))
            survivors = _greedy_survivors(pool_distances, len(incoming))
            trial_distances = np.ascontiguousarray(pool_distances.T[survivors].T)
            trial_nearest = trial_distances.min(axis=1)
            trial_cost = trial_nearest.sum()
            if trial_cost < costs[step]:
                centers = pool[survivors]
                distances, nearest = trial_distances, trial_nearest
                costs[step + 1] = trial_cost
                accepted[step] = True
        seconds[step] = perf_counter() - start
        if step + 1 in requested:
            checkpoints[step + 1] = centers.copy()
    return OptimizationRun(centers, costs, seconds, accepted, checkpoints)


def lloyd(points, initial_centers, rounds):
    """Run exactly rounds iterations of Lloyd's algorithm.

    Each iteration moves every nonempty cluster's center to the mean of its
    points, then reassigns points. Empty clusters keep their previous center.

    Parameters
    ----------
    points : array_like
        (n, d) data matrix.
    initial_centers : array_like
        (k, d) starting centers.
    rounds : int
        Number of updates, rounds >= 0.

    Returns
    -------
    OptimizationRun
        Final centers, cost before and after each update, and the duration
        of each update (relabeling and scoring included).
    """
    points = _matrix(points, "points")
    centers = _matrix(initial_centers, "initial_centers").copy()
    if rounds < 0:
        raise ValueError("rounds must be nonnegative")

    labels, nearest = assign(points, centers)
    costs = np.empty(rounds + 1)
    costs[0] = nearest.sum()
    seconds = np.empty(rounds)
    for step in range(rounds):
        start = perf_counter()
        counts = np.bincount(labels, minlength=len(centers))
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, points)
        nonempty = counts > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty, None]
        labels, nearest = assign(points, centers)
        costs[step + 1] = nearest.sum()
        seconds[step] = perf_counter() - start
    return OptimizationRun(centers, costs, seconds)
