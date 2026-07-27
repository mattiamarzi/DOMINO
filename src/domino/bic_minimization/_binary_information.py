"""Shared optimized machinery for binary information criteria."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Collection
from copy import copy
from typing import Dict, Optional, Tuple, Union

import networkx as nx
import numpy as np

from ..ergms_solvers.binary_solvers import solve_dcSBM_iterative, solve_UBCM_iterative
from ..leiden.leiden_engine import LeidenEngine, macro_merge_partition
from ..leiden.partitions_functions import Partition
from ..utils.constants import (
    EPS,
    MAX_IT_DEFAULT,
    PATIENCE_DEFAULT,
    TOL_DCSBM,
)
from ..utils.repro import configure_logging
from ._quality_utils import (
    _block_stats_after_move,
    _block_totals,
    _is_noop_move,
    _labels_after_move,
    _move_key,
    _moved_rows,
    _part2array_flattened,
    _resolve_modularity_initial_partition,
)
from .binary_bic import _build_L_obs, _chi_from_partition_and_x

SBMScore = Callable[[int, np.ndarray, np.ndarray], float]
DCScore = Callable[[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]], float]


class BinarySBMInformationQuality:
    """Cached Leiden quality for a block-statistic binary criterion."""

    def __init__(self, adj: np.ndarray, score: SBMScore):
        self.adj = adj
        self.score = score
        self._current_score: Optional[float] = None
        self._current_labels: Optional[np.ndarray] = None
        self._current_edge_counts: Optional[np.ndarray] = None
        self._current_sizes: Optional[np.ndarray] = None
        self._active_partition: Optional[Partition] = None
        self._pending_scores: Dict[Tuple[int, int], float] = {}

    def __call__(self, part: Partition) -> float:
        labels = _part2array_flattened(part, self.adj.shape[0])
        n_blocks = int(labels.max()) + 1
        sizes = np.bincount(labels, minlength=n_blocks)
        counts = _block_totals(self.adj, labels, n_blocks)
        return -self.score(self.adj.shape[0], counts, sizes)

    def _reset_cache(self, part: Partition) -> None:
        self._current_labels = _part2array_flattened(part, self.adj.shape[0])
        n_blocks = int(self._current_labels.max()) + 1
        self._current_sizes = np.bincount(self._current_labels, minlength=n_blocks)
        self._current_edge_counts = _block_totals(
            self.adj, self._current_labels, n_blocks
        )
        self._current_score = -self.score(
            self.adj.shape[0], self._current_edge_counts, self._current_sizes
        )
        self._active_partition = part
        self._pending_scores.clear()

    def _candidate_state(
        self, part: Partition, node: int, target: Collection[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self._current_labels is not None
        assert self._current_edge_counts is not None
        assert self._current_sizes is not None
        source_block = int(part._node2block[node])
        target_block = (
            int(part._node2block[next(iter(target))]) if target else len(part)
        )
        return _block_stats_after_move(
            self.adj,
            self._current_labels,
            self._current_edge_counts,
            self._current_sizes,
            _moved_rows(part, node),
            source_block,
            target_block,
        )

    def prepare(self, _graph: nx.Graph, part: Partition) -> None:
        self._reset_cache(part)

    def delta(self, part: Partition, node: int, target: Collection[int]) -> float:
        if _is_noop_move(part, node, target):
            return 0.0
        if self._active_partition is not part or self._current_score is None:
            self._reset_cache(part)
        assert self._current_score is not None
        counts, sizes = self._candidate_state(part, node, target)
        candidate = -self.score(self.adj.shape[0], counts, sizes)
        self._pending_scores[_move_key(part, node, target)] = candidate
        return candidate - self._current_score

    def apply_move(
        self, part: Partition, node: int, target: Collection[int]
    ) -> None:
        key = _move_key(part, node, target)
        candidate = self._pending_scores.get(key)
        if self._current_labels is None:
            self._reset_cache(part)
        assert self._current_labels is not None
        self._current_edge_counts, self._current_sizes = self._candidate_state(
            part, node, target
        )
        self._current_labels = _labels_after_move(
            part, self._current_labels, node, target
        )
        if candidate is None:
            candidate = -self.score(
                self.adj.shape[0], self._current_edge_counts, self._current_sizes
            )
        self._current_score = candidate
        self._active_partition = part
        self._pending_scores.clear()


class BinaryDCInformationQuality:
    """Cached Leiden quality for a binary degree-corrected criterion."""

    def __init__(self, adj: np.ndarray, xs: np.ndarray, score: DCScore):
        self.adj = adj
        self.xs = xs
        self.score = score
        self._current_score: Optional[float] = None
        self._current_labels: Optional[np.ndarray] = None
        self._active_partition: Optional[Partition] = None
        self._pending_scores: Dict[Tuple[int, int], float] = {}

    def __call__(self, part: Partition) -> float:
        labels = _part2array_flattened(part, self.adj.shape[0])
        return -self.score(self.adj, self.xs, labels, None)

    def _reset_cache(self, part: Partition) -> None:
        self._current_labels = _part2array_flattened(part, self.adj.shape[0])
        self._current_score = -self.score(
            self.adj, self.xs, self._current_labels, None
        )
        self._active_partition = part
        self._pending_scores.clear()

    def prepare(self, _graph: nx.Graph, part: Partition) -> None:
        self._reset_cache(part)

    def delta(self, part: Partition, node: int, target: Collection[int]) -> float:
        if _is_noop_move(part, node, target):
            return 0.0
        if self._active_partition is not part or self._current_score is None:
            self._reset_cache(part)
        assert self._current_labels is not None
        assert self._current_score is not None
        labels = _labels_after_move(part, self._current_labels, node, target)
        candidate = -self.score(self.adj, self.xs, labels, None)
        self._pending_scores[_move_key(part, node, target)] = candidate
        return candidate - self._current_score

    def apply_move(
        self, part: Partition, node: int, target: Collection[int]
    ) -> None:
        key = _move_key(part, node, target)
        candidate = self._pending_scores.get(key)
        if self._current_labels is None:
            self._reset_cache(part)
        assert self._current_labels is not None
        self._current_labels = _labels_after_move(
            part, self._current_labels, node, target
        )
        if candidate is None:
            candidate = -self.score(self.adj, self.xs, self._current_labels, None)
        self._current_score = candidate
        self._active_partition = part
        self._pending_scores.clear()


def _labels(part: Partition, n_nodes: int) -> np.ndarray:
    return _part2array_flattened(part, n_nodes)


def run_sbm_information(
    graph: nx.Graph,
    adj: np.ndarray,
    score: SBMScore,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Run the common multi-pass Leiden workflow for an SBM criterion."""
    initial_partition = _resolve_modularity_initial_partition(graph, initial_partition)
    quality = BinarySBMInformationQuality(adj, score)
    part = LeidenEngine.run(
        graph,
        quality,
        initial_partition,
        random_state=random_state,
        verbose=verbose,
    )
    if do_macro_merge:
        part = macro_merge_partition(part, quality)
    flat = part.flatten()
    best_part = copy(flat)
    best_score = -quality(flat)

    for _ in range(max_outer):
        next_part = LeidenEngine.run(
            graph,
            quality,
            flat,
            random_state=random_state,
            verbose=verbose,
        )
        if do_macro_merge:
            next_part = macro_merge_partition(next_part, quality)
        next_flat = next_part.flatten()
        if next_flat == flat:
            break
        current_score = -quality(next_flat)
        if current_score < best_score:
            best_part, best_score = copy(next_flat), current_score
        flat = next_flat
    return best_part, best_score


def _fit_joint_dcsbm(
    adj: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit all dcSBM parameters and return x, chi, and residual norm."""
    n_nodes = adj.shape[0]
    n_blocks = int(labels.max()) + 1
    degrees = adj.sum(axis=1)
    counts = _build_L_obs(adj, labels)
    block_pairs = [(r, s) for r in range(n_blocks) for s in range(r, n_blocks)]
    x0 = (
        degrees / math.sqrt(2.0 * counts.sum())
        if counts.sum() > 0
        else np.maximum(degrees, EPS)
    )
    initial = np.concatenate([x0, np.ones(len(block_pairs))])
    solution, residual_norm = solve_dcSBM_iterative(
        k=degrees,
        c=labels,
        L_obs=counts,
        u_init=initial,
        method="lm",
        tol=TOL_DCSBM,
        max_iter=MAX_IT_DEFAULT,
        patience=PATIENCE_DEFAULT,
        verbose=False,
    )
    chi = np.zeros((n_blocks, n_blocks))
    for index, (r, s) in enumerate(block_pairs):
        chi[r, s] = chi[s, r] = solution[n_nodes + index]
    return solution[:n_nodes], chi, residual_norm


def run_dc_information(
    graph: nx.Graph,
    adj: np.ndarray,
    score: DCScore,
    logger: logging.Logger,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    fix_x_ubcm: bool = True,
    integrated_affinities: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Run the common fixed-x or jointly fitted dcSBM workflow.

    When ``integrated_affinities`` is true, the score marginalizes the block
    affinities and receives ``None`` instead of point estimates. This mode
    requires quenched UBCM fitnesses and skips the post-hoc joint fit.
    """
    if integrated_affinities and not fix_x_ubcm:
        raise ValueError("Integrated affinities require quenched UBCM fitnesses.")
    initial_partition = _resolve_modularity_initial_partition(graph, initial_partition)
    if verbose:
        configure_logging(verbose=bool(verbose))
    degrees = adj.sum(axis=1)
    edge_count = adj.sum() / 2.0
    x0 = (
        degrees / math.sqrt(2.0 * edge_count)
        if edge_count > 0
        else np.maximum(degrees, EPS)
    )
    xs, _ = solve_UBCM_iterative(degrees, x0)

    quality = BinaryDCInformationQuality(adj, xs, score)
    part = LeidenEngine.run(
        graph,
        quality,
        initial_partition,
        random_state=random_state,
        verbose=verbose,
    )
    if do_macro_merge:
        part = macro_merge_partition(part, quality)
    flat = part.flatten()
    best_part = copy(flat)
    best_score = float("inf")

    for _ in range(max_outer):
        labels = _labels(flat, adj.shape[0])
        if fix_x_ubcm:
            xs_ref = xs
            chi_ref = (
                None
                if integrated_affinities
                else _chi_from_partition_and_x(adj, labels, xs_ref)
            )
        else:
            xs_ref, chi_ref, _ = _fit_joint_dcsbm(adj, labels)
        current_score = score(adj, xs_ref, labels, chi_ref)
        if current_score < best_score:
            best_part, best_score = copy(flat), current_score

        quality = BinaryDCInformationQuality(adj, xs_ref, score)
        next_part = LeidenEngine.run(
            graph,
            quality,
            flat,
            random_state=random_state,
            verbose=verbose,
        )
        if do_macro_merge:
            next_part = macro_merge_partition(next_part, quality)
        next_flat = next_part.flatten()
        if next_flat == flat:
            break
        flat = next_flat
        xs = xs_ref

    if fix_x_ubcm and not integrated_affinities:
        final_labels = _labels(best_part, adj.shape[0])
        x_hat, chi_hat, residual_norm = _fit_joint_dcsbm(adj, final_labels)
        if residual_norm < TOL_DCSBM:
            best_score = score(adj, x_hat, final_labels, chi_hat)
        else:
            logger.warning(
                "Post-hoc dcSBM solver did not converge; keeping fixed-x score %.2f.",
                best_score,
            )
    return best_part, best_score
