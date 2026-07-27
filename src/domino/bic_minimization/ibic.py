"""Experimental pointwise-Fisher criteria for binary community detection.

These criteria overfragment the G10 benchmark and are retained for manuscript
reproduction rather than recommended community detection.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Optional, Tuple, Union

import networkx as nx
import numpy as np
from numba import njit

from ..leiden.partitions_functions import Partition
from ._binary_information import (
    BinaryDCInformationQuality,
    BinarySBMInformationQuality,
    run_dc_information,
    run_sbm_information,
)
from .binary_bic import _chi_from_partition_and_x, _sbm_loglik_from_stats

logger = logging.getLogger("domino.bic.ibic")


@njit(cache=True, fastmath=True)
def _ibic_sbm_from_stats(
    n_nodes: int, edge_counts: np.ndarray, block_sizes: np.ndarray
) -> float:
    """Evaluate the boundary-regularized pointwise-Fisher SBM criterion."""
    criterion = -2.0 * _sbm_loglik_from_stats(edge_counts, block_sizes)
    total_volume = n_nodes * (n_nodes - 1) / 2.0
    bic_penalty = math.log(total_volume / (2.0 * math.pi))
    for r, nr in enumerate(block_sizes):
        for s in range(r, block_sizes.size):
            ns = block_sizes[s]
            volume = nr * (nr - 1) / 2.0 if r == s else nr * ns
            if volume <= 0:
                continue
            links = edge_counts[r, s]
            if links == 0 or links == volume:
                criterion += bic_penalty
            else:
                variance = links * (1.0 - links / volume)
                criterion += math.log(variance / (2.0 * math.pi))
    return criterion


@njit(cache=True, fastmath=True)
def _dc_loglik_and_block_variances(
    adj: np.ndarray, xs: np.ndarray, labels: np.ndarray, chi: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute dcSBM likelihood, Fisher variances, and link counts."""
    n_nodes = adj.shape[0]
    n_blocks = int(labels.max()) + 1
    variances = np.zeros((n_blocks, n_blocks))
    edge_counts = np.zeros((n_blocks, n_blocks))
    log_likelihood = 0.0
    for i in range(n_nodes):
        xi = xs[i]
        ci = labels[i]
        for j in range(i + 1, n_nodes):
            cj = labels[j]
            z = xi * xs[j] * chi[ci, cj]
            probability = z / (1.0 + z)
            if adj[i, j]:
                if probability > 0.0:
                    log_likelihood += math.log(probability)
            elif probability < 1.0:
                log_likelihood += math.log(1.0 - probability)
            r = min(ci, cj)
            s = max(ci, cj)
            variances[r, s] += probability * (1.0 - probability)
            if adj[i, j]:
                edge_counts[r, s] += 1.0
    return log_likelihood, variances, edge_counts


def _ibic_dcsbm_from_labels(
    adj: np.ndarray,
    xs: np.ndarray,
    labels: np.ndarray,
    chi: Optional[np.ndarray] = None,
) -> float:
    """Evaluate the boundary-regularized pointwise-Fisher dcSBM criterion."""
    n_nodes = adj.shape[0]
    n_blocks = int(labels.max()) + 1
    if chi is None:
        chi = _chi_from_partition_and_x(adj, labels, xs)
    log_likelihood, variances, edge_counts = _dc_loglik_and_block_variances(
        adj, xs, labels, chi
    )
    block_sizes = np.bincount(labels, minlength=n_blocks)
    criterion = -2.0 * log_likelihood
    total_volume = n_nodes * (n_nodes - 1) / 2.0
    bic_penalty = math.log(total_volume / (2.0 * math.pi))
    for r, nr in enumerate(block_sizes):
        for s in range(r, n_blocks):
            ns = block_sizes[s]
            volume = nr * (nr - 1) / 2.0 if r == s else nr * ns
            if volume <= 0:
                continue
            links = edge_counts[r, s]
            if links == 0 or links == volume:
                criterion += bic_penalty
            else:
                variance = variances[r, s]
                criterion += math.log(variance / (2.0 * math.pi))
    return criterion + n_nodes * bic_penalty


class IBICSBMQuality(BinarySBMInformationQuality):
    """Leiden quality equal to minus the pointwise-Fisher SBM criterion."""

    def __init__(self, adj: np.ndarray):
        super().__init__(adj, _ibic_sbm_from_stats)


class IBICDCSBMQuality(BinaryDCInformationQuality):
    """Leiden quality equal to minus the pointwise-Fisher dcSBM criterion."""

    def __init__(self, adj: np.ndarray, xs: np.ndarray):
        super().__init__(adj, xs, _ibic_dcsbm_from_labels)


def iterative_leiden_ibic_SBM(
    G: nx.Graph,
    A: np.ndarray,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Minimize the binary SBM pointwise-Fisher criterion with Leiden."""
    return run_sbm_information(
        G,
        A,
        _ibic_sbm_from_stats,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        random_state=random_state,
        verbose=verbose,
    )


def iterative_leiden_ibic_dcSBM(
    G: nx.Graph,
    A: np.ndarray,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    fix_x_ubcm: bool = True,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Minimize the binary dcSBM pointwise-Fisher criterion with Leiden."""
    return run_dc_information(
        G,
        A,
        _ibic_dcsbm_from_labels,
        logger,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        fix_x_ubcm=fix_x_ubcm,
        random_state=random_state,
        verbose=verbose,
    )
