"""Conjugate-prior marginal likelihoods for binary SBM community detection."""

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

logger = logging.getLogger("domino.bic.conjugate")


@njit(cache=True, fastmath=True)
def _conjugate_sbm_from_stats(
    _n_nodes: int, edge_counts: np.ndarray, block_sizes: np.ndarray
) -> float:
    """Return minus twice the SBM log-evidence under independent Beta(1, 1) priors."""
    log_evidence = 0.0
    for r, nr in enumerate(block_sizes):
        for s in range(r, block_sizes.size):
            ns = block_sizes[s]
            volume = nr * (nr - 1) / 2.0 if r == s else nr * ns
            links = edge_counts[r, s]
            log_evidence += math.lgamma(links + 1.0)
            log_evidence += math.lgamma(volume - links + 1.0)
            log_evidence -= math.lgamma(volume + 2.0)
    return -2.0 * log_evidence


@njit(cache=True, fastmath=True)
def _conjugate_dcsbm_kernel(
    adj: np.ndarray,
    xs: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Return minus twice the dcSBM evidence under Gamma(1, 1) affinities."""
    n_nodes = adj.shape[0]
    n_blocks = int(labels.max()) + 1
    edge_counts = np.zeros((n_blocks, n_blocks))
    fitness_sums = np.zeros((n_blocks, n_blocks))
    log_evidence = 0.0

    for i in range(n_nodes):
        xi = xs[i]
        ci = labels[i]
        for j in range(i + 1, n_nodes):
            cj = labels[j]
            fitness_product = xi * xs[j]
            r = min(ci, cj)
            s = max(ci, cj)
            fitness_sums[r, s] += fitness_product
            if adj[i, j] != 0:
                if fitness_product <= 0.0:
                    return math.inf
                edge_counts[r, s] += 1.0
                log_evidence += math.log(fitness_product)

    for r in range(n_blocks):
        for s in range(r, n_blocks):
            links = edge_counts[r, s]
            log_evidence += math.lgamma(links + 1.0)
            log_evidence -= (links + 1.0) * math.log(fitness_sums[r, s] + 1.0)
    return -2.0 * log_evidence


def _conjugate_dcsbm_from_labels(
    adj: np.ndarray,
    xs: np.ndarray,
    labels: np.ndarray,
    _chi: Optional[np.ndarray] = None,
) -> float:
    """Evaluate the quenched dcSBM evidence with Gamma(1, 1) affinities."""
    return _conjugate_dcsbm_kernel(adj, xs, labels)


class ConjugateSBMQuality(BinarySBMInformationQuality):
    """Leiden quality equal to twice the SBM conjugate-prior log-evidence."""

    def __init__(self, adj: np.ndarray):
        super().__init__(adj, _conjugate_sbm_from_stats)


class ConjugateDCSBMQuality(BinaryDCInformationQuality):
    """Leiden quality equal to twice the dcSBM conjugate-prior log-evidence."""

    def __init__(self, adj: np.ndarray, xs: np.ndarray):
        super().__init__(adj, xs, _conjugate_dcsbm_from_labels)


def iterative_leiden_conjugate_SBM(
    G: nx.Graph,
    A: np.ndarray,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Minimize minus twice the binary SBM Beta(1, 1) log-evidence."""
    return run_sbm_information(
        G,
        A,
        _conjugate_sbm_from_stats,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        random_state=random_state,
        verbose=verbose,
    )


def iterative_leiden_conjugate_dcSBM(
    G: nx.Graph,
    A: np.ndarray,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Minimize the quenched dcSBM Gamma-prior negative twice log-evidence.

    Independent Gamma(1, 1) priors are assigned to every block affinity. The
    node fitnesses are fixed by the UBCM and the affinities are integrated out.
    """
    return run_dc_information(
        G,
        A,
        _conjugate_dcsbm_from_labels,
        logger,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        fix_x_ubcm=True,
        integrated_affinities=True,
        random_state=random_state,
        verbose=verbose,
    )
