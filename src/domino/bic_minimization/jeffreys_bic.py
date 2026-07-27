"""Jeffreys-prior information criteria for binary SBM community detection."""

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
from .binary_bic import _chi_from_partition_and_x, _dc_loglik, _sbm_loglik_from_stats

logger = logging.getLogger("domino.bic.jeffreys")


@njit(cache=True, fastmath=True)
def _log_positive_volumes(block_sizes: np.ndarray) -> float:
    """Return the finite log-volume contributions of unordered block pairs."""
    log_volumes = 0.0
    for r, nr in enumerate(block_sizes):
        for s in range(r, block_sizes.size):
            ns = block_sizes[s]
            volume = nr * (nr - 1) / 2.0 if r == s else nr * ns
            if volume > 0:
                log_volumes += math.log(volume)
    return log_volumes


@njit(cache=True, fastmath=True)
def _jeffreys_sbm_from_stats(
    _n_nodes: int, edge_counts: np.ndarray, block_sizes: np.ndarray
) -> float:
    """Evaluate the Jeffreys-prior criterion from SBM sufficient statistics."""
    n_blocks = block_sizes.size
    log_volumes = _log_positive_volumes(block_sizes)
    log_likelihood = _sbm_loglik_from_stats(edge_counts, block_sizes)
    return (
        -2.0 * log_likelihood
        + log_volumes
        + n_blocks * (n_blocks + 1) / 2.0 * math.log(math.pi / 2.0)
    )


def _jeffreys_dcsbm_from_labels(
    adj: np.ndarray,
    xs: np.ndarray,
    labels: np.ndarray,
    chi: Optional[np.ndarray] = None,
) -> float:
    """Evaluate the Jeffreys-prior criterion for a dcSBM partition."""
    n_nodes = adj.shape[0]
    n_blocks = int(labels.max()) + 1
    if chi is None:
        chi = _chi_from_partition_and_x(adj, labels, xs)
    log_volumes = _log_positive_volumes(np.bincount(labels, minlength=n_blocks))
    total_volume = n_nodes * (n_nodes - 1) / 2.0
    return (
        -2.0 * _dc_loglik(adj, xs, labels, chi)
        + log_volumes
        + n_blocks * (n_blocks + 1) / 2.0
        + n_nodes * math.log(total_volume / (2.0 * math.pi))
    )


class JeffreysSBMQuality(BinarySBMInformationQuality):
    """Leiden quality equal to minus the Jeffreys-prior SBM criterion."""

    def __init__(self, adj: np.ndarray):
        super().__init__(adj, _jeffreys_sbm_from_stats)


class JeffreysDCSBMQuality(BinaryDCInformationQuality):
    """Leiden quality equal to minus the Jeffreys-prior dcSBM criterion."""

    def __init__(self, adj: np.ndarray, xs: np.ndarray):
        super().__init__(adj, xs, _jeffreys_dcsbm_from_labels)


def iterative_leiden_jeffreys_SBM(
    G: nx.Graph,
    A: np.ndarray,
    *,
    initial_partition="modularity",
    max_outer: int = 1,
    do_macro_merge: bool = False,
    random_state: Optional[Union[int, np.random.Generator, random.Random]] = None,
    verbose: int | bool = False,
) -> Tuple[Partition, float]:
    """Minimize the binary SBM Jeffreys-prior criterion with Leiden."""
    return run_sbm_information(
        G,
        A,
        _jeffreys_sbm_from_stats,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        random_state=random_state,
        verbose=verbose,
    )


def iterative_leiden_jeffreys_dcSBM(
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
    """Minimize the binary dcSBM Jeffreys-prior criterion with Leiden."""
    return run_dc_information(
        G,
        A,
        _jeffreys_dcsbm_from_labels,
        logger,
        initial_partition=initial_partition,
        max_outer=max_outer,
        do_macro_merge=do_macro_merge,
        fix_x_ubcm=fix_x_ubcm,
        random_state=random_state,
        verbose=verbose,
    )
