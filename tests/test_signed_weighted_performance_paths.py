"""Correctness checks for optimized signed and weighted quality paths."""

from __future__ import annotations

from copy import copy

import numpy as np

from domino.bic_minimization.signed_bic import (
    Signed_DC_BIC_Quality,
    Signed_SBM_BIC_Quality,
    _build_L_obs_signed,
    _group_by_comm_both,
    _solve_all_chi_signed_parallel,
    _solve_all_chi_signed_serial,
)
from domino.bic_minimization.weighted_bic import (
    Weighted_DC_BIC_Quality,
    Weighted_SBM_BIC_Quality,
)
from domino.ergms_solvers.signed_solvers import (
    _make_block_struct as _make_signed_blocks,
)
from domino.ergms_solvers.signed_solvers import (
    _residuals_signed_dcSBM_log,
    _residuals_signed_dcSBM_serial,
)
from domino.ergms_solvers.weighted_solvers import (
    _make_block_struct as _make_weighted_blocks,
)
from domino.ergms_solvers.weighted_solvers import (
    _residuals_wdcSBM_log,
    _residuals_wdcSBM_serial,
)
from domino.leiden.partitions_functions import Partition

from .conftest import sbm_signed, sbm_weighted


def _assert_delta_matches_full_score(quality, instance) -> None:
    partition = Partition.from_partition(instance.G, [set(range(6)), set(range(6, 12))])
    quality.prepare(instance.G, partition)

    node = 0
    for target in (partition._blocks[1], set()):
        expected = quality(copy(partition).move_node(node, target)) - quality(partition)
        observed = quality.delta(partition, node, target)
        np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    target = partition._blocks[1]
    quality.apply_move(partition, node, target)
    partition.move_node(node, target)
    expected = quality(copy(partition).move_node(1, target)) - quality(partition)
    observed = quality.delta(partition, 1, target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    refined = Partition.singleton_partition(instance.G)
    refined_target = refined._blocks[1]
    expected = quality(copy(refined).move_node(0, refined_target)) - quality(refined)
    observed = quality.delta(refined, 0, refined_target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
    assert quality.delta(refined, 0, set()) == 0.0


def test_signed_cached_deltas_match_full_recomputation() -> None:
    instance = sbm_signed(n=12, block_sizes=(6, 6), seed=123)
    Apos = (instance.A > 0).astype(np.int64)
    Aneg = (instance.A < 0).astype(np.int64)
    _assert_delta_matches_full_score(Signed_SBM_BIC_Quality(Apos, Aneg), instance)
    xplus = np.linspace(0.1, 0.3, 12)
    xminus = np.linspace(0.2, 0.4, 12)
    _assert_delta_matches_full_score(
        Signed_DC_BIC_Quality(Apos, Aneg, xplus, xminus), instance
    )


def test_weighted_cached_deltas_match_full_recomputation() -> None:
    instance = sbm_weighted(n=12, block_sizes=(6, 6), seed=456)
    _assert_delta_matches_full_score(Weighted_SBM_BIC_Quality(instance.A), instance)
    fitnesses = np.linspace(0.1, 0.3, 12)
    _assert_delta_matches_full_score(
        Weighted_DC_BIC_Quality(instance.A, fitnesses), instance
    )


def test_incremental_signed_and_weighted_aggregate_moves() -> None:
    signed = sbm_signed(n=30, block_sizes=(10, 10, 10), seed=789)
    weighted = sbm_weighted(n=30, block_sizes=(10, 10, 10), seed=987)
    for quality, instance in (
        (
            Signed_SBM_BIC_Quality(
                (signed.A > 0).astype(np.int64),
                (signed.A < 0).astype(np.int64),
            ),
            signed,
        ),
        (Weighted_SBM_BIC_Quality(weighted.A), weighted),
    ):
        base = Partition.from_partition(
            instance.G,
            [set(range(10)), set(range(10, 20)), set(range(20, 30))],
        )
        aggregate = base.aggregate_graph()
        coarse = Partition.singleton_partition(aggregate)
        quality.prepare(aggregate, coarse)
        target = coarse._blocks[1]
        expected = quality(copy(coarse).move_node(0, target)) - quality(coarse)
        observed = quality.delta(coarse, 0, target)
        np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_signed_affinity_kernels_are_equivalent() -> None:
    instance = sbm_signed(n=30, block_sizes=(10, 10, 10), seed=654)
    Apos = (instance.A > 0).astype(np.int64)
    Aneg = (instance.A < 0).astype(np.int64)
    labels = instance.labels.astype(np.int64)
    Lp, Ln = _build_L_obs_signed(Apos, Aneg, labels)
    xplus = np.linspace(0.1, 0.3, 30)
    xminus = np.linspace(0.2, 0.4, 30)
    xp_sorted, xm_sorted, starts = _group_by_comm_both(xplus, xminus, labels)

    serial = _solve_all_chi_signed_serial(xp_sorted, xm_sorted, starts, Lp, Ln)
    parallel = _solve_all_chi_signed_parallel(xp_sorted, xm_sorted, starts, Lp, Ln)
    np.testing.assert_allclose(serial[0], parallel[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(serial[1], parallel[1], rtol=1e-10, atol=1e-12)


def test_signed_residual_kernels_are_equivalent() -> None:
    instance = sbm_signed(n=30, block_sizes=(10, 10, 10), seed=147)
    labels = instance.labels.astype(np.int64)
    Apos = (instance.A > 0).astype(np.int64)
    Aneg = (instance.A < 0).astype(np.int64)
    Lp, Ln = _build_L_obs_signed(Apos, Aneg, labels)
    pairs, index_map = _make_signed_blocks(labels)
    parameters = np.linspace(-0.4, 0.2, 2 * labels.size + 2 * pairs.shape[0])
    arguments = (
        parameters,
        Apos.sum(axis=1).astype(float),
        Aneg.sum(axis=1).astype(float),
        labels,
        Lp,
        Ln,
        pairs,
        index_map,
    )
    serial = _residuals_signed_dcSBM_serial(*arguments)
    parallel = _residuals_signed_dcSBM_log(*arguments)
    np.testing.assert_allclose(serial, parallel, rtol=1e-10, atol=1e-12)


def test_weighted_residual_kernels_are_equivalent() -> None:
    instance = sbm_weighted(n=30, block_sizes=(10, 10, 10), seed=258)
    labels = instance.labels.astype(np.int64)
    pairs, index_map = _make_weighted_blocks(labels)
    parameters = np.linspace(-0.4, 0.2, labels.size + pairs.shape[0])
    totals = np.zeros((3, 3))
    for i in range(30):
        for j in range(i + 1, 30):
            r, s = labels[i], labels[j]
            totals[r, s] += instance.A[i, j]
            if r != s:
                totals[s, r] += instance.A[i, j]
    arguments = (
        parameters,
        instance.A.sum(axis=1),
        labels,
        totals,
        pairs,
        index_map,
    )
    serial = _residuals_wdcSBM_serial(*arguments)
    parallel = _residuals_wdcSBM_log(*arguments)
    np.testing.assert_allclose(serial, parallel, rtol=1e-10, atol=1e-12)
