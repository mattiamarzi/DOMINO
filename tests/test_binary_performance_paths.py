"""Correctness checks for optimized binary-model execution paths."""

from __future__ import annotations

from copy import copy

import numpy as np

from domino.bic_minimization.binary_bic import (
    DC_BIC_Quality,
    SBM_BIC_Quality,
    _build_L_obs,
    _part2array_flattened,
    _part2dict,
    _solve_all_chi_parallel,
    _solve_all_chi_serial,
)
from domino.ergms_solvers.binary_solvers import (
    _make_block_struct,
    _residuals_numba,
    _residuals_serial_numba,
)
from domino.leiden.partitions_functions import Partition

from .conftest import sbm_binary


def _assert_cached_deltas_match_full_recomputation(quality) -> None:
    instance = sbm_binary(n=12, block_sizes=(6, 6), seed=123)
    partition = Partition.from_partition(instance.G, [set(range(6)), set(range(6, 12))])
    quality.prepare(instance.G, partition)

    node = 0
    target = partition._blocks[1]
    expected = quality(copy(partition).move_node(node, target)) - quality(partition)
    observed = quality.delta(partition, node, target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    new_block: set[int] = set()
    expected = quality(copy(partition).move_node(node, new_block)) - quality(partition)
    observed = quality.delta(partition, node, new_block)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    quality.apply_move(partition, node, target)
    partition.move_node(node, target)
    next_node = 1
    next_target = partition._blocks[1]
    expected = quality(copy(partition).move_node(next_node, next_target)) - quality(
        partition
    )
    observed = quality.delta(partition, next_node, next_target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    # Leiden refinement evaluates a new Partition object after prepare() has
    # received the coarse partition. The cache must recognize that transition.
    refined = Partition.singleton_partition(instance.G)
    refined_target = refined._blocks[1]
    expected = quality(copy(refined).move_node(0, refined_target)) - quality(refined)
    observed = quality.delta(refined, 0, refined_target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
    assert quality.delta(refined, 0, set()) == 0.0


def test_sbm_cached_deltas_match_full_recomputation() -> None:
    instance = sbm_binary(n=12, block_sizes=(6, 6), seed=123)
    _assert_cached_deltas_match_full_recomputation(SBM_BIC_Quality(instance.A))


def test_dcsbm_cached_deltas_match_full_recomputation() -> None:
    instance = sbm_binary(n=12, block_sizes=(6, 6), seed=123)
    node_fitnesses = np.linspace(0.1, 0.3, instance.A.shape[0])
    _assert_cached_deltas_match_full_recomputation(
        DC_BIC_Quality(instance.A, node_fitnesses)
    )


def test_sbm_incremental_statistics_match_aggregate_move() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=222)
    base = Partition.from_partition(
        instance.G,
        [set(range(10)), set(range(10, 20)), set(range(20, 30))],
    )
    aggregate = base.aggregate_graph()
    coarse = Partition.singleton_partition(aggregate)
    quality = SBM_BIC_Quality(instance.A)
    quality.prepare(aggregate, coarse)

    node = 0
    target = coarse._blocks[1]
    expected = quality(copy(coarse).move_node(node, target)) - quality(coarse)
    observed = quality.delta(coarse, node, target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_sbm_incremental_statistics_respect_subgraph_node_order() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=333)
    selected = np.array([3, 4, 8, 12, 13, 18, 22, 24, 27, 29])
    graph = instance.G.subgraph(selected)
    adjacency = instance.A[np.ix_(selected, selected)]
    partition = Partition.from_partition(graph, [set(selected[:5]), set(selected[5:])])
    quality = SBM_BIC_Quality(adjacency, node_index=selected)
    quality.prepare(graph, partition)

    node = int(selected[0])
    target = partition._blocks[1]
    expected = quality(copy(partition).move_node(node, target)) - quality(partition)
    observed = quality.delta(partition, node, target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_numba_block_counts_match_direct_counting() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=321)
    observed = _build_L_obs(instance.A, instance.labels)
    expected = np.zeros((3, 3), dtype=np.int64)
    for i in range(instance.A.shape[0]):
        for j in range(i + 1, instance.A.shape[0]):
            if instance.A[i, j]:
                r, s = instance.labels[i], instance.labels[j]
                expected[r, s] += 1
                if r != s:
                    expected[s, r] += 1
    np.testing.assert_array_equal(observed, expected)


def test_direct_flattened_labels_match_materialized_partition() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=654)
    base = Partition.from_partition(
        instance.G,
        [set(range(10)), set(range(10, 20)), set(range(20, 30))],
    )
    aggregate = base.aggregate_graph()
    coarse = Partition.singleton_partition(aggregate)

    expected = _part2dict(coarse.flatten())
    observed = _part2array_flattened(coarse, instance.A.shape[0])
    for node, block in expected.items():
        assert observed[node] == block


def test_serial_and_parallel_dcsbm_residuals_are_equivalent() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=456)
    labels = instance.labels.astype(np.int64)
    block_pairs, index_map = _make_block_struct(labels)
    link_counts = _build_L_obs(instance.A, labels)
    degrees = instance.A.sum(axis=1).astype(float)
    parameters = np.linspace(-0.3, 0.2, degrees.size + block_pairs.shape[0])

    serial = _residuals_serial_numba(
        parameters, degrees, labels, link_counts, block_pairs, index_map
    )
    parallel = _residuals_numba(
        parameters, degrees, labels, link_counts, block_pairs, index_map
    )
    np.testing.assert_allclose(serial, parallel, rtol=1e-10, atol=1e-12)


def test_serial_and_parallel_affinity_solvers_are_equivalent() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=789)
    labels = instance.labels.astype(np.int64)
    link_counts = _build_L_obs(instance.A, labels)
    order = np.argsort(labels, kind="stable")
    sorted_fitnesses = np.linspace(0.1, 0.3, labels.size)[order]
    starts = np.array([0, 10, 20, 30], dtype=np.int64)

    serial = _solve_all_chi_serial(sorted_fitnesses, starts, link_counts)
    parallel = _solve_all_chi_parallel(sorted_fitnesses, starts, link_counts)
    np.testing.assert_allclose(serial, parallel, rtol=1e-10, atol=1e-12)
