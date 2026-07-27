"""Scientific tests for binary conjugate-prior, Jeffreys, and IBIC criteria."""

from __future__ import annotations

import math
from copy import copy

import numpy as np

from domino.bic_minimization._quality_utils import _block_totals
from domino.bic_minimization.binary_bic import _dc_loglik
from domino.bic_minimization.conjugate_priors import (
    ConjugateDCSBMQuality,
    ConjugateSBMQuality,
    _conjugate_dcsbm_from_labels,
    _conjugate_sbm_from_stats,
    iterative_leiden_conjugate_dcSBM,
    iterative_leiden_conjugate_SBM,
)
from domino.bic_minimization.ibic import (
    IBICDCSBMQuality,
    IBICSBMQuality,
    _dc_loglik_and_block_variances,
    _ibic_dcsbm_from_labels,
    _ibic_sbm_from_stats,
    iterative_leiden_ibic_dcSBM,
    iterative_leiden_ibic_SBM,
)
from domino.bic_minimization.jeffreys_bic import (
    JeffreysDCSBMQuality,
    JeffreysSBMQuality,
    _jeffreys_dcsbm_from_labels,
    _jeffreys_sbm_from_stats,
    _log_positive_volumes,
    iterative_leiden_jeffreys_dcSBM,
    iterative_leiden_jeffreys_SBM,
)
from domino.leiden.partitions_functions import Partition

from .conftest import sbm_binary


def _assert_cached_delta_matches_recomputation(quality) -> None:
    instance = sbm_binary(n=12, block_sizes=(6, 6), seed=812)
    partition = Partition.from_partition(
        instance.G, [set(range(6)), set(range(6, 12))]
    )
    quality.prepare(instance.G, partition)
    for node, target in ((0, partition._blocks[1]), (1, set())):
        expected = quality(copy(partition).move_node(node, target)) - quality(partition)
        observed = quality.delta(partition, node, target)
        np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)

    target = partition._blocks[1]
    quality.delta(partition, 0, target)
    quality.apply_move(partition, 0, target)
    partition.move_node(0, target)
    expected = quality(copy(partition).move_node(1, target)) - quality(partition)
    observed = quality.delta(partition, 1, target)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_log_volumes_exclude_only_impossible_diagonal_pairs() -> None:
    observed_log = _log_positive_volumes(np.array([1, 2, 3]))
    volumes = (2, 3, 1, 6, 3)
    np.testing.assert_allclose(
        observed_log, sum(math.log(volume) for volume in volumes), rtol=1e-10
    )


def test_block_totals_do_not_overflow_compact_integer_adjacency() -> None:
    adjacency = np.ones((20, 20), dtype=np.int8)
    np.fill_diagonal(adjacency, 0)
    observed = _block_totals(adjacency, np.zeros(20, dtype=np.int64), 1)
    assert observed[0, 0] == 190.0


def test_conjugate_sbm_matches_beta_binomial_evidence() -> None:
    sizes = np.array([2, 1])
    counts = np.array([[1, 1], [1, 0]])
    observed = _conjugate_sbm_from_stats(3, counts, sizes)
    np.testing.assert_allclose(observed, 2.0 * math.log(12.0), rtol=1e-10)


def test_conjugate_dcsbm_matches_gamma_poisson_evidence() -> None:
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    fitnesses = np.array([1.0, 2.0, 3.0])
    labels = np.array([0, 0, 1])
    observed = _conjugate_dcsbm_from_labels(adjacency, fitnesses, labels)
    np.testing.assert_allclose(observed, 2.0 * math.log(75.0), rtol=1e-10)


def test_jeffreys_sbm_formula_includes_gaussian_prefactor() -> None:
    sizes = np.array([2, 2])
    counts = np.array([[1, 2], [2, 0]])
    log_likelihood = 2 * math.log(0.5) + 2 * math.log(0.5)
    expected = -2 * log_likelihood + math.log(4) + 3 * math.log(math.pi / 2.0)
    observed = _jeffreys_sbm_from_stats(4, counts, sizes)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_jeffreys_sbm_counts_singleton_diagonal_parameters() -> None:
    sizes = np.array([2, 1])
    counts = np.array([[1, 1], [1, 0]])
    log_likelihood = 2.0 * math.log(0.5)
    expected = -2.0 * log_likelihood + math.log(2.0)
    expected += 3.0 * math.log(math.pi / 2.0)
    observed = _jeffreys_sbm_from_stats(3, counts, sizes)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_jeffreys_dcsbm_uses_full_block_pair_count() -> None:
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    fitnesses = np.array([0.4, 0.5, 0.6])
    labels = np.array([0, 0, 1])
    chi = np.array([[1.1, 0.9], [0.9, 0.8]])
    total_volume = 3.0
    expected = (
        -2.0 * _dc_loglik(adjacency, fitnesses, labels, chi)
        + math.log(2.0)
        + 3.0
        + 3.0 * math.log(total_volume / (2.0 * math.pi))
    )
    observed = _jeffreys_dcsbm_from_labels(adjacency, fitnesses, labels, chi)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_ibic_sbm_uses_bic_fallback_at_exact_boundary() -> None:
    sizes = np.array([2, 2])
    counts = np.array([[1, 0], [0, 1]])
    expected = 3.0 * math.log(6.0 / (2.0 * math.pi))
    np.testing.assert_allclose(
        _ibic_sbm_from_stats(4, counts, sizes), expected, rtol=1e-10
    )


def test_ibic_sbm_retains_fisher_term_at_low_interior_information() -> None:
    sizes = np.array([3, 3])
    counts = np.array([[1, 1], [1, 1]])
    diagonal_log_likelihood = math.log(1.0 / 3.0) + 2.0 * math.log(2.0 / 3.0)
    between_log_likelihood = math.log(1.0 / 9.0) + 8.0 * math.log(8.0 / 9.0)
    log_likelihood = 2.0 * diagonal_log_likelihood + between_log_likelihood
    expected_penalty = 2.0 * math.log((2.0 / 3.0) / (2.0 * math.pi))
    expected_penalty += math.log((8.0 / 9.0) / (2.0 * math.pi))
    observed = _ibic_sbm_from_stats(6, counts, sizes)
    np.testing.assert_allclose(
        observed, -2.0 * log_likelihood + expected_penalty, rtol=1e-10
    )


def test_ibic_sbm_retains_fisher_term_in_regular_regime() -> None:
    sizes = np.array([20])
    counts = np.array([[95]])
    variance = 47.5
    log_likelihood = 190.0 * math.log(0.5)
    expected = -2.0 * log_likelihood + math.log(variance / (2.0 * math.pi))
    np.testing.assert_allclose(
        _ibic_sbm_from_stats(20, counts, sizes), expected, rtol=1e-10
    )


def test_ibic_dcsbm_uses_fisher_interior_and_bic_at_boundary() -> None:
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    fitnesses = np.array([0.4, 0.5, 0.6])
    labels = np.array([0, 0, 1])
    chi = np.array([[1.1, 0.9], [0.9, 0.8]])
    total_volume = 3.0
    bic_penalty = math.log(total_volume / (2.0 * math.pi))
    first_probability = 0.4 * 0.6 * 0.9 / (1.0 + 0.4 * 0.6 * 0.9)
    second_probability = 0.5 * 0.6 * 0.9 / (1.0 + 0.5 * 0.6 * 0.9)
    between_variance = first_probability * (1.0 - first_probability)
    between_variance += second_probability * (1.0 - second_probability)
    expected = -2.0 * _dc_loglik(adjacency, fitnesses, labels, chi)
    expected += bic_penalty + math.log(between_variance / (2.0 * math.pi))
    expected += 3.0 * bic_penalty
    observed = _ibic_dcsbm_from_labels(adjacency, fitnesses, labels, chi)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def test_dcsbm_variance_counts_each_unordered_dyad_once() -> None:
    adj = np.zeros((4, 4), dtype=int)
    xs = np.array([0.3, 0.7, 0.4, 0.8])
    labels = np.array([1, 0, 1, 0])
    chi = np.array([[0.9, 1.2], [1.2, 0.6]])

    _, observed, counts = _dc_loglik_and_block_variances(adj, xs, labels, chi)
    expected = np.zeros((2, 2))
    for i in range(4):
        for j in range(i + 1, 4):
            probability = xs[i] * xs[j] * chi[labels[i], labels[j]]
            probability /= 1.0 + probability
            r, s = sorted((labels[i], labels[j]))
            expected[r, s] += probability * (1.0 - probability)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(counts, np.zeros((2, 2)))
    assert observed[1, 0] == 0.0


def test_information_quality_cached_deltas_match_full_scores() -> None:
    instance = sbm_binary(n=12, block_sizes=(6, 6), seed=812)
    xs = np.linspace(0.1, 0.3, 12)
    for quality in (
        ConjugateSBMQuality(instance.A),
        JeffreysSBMQuality(instance.A),
        IBICSBMQuality(instance.A),
        ConjugateDCSBMQuality(instance.A, xs),
        JeffreysDCSBMQuality(instance.A, xs),
        IBICDCSBMQuality(instance.A, xs),
    ):
        _assert_cached_delta_matches_recomputation(quality)


def test_information_criteria_pipelines_return_valid_results() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=918)
    runs = (
        iterative_leiden_conjugate_SBM,
        iterative_leiden_jeffreys_SBM,
        iterative_leiden_ibic_SBM,
        iterative_leiden_conjugate_dcSBM,
        iterative_leiden_jeffreys_dcSBM,
        iterative_leiden_ibic_dcSBM,
    )
    for run in runs:
        partition, criterion = run(
            instance.G,
            instance.A,
            initial_partition="modularity",
            max_outer=1,
            random_state=42,
        )
        assert Partition.is_partition(instance.G, partition)
        assert np.isfinite(criterion)


def test_alternative_defaults_match_explicit_modularity_initialization() -> None:
    instance = sbm_binary(n=30, block_sizes=(10, 10, 10), seed=918)
    for run in (
        iterative_leiden_conjugate_SBM,
        iterative_leiden_conjugate_dcSBM,
        iterative_leiden_jeffreys_SBM,
        iterative_leiden_jeffreys_dcSBM,
    ):
        default_partition, default_criterion = run(
            instance.G, instance.A, max_outer=1, random_state=42
        )
        modularity_partition, modularity_criterion = run(
            instance.G,
            instance.A,
            initial_partition="modularity",
            max_outer=1,
            random_state=42,
        )
        assert default_partition == modularity_partition
        np.testing.assert_allclose(
            default_criterion, modularity_criterion, rtol=1e-10, atol=1e-12
        )
