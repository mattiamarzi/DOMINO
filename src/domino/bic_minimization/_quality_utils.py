"""Shared hot-path utilities for BIC-based Leiden quality functions."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Dict, Optional, Tuple

import networkx as nx
import numpy as np
from numba import njit

from ..leiden.partitions_functions import GraphKeys, Partition


def _greedy_modularity_partition(graph: nx.Graph) -> list[set[Any]]:
    """Return the deterministic greedy-modularity partition of ``graph``."""
    return [
        set(community)
        for community in nx.algorithms.community.greedy_modularity_communities(
            graph, weight="weight"
        )
    ]


def _resolve_modularity_initial_partition(
    graph: nx.Graph, initial_partition: Any
) -> Any:
    """Resolve the standard modularity initializer or an explicit opt-out."""
    if not isinstance(initial_partition, str):
        return initial_partition
    key = initial_partition.lower().strip()
    if key == "modularity":
        return _greedy_modularity_partition(graph)
    if key in {"none", "singleton", "singletons"}:
        return None
    raise ValueError(
        "initial_partition must be 'modularity', 'none', or a partition-like object."
    )


def _part2dict(part: Partition) -> Dict[int, int]:
    """Convert a flat Partition to a node-to-block mapping."""
    return {
        int(node): block for block, community in enumerate(part) for node in community
    }


def _original_nodes_for_graph_node(graph: nx.Graph, node: int) -> Collection[int]:
    """Return the base-graph nodes represented by a possibly aggregated node."""
    if GraphKeys.PARENT_GRAPH not in graph.graph:
        return (node,)
    cached = graph.nodes[node].get(GraphKeys.ORIGINAL_NODES)
    if cached is not None:
        return cached

    original_nodes: list[int] = []

    def collect(current_graph: nx.Graph, current_node: int) -> None:
        if GraphKeys.PARENT_PARTITION not in current_graph.graph:
            original_nodes.append(int(current_node))
            return
        parent = current_graph.graph[GraphKeys.PARENT_GRAPH]
        for child in current_graph.nodes[current_node][GraphKeys.NODES]:
            collect(parent, child)

    collect(graph, node)
    return original_nodes


def _part2array_flattened(
    part: Partition, n_nodes: int, node_index: Optional[np.ndarray] = None
) -> np.ndarray:
    """Map adjacency rows directly to compact block labels."""
    labels = np.empty(n_nodes, dtype=np.int64)
    positions = (
        None
        if node_index is None
        else {int(node): row for row, node in enumerate(node_index)}
    )
    for block, nodes in enumerate(part):
        for node in nodes:
            for original in _original_nodes_for_graph_node(part.G, node):
                row = int(original) if positions is None else positions[int(original)]
                labels[row] = block
    return labels


def _labels_after_move(
    part: Partition,
    labels: np.ndarray,
    node: int,
    target: Collection[int],
    node_positions: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """Update a copy of flat labels for one candidate move."""
    updated = labels.copy()
    source_block = int(part._node2block[node])
    target_block = int(part._node2block[next(iter(target))]) if target else len(part)
    for original in _original_nodes_for_graph_node(part.G, node):
        row = int(original) if node_positions is None else node_positions[int(original)]
        updated[row] = target_block
    if len(part._blocks[source_block]) == 1 and target_block != source_block:
        updated[updated > source_block] -= 1
    return updated


def _is_noop_move(part: Partition, node: int, target: Collection[int]) -> bool:
    """Return whether a move leaves the unordered partition unchanged."""
    source_block = int(part._node2block[node])
    if target:
        representative = next(iter(target))
        return int(part._node2block[representative]) == source_block
    return len(part._blocks[source_block]) == 1


def _move_key(part: Partition, node: int, target: Collection[int]) -> Tuple[int, int]:
    """Identify a candidate move without copying community contents."""
    if not target:
        return int(node), -1
    representative = next(iter(target))
    return int(node), int(part._node2block[representative])


def _moved_rows(
    part: Partition,
    node: int,
    node_positions: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """Return adjacency rows represented by a graph node."""
    return np.fromiter(
        (
            int(original) if node_positions is None else node_positions[int(original)]
            for original in _original_nodes_for_graph_node(part.G, node)
        ),
        dtype=np.int64,
    )


@njit(cache=True, fastmath=True)
def _block_totals(matrix: np.ndarray, labels: np.ndarray, n_blocks: int) -> np.ndarray:
    """Aggregate upper-triangular matrix values by unordered block pair."""
    # A fixed wide accumulator prevents overflow for compact integer adjacency
    # dtypes while retaining non-integer weighted totals.
    totals = np.zeros((n_blocks, n_blocks), dtype=np.float64)
    n_nodes = matrix.shape[0]
    for i in range(n_nodes):
        source_block = labels[i]
        for j in range(i + 1, n_nodes):
            value = matrix[i, j]
            if value != 0:
                target_block = labels[j]
                totals[source_block, target_block] += value
                if source_block != target_block:
                    totals[target_block, source_block] += value
    return totals


@njit(cache=True, fastmath=True)
def _block_stats_after_move(
    matrix: np.ndarray,
    labels: np.ndarray,
    block_totals: np.ndarray,
    block_sizes: np.ndarray,
    moved_rows: np.ndarray,
    source_block: int,
    target_block: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Update block totals and sizes for one candidate Leiden move."""
    if source_block == target_block:
        return block_totals.copy(), block_sizes.copy()

    n_nodes = matrix.shape[0]
    n_blocks = block_sizes.size
    expanded_blocks = n_blocks + int(target_block == n_blocks)
    totals = np.zeros((expanded_blocks, expanded_blocks), dtype=block_totals.dtype)
    totals[:n_blocks, :n_blocks] = block_totals
    sizes = np.zeros(expanded_blocks, dtype=np.int64)
    sizes[:n_blocks] = block_sizes

    moved = np.zeros(n_nodes, dtype=np.uint8)
    for row in moved_rows:
        moved[row] = 1

    for row in moved_rows:
        for other in range(n_nodes):
            if other == row or (moved[other] and other < row):
                continue
            value = matrix[row, other]
            if value == 0:
                continue
            old_other = labels[other]
            totals[source_block, old_other] -= value
            if source_block != old_other:
                totals[old_other, source_block] -= value

            new_other = target_block if moved[other] else old_other
            totals[target_block, new_other] += value
            if target_block != new_other:
                totals[new_other, target_block] += value

    sizes[source_block] -= moved_rows.size
    sizes[target_block] += moved_rows.size
    if sizes[source_block] != 0:
        return totals, sizes

    reduced_totals = np.empty(
        (expanded_blocks - 1, expanded_blocks - 1), dtype=block_totals.dtype
    )
    reduced_sizes = np.empty(expanded_blocks - 1, dtype=np.int64)
    new_r = 0
    for old_r in range(expanded_blocks):
        if old_r == source_block:
            continue
        reduced_sizes[new_r] = sizes[old_r]
        new_s = 0
        for old_s in range(expanded_blocks):
            if old_s == source_block:
                continue
            reduced_totals[new_r, new_s] = totals[old_r, old_s]
            new_s += 1
        new_r += 1
    return reduced_totals, reduced_sizes
