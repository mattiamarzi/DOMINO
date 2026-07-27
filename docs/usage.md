# Usage

## Installation

Install from PyPI:
```bash
pip install domino-mesoscale
from domino import detect
```

## Public API

DOMINO exposes two user-facing functions:

- `detect(G, A, ...) -> dict`, recommended wrapper that may also trigger optional
  reporting and visualisation.
- `detect_communities(G, A, ...) -> (Partition, bic)`, core solver that returns
  the final partition and BIC without side effects.

Most users should call `detect`.

By default, all model families start Leiden from the greedy-modularity
partition. Pass `initial_partition=None` to start from singleton communities,
or provide an explicit partition-like warm start.

## Inputs

### Graph `G`
`G` is a `networkx.Graph` used by the Leiden engine. For best results, the edge
support of `G` should match the nonzero pattern of the matrix input.

### Matrix `A`
`A` must be a square matrix of shape `(N, N)`.

- `mode="binary"`: `A` is interpreted as an adjacency-like matrix. Nonzero
  entries define the binary support.
- `mode="signed"`: either provide a single signed matrix `A` with positive and
  negative entries, or provide positive and negative layers explicitly via
  `A` and `Aneg`.
- `mode="weighted"`: `A` is a nonnegative weight matrix.

DOMINO enforces symmetry by averaging, and sets the diagonal to zero.

## Typical call

```python
from domino import detect

res = detect(
    G,
    A,
    mode="binary",
    degree_corrected=False,
    max_outer=1,
)
part = res["partition"]
bic = res["bic"]
```

## Key parameters

- `mode`: `"binary"`, `"signed"`, `"weighted"`.
- `degree_corrected`: toggles dc variants of the models.
- `max_outer`: maximum number of outer iterations of the alternating scheme; the recommended default is `1`.
- `target_K`: if provided, attempts to select a partition with exactly `K`
  blocks.
- `viz`, `report`: booleans or dictionaries enabling optional post-processing.

## Output

`detect` returns a dictionary containing at least:
- `partition`: `domino.leiden.partitions_functions.Partition`
- `bic`: `float`

Depending on flags, it may include additional fields produced by the optional
post-processing routine.

## Binary alternative criteria

Conjugate-prior, Jeffreys-prior, and pointwise-Fisher criteria are exposed as
direct binary pipelines under `domino.bic_minimization`:

```python
from domino.bic_minimization import (
    iterative_leiden_conjugate_SBM,
    iterative_leiden_conjugate_dcSBM,
)

part_sbm, score_sbm = iterative_leiden_conjugate_SBM(G, A, max_outer=1)
part_dc, score_dc = iterative_leiden_conjugate_dcSBM(
    G,
    A,
    max_outer=1,
)
```

Both scores are minus twice the corresponding log marginal likelihood, so
lower is better for a fixed criterion. Absolute
scores should not be compared across different criteria. The dcSBM block
affinities receive independent $\Gamma(1,1)$ priors, i.e., unit shape and rate.
The node fitnesses remain fixed at their UBCM values.

IBIC is available for reproducing the manuscript comparison, but it
overestimates the number of communities on the G10 benchmark and is not
recommended for detection. Prefer plain BIC or the conjugate-prior criterion.

## Signed input patterns

Signed from a single signed matrix:
```python
res = detect(G, A_signed, mode="signed")
```

Signed from explicit layers:
```python
res = detect(G, Apos, Aneg=Aneg, mode="signed")
```

In both cases, `G` should represent the union support, i.e. edges where
$|A_{ij}| > 0$.
