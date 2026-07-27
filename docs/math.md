# Mathematical background

This note summarizes the likelihoods and BIC expressions used by DOMINO.

All implemented models are undirected and exclude self-loops. Binary signed
dyads have exactly one of the states positive, negative, or absent. Weighted
models use nonnegative integer weights and a geometric distribution on
$\{0,1,2,\ldots\}$.

Let $N$ be the number of nodes, $B$ the number of blocks, and $c_i \in \{1,\dots,B\}$
the block label of node $i$. For each pair of blocks $(r,s)$, define:

- $L_{rs}$, the number of observed edges between $r$ and $s$,
- $M_{rs}$, the number of possible dyads between $r$ and $s$.

For undirected graphs,

$$
M_{rs} =
\begin{cases}
n_r n_s, & r \neq s, \\
\frac{n_r (n_r - 1)}{2}, & r = s.
\end{cases}
$$

## Binary SBM

Parameters are block probabilities $p_{rs} \in (0,1)$. The log-likelihood is

$$
\log L
= \sum_{r \le s}
[
L_{rs} \log p_{rs} + (M_{rs} - L_{rs}) \log(1 - p_{rs})
].
$$

## Degree-corrected binary SBM

A typical parameterization uses node factors $x_i > 0$ and block affinities $\chi_{rs} > 0$,
leading to

$$
p_{ij} = \frac{x_i x_j \chi_{c_i c_j}}{1 + x_i x_j \chi_{c_i c_j}}.
$$

The Bernoulli log-likelihood is

$$
\log L = 
\sum_{i \lt j}
[ 
A_{ij}\log p_{ij} + (1-A_{ij})\log(1-p_{ij})
].
$$

## Signed SBM

Each dyad can be positive, negative, or absent. For each block pair, define
$L^+_{rs}$, $L^-_{rs}$, and $L^0_{rs}$, with $L^0_{rs} = M_{rs} - L^+_{rs} - L^-_{rs}$.
The maximum-likelihood block probabilities are

$$
\begin{aligned}
p^+_{rs} &= \frac{L^+_{rs}}{M_{rs}}, \\
p^-_{rs} &= \frac{L^-_{rs}}{M_{rs}}, \\
p^0_{rs} &= 1 - p^+_{rs} - p^-_{rs}.
\end{aligned}
$$

The log-likelihood is

$$
\log L
= \sum_{r \le s}
[
L^+_{rs}\log p^+_{rs}
+ L^-_{rs}\log p^-_{rs}
+ L^0_{rs}\log p^0_{rs}
].
$$

## Signed degree-corrected SBM

A convenient parameterization introduces positive and negative node factors
$(x_i^+, x_i^-)$ and block affinities $(\chi^+_{rs}, \chi^-_{rs})$. One obtains

$$
\begin{aligned}
p^+_{ij} &=
\frac{x_i^+ x_j^+ \chi^+_{c_i c_j}}
{1 + x_i^+ x_j^+ \chi^+_{c_i c_j} + x_i^- x_j^- \chi^-_{c_i c_j}}, \\
p^-_{ij} &=
\frac{x_i^- x_j^- \chi^-_{c_i c_j}}
{1 + x_i^+ x_j^+ \chi^+_{c_i c_j} + x_i^- x_j^- \chi^-_{c_i c_j}}.
\end{aligned}
$$

and $p^0_{ij} = 1 - p^+_{ij} - p^-_{ij}$.

## Weighted SBM, geometric weights

For nonnegative weights $w_{ij}$, a common choice is a geometric distribution
parameterized by a mean $z_{ij} > 0$, with block means $z_{rs}$.
At block level, the geometric log-likelihood can be written as

$$
\log L
= \sum_{r \le s}
[
W_{rs}\log z_{rs} - (W_{rs} + M_{rs})\log(1+z_{rs})
],
$$

where $W_{rs}$ is the total weight between blocks $r$ and $s$.

## Weighted degree-corrected SBM

A standard factorization uses

$$
z_{ij} = x_i x_j \chi_{c_i c_j},
$$

and the corresponding dyad log-likelihood is

$$
\log L
= \sum_{i \lt j}
[
w_{ij}\log z_{ij} - (w_{ij}+1)\log(1+z_{ij})
].
$$

## Bayesian Information Criterion

The Bayesian information criterion is

$$
\mathrm{BIC} = k \log V - 2\log L,
$$

where $V = N(N-1)/2$ is the number of potential dyads and $k$ is the number of
free parameters.

Typical parameter counts:

- SBM: $k = B(B+1)/2$
- dcSBM: $k = N + B(B+1)/2$
- Signed SBM: $k = B(B+1)$
- Signed dcSBM: $k = 2N + B(B+1)$
- Weighted SBM: $k = B(B+1)/2$
- Weighted dcSBM: $k = N + B(B+1)/2$

## Binary conjugate-prior evidence

DOMINO minimizes minus twice the log marginal likelihood. For the SBM,
independent uniform $\mathrm{Beta}(1,1)$ priors on the block probabilities give

$$
P(G\mid\mathrm{SBM})=
\prod_{r\leq s}
\frac{\mathrm{B}(L_{rs}+1,M_{rs}-L_{rs}+1)}{\mathrm{B}(1,1)}.
$$

The resulting criterion is evaluated through log-gamma functions to avoid
underflow. Pairs with $M_{rs}=0$ contribute exactly one to the evidence and
therefore zero to minus twice its logarithm.

For the dcSBM, node fitnesses are fixed at their UBCM values. Define

$$
S_{rs}=\sum_{i<j:\{c_i,c_j\}=\{r,s\}}x_i x_j.
$$

Integrating each block affinity under a Gamma prior with shape $\alpha$ and
rate $\beta$ gives

$$
P(G\mid\mathrm{dcSBM})=
\prod_i x_i^{k_i}
\prod_{r\leq s}
\frac{\beta^\alpha\Gamma(L_{rs}+\alpha)}
{\Gamma(\alpha)(S_{rs}+\beta)^{L_{rs}+\alpha}}.
$$

The implementation fixes the proper, exchangeable reference choice
$\alpha_{rs}=\beta_{rs}=1$ for every pair. The resulting Gamma(1, 1) prior
keeps the marginal likelihood well-defined while assigning the same prior to
every block affinity. The block affinities are integrated out rather than
point-estimated or jointly refitted after detection.

## Binary Jeffreys-prior criterion

Let $\mathcal{A}=\{(r,s):r\leq s,\ M_{rs}>0\}$ denote the unordered pairs
with a finite log-volume contribution. If $M_{rs}=0$, the term $\ln M_{rs}$ is
omitted to avoid an undefined logarithm. For non-empty communities this occurs
only for the within-block pair of a singleton. It is distinct from $L_{rs}=0$
with $M_{rs}>0$, where dyads were observed but the maximum-likelihood
probability is the boundary value $\hat p_{rs}=0$.
Using the blockwise Jeffreys integral approximation adopted here gives

$$
\mathrm{BIC}_{J,\mathrm{SBM}}
=-2\log L+\sum_{(r,s)\in\mathcal{A}}\log M_{rs}
+\frac{B(B+1)}{2}\log\left(\frac{\pi}{2}\right).
$$

For the degree-corrected model, DOMINO uses the full block-pair count
$B(B+1)/2$ and the Gaussian-prefactor node term $N\log[V/(2\pi)]$.

$$
\mathrm{BIC}_{J,\mathrm{dcSBM}}
=-2\log L+\sum_{(r,s)\in\mathcal{A}}\log M_{rs}
+\frac{B(B+1)}{2}+N\log\left(\frac{V}{2\pi}\right).
$$

## Binary pointwise-Fisher criterion

For the SBM, the pointwise-Fisher criterion is

$$
\mathrm{IBIC}_{\mathrm{SBM}}
=-2\log L+\sum_{(r,s)\in\mathcal{A}}
\Psi_{rs},
$$

where

$$
\Psi_{rs}=\begin{cases}
\log\left[\frac{I_{rs}}{2\pi}\right],&0<L_{rs}<M_{rs},\\
\log\left(\frac{V}{2\pi}\right),&L_{rs}\in\{0,M_{rs}\},
\end{cases}
$$

with $I_{rs}=M_{rs}p_{rs}(1-p_{rs})$ for the SBM and the corresponding
dyadic sum for the dcSBM.

For the dcSBM, the variance term is
$\sum_{i<j:\{c_i,c_j\}=\{r,s\}}p_{ij}(1-p_{ij})$, and
$N\log[V/(2\pi)]$ is added.
The unordered selector includes both node orientations and counts within-block
dyads once.

At an exact boundary, the Fisher term is undefined and DOMINO falls back to
the corresponding plain-BIC contribution. Every interior block pair retains
its pointwise Fisher contribution, including low-information pairs.

On the fixed G10 synthetic benchmark this pointwise-Fisher criterion
overestimates the number of communities for both SBM and dcSBM. IBIC is
therefore retained as an experimental diagnostic and is not recommended for
community detection; use plain BIC or the conjugate-prior criterion instead.
