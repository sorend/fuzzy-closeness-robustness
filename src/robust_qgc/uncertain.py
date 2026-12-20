"""Risk-aware closeness (CVaR, VaR, Expected QGC) and baselines for uncertain graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import igraph as ig
import numpy as np

from .centrality import compute_reach_curves, qgc_multi_from_reach
from .quantifiers import Quantifier


@dataclass
class UncertainGraph:
    """Probabilistic / uncertain undirected graph G = (V, E, p)."""

    n: int
    edges: np.ndarray  # shape (m, 2), int64
    probs: np.ndarray  # shape (m,), float64 in [0, 1]

    def __post_init__(self) -> None:
        self.edges = np.asarray(self.edges, dtype=np.int64)
        self.probs = np.clip(np.asarray(self.probs, dtype=np.float64), 0.0, 1.0)
        if self.edges.ndim != 2 or self.edges.shape[1] != 2:
            raise ValueError(f"edges must have shape (m, 2), got {self.edges.shape}")
        if self.probs.shape[0] != self.edges.shape[0]:
            raise ValueError("edges and probs must have the same length")

    def sample_world(self, rng: np.random.Generator) -> ig.Graph:
        """Sample one independent possible world G ~ P."""
        keep = rng.random(self.probs.shape[0]) < self.probs
        g = ig.Graph(n=self.n, edges=self.edges[keep].tolist(), directed=False)
        return g

    def threshold_world(self, tau: float = 0.5) -> ig.Graph:
        """Deterministic thresholded world keeping edges with p_e >= tau.

        For tau = 0.5 and independent edges this is the most probable (MP) possible
        world (Potamias et al. 2010; Parchas et al. 2015), up to ties at p_e = 0.5.
        """
        keep = self.probs >= tau
        return ig.Graph(n=self.n, edges=self.edges[keep].tolist(), directed=False)

    def expected_edge_count_world(self) -> ig.Graph:
        """Most probable world among worlds with exactly round(sum p_e) edges.

        For independent edges, P(W) is proportional to prod_{e in W} p_e / (1 - p_e), so the
        most probable world with a fixed number of edges keeps the round(sum p_e) edges of
        highest probability. This matches the deterministic reading of the first phase of
        Average Degree Rewiring (ADR) in Parchas et al. (2015), but it does NOT perform ADR's
        degree-discrepancy rewiring phase and is not ADR/ABM.
        """
        m_exp = int(round(float(np.sum(self.probs))))
        if m_exp <= 0:
            return ig.Graph(n=self.n, directed=False)
        order = np.argsort(-self.probs, kind="mergesort")[:m_exp]
        return ig.Graph(n=self.n, edges=self.edges[order].tolist(), directed=False)

    def common_neighbor_representative_world(self) -> ig.Graph:
        """Common-neighbor-weighted greedy representative world (simplified heuristic).

        One-shot scoring heuristic motivated by, but NOT an implementation of, the CRPW
        algorithm of Gu et al. (2026), which initializes a world and iteratively refines it
        to preserve expected common-neighbor counts of node pairs. Here each edge receives
        score p_e * (1 + E[CN(u, v)] / max E[CN]) with E[CN(u, v)] = sum_w p_{uw} p_{vw}, and
        the round(sum p_e) highest-scoring edges are kept; no refinement is performed and
        the expected common-neighbor counts are not explicitly matched.
        """
        m_exp = int(round(float(np.sum(self.probs))))
        if m_exp <= 0 or self.edges.shape[0] == 0:
            return ig.Graph(n=self.n, directed=False)

        # Build sparse weighted adjacency for expected common neighbors
        from scipy import sparse

        u = self.edges[:, 0]
        v = self.edges[:, 1]
        data = np.concatenate([self.probs, self.probs])
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        W = sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))
        # Expected common neighbors for each candidate edge (u, v) = (W^2)_{u,v}
        # Compute row dot products only for edge pairs (fast!)
        W_csr = W.tocsr()
        cn_scores = np.asarray(W_csr[u].multiply(W_csr[v]).sum(axis=1)).ravel()
        # Normalize cn_scores and combine with p_e (weighted expected triangle + existence)
        cn_max = float(np.max(cn_scores)) if cn_scores.size > 0 else 1.0
        cn_norm = cn_scores / (cn_max + 1e-12)
        score = self.probs * (1.0 + cn_norm)
        order = np.argsort(-score, kind="mergesort")[:m_exp]
        return ig.Graph(n=self.n, edges=self.edges[order].tolist(), directed=False)

    def weighted_neglogp_harmonic(self) -> np.ndarray:
        """Most-probable-path reliability closeness with edge weights w_e = -log(p_e).

        score(v) = (1 / (n - 1)) * sum_{u != v} max_{paths P: v -> u} prod_{e in P} p_e.
        The -log p_e Dijkstra construction is the one used for the MostProbPath distance
        of Potamias et al. (2010), but Potamias et al. use the hop length of the most
        probable path, whereas this baseline aggregates the path probability itself.
        """
        keep = self.probs > 1e-12
        edges_k = self.edges[keep]
        probs_k = np.clip(self.probs[keep], 1e-12, 1.0)
        weights = -np.log(probs_k) + 1e-9  # strictly positive shortest-path cost
        g = ig.Graph(n=self.n, edges=edges_k.tolist(), directed=False)
        # Shortest path distance d_w(u,v) = -log(max path probability) => exp(-d_w) = most reliable path prob!
        scores = np.zeros(self.n, dtype=np.float64)
        chunk = 512 if self.n > 1500 else self.n
        for start in range(0, self.n, chunk):
            end = min(self.n, start + chunk)
            dists = np.asarray(
                g.distances(source=range(start, end), weights=weights.tolist(), mode="all"),
                dtype=np.float64,
            )
            for local_i in range(end - start):
                v = start + local_i
                row = dists[local_i]
                # Reliability-weighted closeness: sum_{u != v} exp(-d_w(u,v)) / (n-1)
                # (for p_e=1 and unit edge length, replace with 1/(1+d_w))
                finite = np.isfinite(row)
                finite[v] = False
                scores[v] = float(np.sum(np.exp(-row[finite]))) / max(1, self.n - 1)
        return scores


def sample_possible_worlds_qgc(
    ug: UncertainGraph,
    quantifiers: Sequence[Quantifier],
    n_samples: int = 200,
    decay: str = "harmonic",
    delta: float = 0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Sample M possible worlds and evaluate QGC for all quantifiers on each world.

    Returns dict mapping quantifier.name -> array of shape (n_samples, n).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = {q.name: np.empty((n_samples, ug.n), dtype=np.float64) for q in quantifiers}
    for s in range(n_samples):
        g_world = ug.sample_world(rng)
        reach = compute_reach_curves(g_world, directed=False)
        q_scores = qgc_multi_from_reach(reach, quantifiers, decay=decay, delta=delta)
        for q_name, vec in q_scores.items():
            results[q_name][s] = vec
    return results


_INT_TOL = 1e-9


def _tail_count(alpha: float, n_samples: int) -> tuple[int, float]:
    """Split alpha * M into (floor(alpha * M), fractional part).

    Products such as 0.1 * 300 = 30.000000000000004 are snapped to the nearest
    integer (fractional part exactly 0) so that the integer case of the
    estimator is used whenever alpha * M is an integer up to rounding error.
    """
    k_exact = alpha * n_samples
    k_round = int(round(k_exact))
    if abs(k_exact - k_round) <= _INT_TOL * max(1.0, k_exact):
        return k_round, 0.0
    k_floor = int(np.floor(k_exact))
    return k_floor, k_exact - k_floor


def cvar_lower(samples: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """Exact empirical lower-tail Conditional Value-at-Risk (Expected Shortfall).

    Given samples of shape (M, n) where higher values are better (closeness centrality),
    computes for each node the plug-in estimate of
        CVaR^-_alpha(X) = (1 / alpha) * integral_0^alpha F_X^{-1}(u) du
    under the empirical distribution of the M sampled worlds. With sorted values
    X_(1) <= ... <= X_(M) and K = floor(alpha * M):

        CVaR_hat = (1 / (alpha M)) * [ sum_{j <= K} X_(j) + (alpha M - K) X_(K+1) ],

    where the fractional term is omitted when alpha * M is an integer. Hence
    X_(M+1) is never accessed; alpha = 1 returns the sample mean, and
    alpha * M < 1 returns the sample minimum X_(1).
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False

    M = arr.shape[0]
    if M == 0:
        raise ValueError("samples must contain at least one world")
    if alpha >= 1.0 - 1e-12:
        out = np.mean(arr, axis=0)
        return float(out[0]) if squeeze else out

    sorted_x = np.sort(arr, axis=0)  # ascending: worst worlds first
    k_floor, frac = _tail_count(alpha, M)
    k_exact = alpha * M if frac > 0.0 else float(k_floor)

    tail_sum = np.sum(sorted_x[:k_floor], axis=0)
    if frac > 0.0:
        # k_floor < M here because alpha < 1 and alpha * M is not an integer.
        tail_sum = tail_sum + frac * sorted_x[k_floor]
    out = tail_sum / k_exact

    return float(out[0]) if squeeze else out


def var_lower(samples: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """Empirical lower alpha-quantile (Value-at-Risk) across possible worlds.

    Returns the empirical lower quantile F_hat^{-1}(alpha) = X_(ceil(alpha M)),
    i.e. the smallest sample value whose empirical CDF reaches alpha (with
    alpha * M snapped to an integer when within rounding error).
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    arr = np.asarray(samples, dtype=np.float64)
    M = arr.shape[0]
    k_floor, frac = _tail_count(alpha, M)
    idx = k_floor if frac > 0.0 else k_floor - 1  # 0-based index of X_(ceil(alpha M))
    idx = int(min(max(idx, 0), M - 1))
    return np.partition(arr, idx, axis=0)[idx]


def dkw_cvar_confidence_radius(
    n_nodes: int,
    n_samples: int,
    alpha: float,
    delta: float = 0.05,
    score_range: float = 1.0,
    clip: bool = False,
) -> float:
    """Simultaneous finite-sample DKW/Brown confidence radius for CVaR^-_alpha across n nodes.

    With probability >= 1 - delta, simultaneously for all v in V:
        |CVaR_hat^-_alpha(X_v) - CVaR^-_alpha(X_v)| <= (score_range / alpha) * sqrt(ln(2*n/delta) / (2*M)).

    If ``clip`` is True, the radius is clipped to the trivial bound ``score_range``
    (both the estimate and the target lie in [0, score_range]).
    """
    if n_samples <= 0 or alpha <= 0.0:
        return float(score_range) if clip else float("inf")
    radius = float((score_range / alpha) * np.sqrt(np.log(2.0 * max(1, n_nodes) / delta) / (2.0 * n_samples)))
    return min(radius, float(score_range)) if clip else radius


def dkw_cvar_required_samples(
    n_nodes: int,
    alpha: float,
    epsilon: float,
    delta: float = 0.05,
    score_range: float = 1.0,
) -> int:
    """Smallest M for which the simultaneous DKW radius is at most ``epsilon``.

    Solves (score_range / alpha) * sqrt(ln(2n/delta) / (2M)) <= epsilon for M.
    """
    if epsilon <= 0.0 or alpha <= 0.0:
        raise ValueError("epsilon and alpha must be positive")
    m_real = np.log(2.0 * max(1, n_nodes) / delta) * score_range**2 / (2.0 * alpha**2 * epsilon**2)
    return int(np.ceil(m_real - 1e-9))
