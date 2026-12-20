"""Fast Quantifier-Guided Geometric Closeness (QGC) and classic centrality baselines."""

from __future__ import annotations

from typing import Sequence
import igraph as ig
import numpy as np

from .quantifiers import Quantifier


def decay_increments(max_dist: int, decay: str = "harmonic", delta: float = 0.5) -> np.ndarray:
    """Compute telescoping weights Delta g(t) for t = 1, ..., max_dist.

    Since r_v(t) = r_v(max_dist) for all t >= max_dist and g(inf) = 0:
      sum_{t=1}^{inf} [g(t) - g(t+1)] Q(r_v(t))
        = sum_{t=1}^{max_dist-1} [g(t) - g(t+1)] Q(r_v(t)) + g(max_dist) Q(r_v(max_dist)).

    Returns array `dg` of length `max_dist` where `dg[t-1]` multiplies `Q(r_v(t))`.
    """
    if max_dist <= 0:
        return np.zeros(0, dtype=np.float64)
    ts = np.arange(1, max_dist + 1, dtype=np.float64)
    if decay == "harmonic":
        g_vals = 1.0 / ts
    elif decay == "exponential":
        if not (0.0 < delta < 1.0):
            raise ValueError(f"Exponential decay delta must be in (0, 1), got {delta}")
        g_vals = np.power(delta, ts)
    else:
        raise ValueError(f"Unknown decay function: {decay}")

    dg = np.empty(max_dist, dtype=np.float64)
    if max_dist > 1:
        dg[:-1] = g_vals[:-1] - g_vals[1:]
    dg[-1] = g_vals[-1]
    return dg


def compute_reach_curves(g: ig.Graph, directed: bool = False, direction: str = "in") -> np.ndarray:
    """Compute exact normalized reach curves r_v(t) for all nodes v and t = 1, ..., D.

    Normalization is always by N = n - 1 (so p = 1 gives *normalized* harmonic/decay closeness).
    For undirected graphs, r_v(t) = |{u != v : d(u, v) <= t}| / (n - 1).
    For directed graphs with ``directed=True``: ``direction='in'`` (default) counts nodes u
    with a directed path u -> v of length <= t (in-closeness, Boldi-Vigna convention);
    ``direction='out'`` counts nodes reachable from v (out-closeness). With ``directed=False``
    edge directions are ignored.

    Returns float64 array `r` of shape (n, D) where `r[v, t-1] = r_v(t)` and D is the largest
    finite positive distance. If no pair is at finite positive distance (e.g. no edges, or
    n <= 1), D = 0 and an (n, 0) array is returned; every QGC score is then the empty sum 0.
    """
    n = g.vcount()
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float64)

    if direction not in ("in", "out"):
        raise ValueError(f"direction must be 'in' or 'out', got {direction}")
    mode = direction if (directed and g.is_directed()) else "all"
    # Process in chunks to keep memory modest even for n = 5000
    chunk_size = 512 if n > 1500 else n
    # First pass or dynamic max_d tracking via per-node bincount
    row_hists: list[np.ndarray] = []
    max_d = 0

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        dists = np.asarray(g.distances(source=range(start, end), mode=mode), dtype=np.float64)
        for local_i in range(end - start):
            row = dists[local_i]
            finite_pos = row[np.isfinite(row) & (row > 0.0)]
            if finite_pos.size == 0:
                row_hists.append(np.zeros(0, dtype=np.int32))
            else:
                int_d = finite_pos.astype(np.int64)
                d_max_v = int(int_d.max())
                if d_max_v > max_d:
                    max_d = d_max_v
                counts = np.bincount(int_d, minlength=d_max_v + 1)[1:]
                row_hists.append(counts.astype(np.int32))

    if max_d == 0:
        return np.zeros((n, 0), dtype=np.float64)

    counts_mat = np.zeros((n, max_d), dtype=np.int32)
    for v, c in enumerate(row_hists):
        if c.size > 0:
            counts_mat[v, : c.size] = c

    cum_reach = np.cumsum(counts_mat, axis=1, dtype=np.float64)
    return cum_reach / float(n - 1)


def qgc_from_reach(
    reach: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """Evaluate QGC_{Q,g}(v) for all nodes from normalized reach matrix (n, D)."""
    n, max_d = reach.shape
    if max_d == 0:
        return np.zeros(n, dtype=np.float64)
    dg = decay_increments(max_d, decay=decay, delta=delta)
    q_vals = quantifier.eval(reach)
    return q_vals @ dg


def qgc_multi_from_reach(
    reach: np.ndarray,
    quantifiers: Sequence[Quantifier],
    decay: str = "harmonic",
    delta: float = 0.5,
) -> dict[str, np.ndarray]:
    """Evaluate multiple quantifiers from a single reach matrix."""
    n, max_d = reach.shape
    if max_d == 0:
        return {q.name: np.zeros(n, dtype=np.float64) for q in quantifiers}
    dg = decay_increments(max_d, decay=decay, delta=delta)
    return {q.name: q.eval(reach) @ dg for q in quantifiers}


def qgc_exact_owa(
    dist_matrix: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """Direct OWA computation of QGC from an (n, n) distance matrix (reference for testing).

    dist_matrix[v, u] = d(u, v) (distance to v).
    """
    n = dist_matrix.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    N = n - 1
    idx = np.arange(1, N + 1, dtype=np.float64)
    weights = quantifier.eval(idx / N) - quantifier.eval((idx - 1.0) / N)
    scores = np.zeros(n, dtype=np.float64)
    for v in range(n):
        d = np.delete(dist_matrix[v], v)
        if decay == "harmonic":
            with np.errstate(divide="ignore"):
                mem = np.where(np.isfinite(d) & (d > 0), 1.0 / d, 0.0)
        elif decay == "exponential":
            mem = np.where(np.isfinite(d) & (d > 0), np.power(delta, d), 0.0)
        else:
            raise ValueError(f"Unknown decay: {decay}")
        mem_sorted = np.sort(mem)[::-1]
        scores[v] = float(np.dot(weights, mem_sorted))
    return scores


def compute_qgc(
    g: ig.Graph,
    quantifiers: Sequence[Quantifier],
    decay: str = "harmonic",
    delta: float = 0.5,
    directed: bool = False,
    direction: str = "in",
) -> dict[str, np.ndarray]:
    """Compute QGC scores for a sequence of quantifiers on an igraph Graph."""
    reach = compute_reach_curves(g, directed=directed, direction=direction)
    return qgc_multi_from_reach(reach, quantifiers, decay=decay, delta=delta)


def compute_classic_baselines(
    g: ig.Graph,
    reach: np.ndarray | None = None,
    include_betweenness: bool = True,
) -> dict[str, np.ndarray]:
    """Compute classic centrality baselines on an undirected igraph Graph.

    Includes:
      - harmonic (equivalent to QGC with linear Q, g=1/t)
      - wf_closeness (Wasserman-Faust closeness, handles disconnected graphs)
      - decay_0.5, decay_0.8 (exponential decay centrality)
      - degree (normalized degree)
      - pagerank
      - eigenvector
      - kcore (coreness)
      - betweenness (optional, can be slower on very dense/large graphs)
    """
    n = g.vcount()
    if n <= 1:
        return {k: np.zeros(n) for k in ("harmonic", "wf_closeness", "decay_0.5", "decay_0.8", "degree", "pagerank", "kcore")}

    if reach is None:
        reach = compute_reach_curves(g, directed=False)

    res: dict[str, np.ndarray] = {}
    max_d = reach.shape[1]

    # Harmonic and decay directly from reach curves (fast & exact)
    if max_d > 0:
        res["harmonic"] = reach @ decay_increments(max_d, decay="harmonic")
        res["decay_0.5"] = reach @ decay_increments(max_d, decay="exponential", delta=0.5)
        res["decay_0.8"] = reach @ decay_increments(max_d, decay="exponential", delta=0.8)
        # Wasserman-Faust closeness: (n_v / (n-1)) * (n_v / sum_{u in comp} d(u,v))
        # Exact sum of distances from reach curve: sum_{t=1}^{D} (r_v(D) - r_v(t-1)) * (n-1)
        # Wait: sum_{d=1}^D d * count(d) = sum_{t=0}^{D-1} (R_v(D) - R_v(t))
        R_mat = reach * (n - 1)
        R_tot = R_mat[:, -1]
        R_prev = np.concatenate([np.zeros((n, 1)), R_mat[:, :-1]], axis=1)
        sum_dist = np.sum(R_tot[:, None] - R_prev, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            wf = np.where(sum_dist > 0, (R_tot / (n - 1)) * (R_tot / sum_dist), 0.0)
        res["wf_closeness"] = wf
    else:
        for k in ("harmonic", "decay_0.5", "decay_0.8", "wf_closeness"):
            res[k] = np.zeros(n, dtype=np.float64)

    res["degree"] = np.asarray(g.degree(), dtype=np.float64) / float(n - 1)
    res["pagerank"] = np.asarray(g.pagerank(directed=False), dtype=np.float64)
    res["kcore"] = np.asarray(g.coreness(), dtype=np.float64)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ev = g.eigenvector_centrality(scale=True)
        res["eigenvector"] = np.asarray(ev, dtype=np.float64)
    except Exception:
        res["eigenvector"] = np.zeros(n, dtype=np.float64)

    if include_betweenness:
        res["betweenness"] = np.asarray(g.betweenness(directed=False), dtype=np.float64)

    return res
