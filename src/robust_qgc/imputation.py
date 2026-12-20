"""Simple impute/prune-then-rank helpers for observed graphs with known error mechanism and rate.

These helpers implement deliberately simple, local reconstruction baselines (link-prediction
imputation of missing ties, support-based pruning of spurious ties, and non-respondent tie
imputation) used as competing pipelines for recovering clean closeness. They are not full
probabilistic network reconstruction.
"""

from __future__ import annotations

import igraph as ig
import numpy as np
import scipy.sparse as sp


def expected_missing_count(m_obs: int, q: float) -> int:
    """Expected number of missing edges when a fraction q of the clean edges is unobserved."""
    return int(round(q / (1.0 - q) * m_obs))


def expected_spurious_count(m_obs: int, q: float) -> int:
    """Expected number of spurious edges when q * |E| false edges were added to the clean graph."""
    return int(round(q / (1.0 + q) * m_obs))


def expected_combined_counts(m_obs: int, q_miss: float, q_spur: float) -> tuple[int, int]:
    """(n_spurious, n_missing) for m_obs = (1 - q_miss + q_spur) * |E|."""
    m_clean = m_obs / (1.0 - q_miss + q_spur)
    return int(round(q_spur * m_clean)), int(round(q_miss * m_clean))


def expected_nonresponse_missing_count(m_obs: int, n: int, n_nonresp: int) -> int:
    """Expected number of ties between two non-respondents lost under union reconstruction.

    Under uniformly random non-response, a clean edge is lost with probability
    pi = k(k-1) / (n(n-1)) for k non-respondents, so the expected loss is pi / (1 - pi) * m_obs.
    """
    if n < 2 or n_nonresp < 2:
        return 0
    pi = n_nonresp * (n_nonresp - 1) / (n * (n - 1))
    return int(round(pi / (1.0 - pi) * m_obs))


def _adjacency(g: ig.Graph) -> sp.csr_matrix:
    n = g.vcount()
    e = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    data = np.ones(2 * e.shape[0], dtype=np.float64)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n))


def link_prediction_scores(
    g: ig.Graph,
    method: str = "ra",
    node_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score non-adjacent node pairs (u < v) of an undirected simple graph.

    method:
      * 'ra'     : resource allocation, sum over common neighbours w of 1/deg(w)
                   (only pairs with at least one common neighbour are returned);
      * 'aa'     : Adamic-Adar, sum over common neighbours of 1/log(deg(w));
      * 'cn'     : number of common neighbours;
      * 'pa'     : preferential attachment (deg(u)+1)(deg(v)+1) over all non-edges;
      * 'random' : constant score 1 over all non-edges.
    If ``node_mask`` is given, only pairs with both endpoints in the mask are returned
    ('pa' and 'random' require it, to keep the candidate set bounded).

    Returns (pairs of shape (K, 2), scores of shape (K,)).
    """
    n = g.vcount()
    A = _adjacency(g)
    deg = np.asarray(A.sum(axis=1)).ravel()
    if method in ("ra", "aa", "cn"):
        if method == "ra":
            w = np.divide(1.0, deg, out=np.zeros(n), where=deg > 0)
        elif method == "aa":
            w = np.divide(1.0, np.log(deg), out=np.zeros(n), where=deg > 1)
        else:
            w = np.ones(n)
        S = sp.triu((A @ sp.diags(w) @ A).tocsr(), k=1).tocoo()
        pairs = np.column_stack([S.row, S.col]).astype(np.int64)
        scores = S.data.astype(np.float64)
        if pairs.size:
            adj = np.asarray(A[pairs[:, 0], pairs[:, 1]]).ravel() > 0
            keep = (~adj) & (scores > 0)
            if node_mask is not None:
                keep &= node_mask[pairs[:, 0]] & node_mask[pairs[:, 1]]
            pairs, scores = pairs[keep], scores[keep]
        return pairs.reshape(-1, 2), scores
    if method in ("pa", "random"):
        if node_mask is None:
            raise ValueError(f"method={method!r} requires node_mask")
        idx = np.flatnonzero(node_mask)
        if idx.size < 2:
            return np.zeros((0, 2), dtype=np.int64), np.zeros(0)
        iu, iv = np.triu_indices(idx.size, k=1)
        pairs = np.column_stack([idx[iu], idx[iv]]).astype(np.int64)
        adj = np.asarray(A[pairs[:, 0], pairs[:, 1]]).ravel() > 0
        pairs = pairs[~adj]
        if method == "pa":
            scores = (deg[pairs[:, 0]] + 1.0) * (deg[pairs[:, 1]] + 1.0)
        else:
            scores = np.ones(pairs.shape[0])
        return pairs, scores
    raise ValueError(f"Unknown link-prediction method {method!r}")


def select_top(scores: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of the k largest scores, ties broken uniformly at random."""
    k = int(min(max(k, 0), scores.size))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    perm = rng.permutation(scores.size)
    order = np.lexsort((perm, -scores))
    return order[:k]


def select_weighted(scores: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k indices sampled without replacement with probability proportional to score
    (Efraimidis-Spirakis keys; zero-score items are never selected)."""
    pos = np.flatnonzero(scores > 0)
    k = int(min(max(k, 0), pos.size))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    u = rng.random(pos.size)
    keys = np.log(u) / scores[pos]
    return pos[np.argsort(-keys)[:k]]


def impute_edges(
    g: ig.Graph,
    k: int,
    rng: np.random.Generator,
    method: str = "ra",
    mode: str = "top",
    degree_bias: float = 0.0,
    node_mask: np.ndarray | None = None,
) -> tuple[ig.Graph, np.ndarray]:
    """Add up to k non-edges chosen by a link-prediction score.

    ``degree_bias`` multiplies scores by (deg(u) deg(v))^degree_bias (observed degrees), which
    encodes a known degree-dependent missingness mechanism (+1: hub fatigue, -1: peripheral).
    ``mode='top'`` adds the k highest-scoring pairs; ``mode='sample'`` draws k pairs without
    replacement with probability proportional to the score. Only pairs with positive score are
    eligible, so fewer than k edges may be added. Returns (imputed graph, added pairs).
    """
    pairs, scores = link_prediction_scores(g, method=method, node_mask=node_mask)
    if degree_bias != 0.0 and pairs.size:
        deg = np.asarray(g.degree(), dtype=np.float64)
        prod = np.maximum(1.0, deg[pairs[:, 0]] * deg[pairs[:, 1]])
        scores = scores * np.power(prod, degree_bias)
    if mode == "top":
        sel = select_top(scores, k, rng)
        sel = sel[scores[sel] > 0]
    elif mode == "sample":
        sel = select_weighted(scores, k, rng)
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    added = pairs[sel]
    g2 = g.copy()
    if added.size:
        g2.add_edges([tuple(e) for e in added.tolist()])
    return g2, added.reshape(-1, 2)


def edge_support_scores(g: ig.Graph, method: str = "ecc") -> np.ndarray:
    """Local support of every edge (in ``g.get_edgelist()`` order); low support = likely spurious.

    * 'ecc': edge clustering coefficient of Radicchi et al. (2004),
             (z_uv + 1) / min(deg(u) - 1, deg(v) - 1), with z_uv the number of triangles on the
             edge; +inf when an endpoint has degree 1 (removal would isolate it).
    * 'cn' : z_uv (common neighbours); +inf when an endpoint has degree 1.
    """
    e = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    if e.shape[0] == 0:
        return np.zeros(0)
    A = _adjacency(g)
    deg = np.asarray(A.sum(axis=1)).ravel()
    A2 = (A @ A).tocsr()
    z = np.asarray(A2[e[:, 0], e[:, 1]]).ravel()
    dmin = np.minimum(deg[e[:, 0]], deg[e[:, 1]]) - 1.0
    if method == "ecc":
        s = np.divide(z + 1.0, dmin, out=np.full(z.shape, np.inf), where=dmin > 0)
    elif method == "cn":
        s = np.where(dmin > 0, z, np.inf)
    else:
        raise ValueError(f"Unknown support method {method!r}")
    return s


def prune_edges(
    g: ig.Graph, k: int, rng: np.random.Generator, method: str = "ecc"
) -> tuple[ig.Graph, np.ndarray]:
    """Remove the k edges with the lowest local support (ties broken at random).

    Edges with infinite support (an endpoint of degree 1) are never removed.
    Returns (pruned graph, removed pairs).
    """
    s = edge_support_scores(g, method=method)
    finite = np.flatnonzero(np.isfinite(s))
    k = int(min(max(k, 0), finite.size))
    e = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    if k == 0:
        return g.copy(), np.zeros((0, 2), dtype=np.int64)
    sel = finite[select_top(-s[finite], k, rng)]
    g2 = g.copy()
    g2.delete_edges(sel.tolist())
    return g2, e[sel]
