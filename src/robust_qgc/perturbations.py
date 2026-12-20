"""Network measurement-error and incompleteness perturbation models."""

from __future__ import annotations

import igraph as ig
import numpy as np


def _copy_simple_undirected(g: ig.Graph) -> ig.Graph:
    g2 = g.copy()
    if g2.is_directed():
        g2.to_undirected(mode="collapse")
    g2.simplify(multiple=True, loops=True)
    return g2


def missing_edges_random(g: ig.Graph, q: float, rng: np.random.Generator) -> ig.Graph:
    """Remove fraction q of edges uniformly at random."""
    g2 = _copy_simple_undirected(g)
    m = g2.ecount()
    k_drop = int(round(q * m))
    if k_drop <= 0 or m == 0:
        return g2
    drop_idx = rng.choice(m, size=min(k_drop, m), replace=False)
    g2.delete_edges(drop_idx.tolist())
    return g2


def spurious_edges_random(g: ig.Graph, q: float, rng: np.random.Generator) -> ig.Graph:
    """Add floor(q * |E|) spurious non-edges uniformly at random."""
    g2 = _copy_simple_undirected(g)
    n = g2.vcount()
    m = g2.ecount()
    max_possible = n * (n - 1) // 2 - m
    k_add = min(int(round(q * m)), max_possible)
    if k_add <= 0 or n < 2:
        return g2

    existing = set()
    for u, v in g2.get_edgelist():
        existing.add((u, v) if u < v else (v, u))

    added: list[tuple[int, int]] = []
    # Rejection sampling in batches (fast for sparse/medium graphs)
    while len(added) < k_add:
        need = k_add - len(added)
        batch = max(need * 3, 64)
        us = rng.integers(0, n, size=batch)
        vs = rng.integers(0, n, size=batch)
        for u, v in zip(us.tolist(), vs.tolist()):
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            if e not in existing:
                existing.add(e)
                added.append(e)
                if len(added) == k_add:
                    break

    g2.add_edges(added)
    return g2


def missing_edges_degree_biased(
    g: ig.Graph,
    q: float,
    rng: np.random.Generator,
    bias: str = "peripheral",
    gamma: float = 1.0,
) -> ig.Graph:
    """Remove fraction q of edges with degree-dependent probability.

    - bias='peripheral': low-degree edges more likely missed, weight ~ (d_u * d_v)^(-gamma).
    - bias='hub_fatigue': high-degree edges more likely missed (recall cap), weight ~ (d_u * d_v)^(+gamma).
    """
    g2 = _copy_simple_undirected(g)
    m = g2.ecount()
    k_drop = int(round(q * m))
    if k_drop <= 0 or m == 0:
        return g2

    deg = np.asarray(g2.degree(), dtype=np.float64)
    edges = np.asarray(g2.get_edgelist(), dtype=np.int64)
    prod = np.maximum(1.0, deg[edges[:, 0]] * deg[edges[:, 1]])
    if bias == "peripheral":
        weights = np.power(prod, -gamma)
    elif bias == "hub_fatigue":
        weights = np.power(prod, gamma)
    else:
        raise ValueError(f"Unknown degree bias: {bias}")

    probs = weights / np.sum(weights)
    drop_idx = rng.choice(m, size=min(k_drop, m), replace=False, p=probs)
    g2.delete_edges(drop_idx.tolist())
    return g2


def nonresponse_reconstructed(g: ig.Graph, q: float, rng: np.random.Generator) -> ig.Graph:
    """Survey non-response with symmetric (union) tie reconstruction.

    A fraction q of nodes are non-respondents. An edge {u, v} is observed iff
    at least one of u, v is a respondent (dropped iff BOTH are non-respondents).
    """
    g2 = _copy_simple_undirected(g)
    n = g2.vcount()
    k_nr = int(round(q * n))
    if k_nr <= 1 or g2.ecount() == 0:
        return g2
    nr_mask = np.zeros(n, dtype=bool)
    nr_mask[rng.choice(n, size=min(k_nr, n), replace=False)] = True

    edges = np.asarray(g2.get_edgelist(), dtype=np.int64)
    both_nr = nr_mask[edges[:, 0]] & nr_mask[edges[:, 1]]
    drop_idx = np.flatnonzero(both_nr)
    if drop_idx.size > 0:
        g2.delete_edges(drop_idx.tolist())
    return g2


def nodes_missing_random(
    g: ig.Graph, q: float, rng: np.random.Generator
) -> tuple[ig.Graph, np.ndarray]:
    """Drop fraction q of nodes uniformly at random with all their incident ties.

    Returns (induced_subgraph, surviving_node_indices).
    """
    g2 = _copy_simple_undirected(g)
    n = g2.vcount()
    k_drop = int(round(q * n))
    if k_drop <= 0:
        return g2, np.arange(n, dtype=np.int64)
    keep_n = max(2, n - k_drop)
    surviving = np.sort(rng.choice(n, size=keep_n, replace=False))
    sub = g2.induced_subgraph(surviving.tolist())
    return sub, surviving


def boundary_community_missing(
    g: ig.Graph, q: float, rng: np.random.Generator
) -> tuple[ig.Graph, np.ndarray]:
    """Boundary misspecification: drop a localized BFS ball / cluster of size ~q*n.

    Simulates omitting an entire organizational unit, classroom, or geographic region.
    Returns (induced_subgraph, surviving_node_indices).
    """
    g2 = _copy_simple_undirected(g)
    n = g2.vcount()
    k_drop = int(round(q * n))
    if k_drop <= 0 or n <= 2:
        return g2, np.arange(n, dtype=np.int64)
    k_drop = min(k_drop, n - 2)

    # Seed from a random node and expand via BFS until k_drop nodes collected
    seed = int(rng.integers(0, n))
    order, _, _ = g2.bfs(seed)
    dropped = set(order[:k_drop])
    # If component smaller than k_drop, fill from remaining nodes
    if len(dropped) < k_drop:
        rem = [v for v in range(n) if v not in dropped]
        extra = rng.choice(rem, size=k_drop - len(dropped), replace=False)
        dropped.update(extra.tolist())

    surviving = np.array([v for v in range(n) if v not in dropped], dtype=np.int64)
    sub = g2.induced_subgraph(surviving.tolist())
    return sub, surviving


def combined_missing_spurious(
    g: ig.Graph,
    q_miss: float,
    q_spur: float,
    rng: np.random.Generator,
) -> ig.Graph:
    """Simultaneous false negatives (q_miss) and false positives (q_spur * |E|)."""
    g_mid = missing_edges_random(g, q_miss, rng)
    # Match spurious count to original edge count
    n = g.vcount()
    m_orig = g.ecount()
    max_add = n * (n - 1) // 2 - g_mid.ecount()
    k_add = min(int(round(q_spur * m_orig)), max_add)
    if k_add <= 0:
        return g_mid
    existing = set()
    for u, v in g_mid.get_edgelist():
        existing.add((u, v) if u < v else (v, u))
    added: list[tuple[int, int]] = []
    while len(added) < k_add:
        need = k_add - len(added)
        batch = max(need * 3, 64)
        us = rng.integers(0, n, size=batch)
        vs = rng.integers(0, n, size=batch)
        for u, v in zip(us.tolist(), vs.tolist()):
            if u == v:
                continue
            e = (u, v) if u < v else (v, u)
            if e not in existing:
                existing.add(e)
                added.append(e)
                if len(added) == k_add:
                    break
    g_mid.add_edges(added)
    return g_mid
