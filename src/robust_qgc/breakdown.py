"""Adversarial top-k breakdown point analysis as a function of andness."""

from __future__ import annotations

from dataclasses import dataclass
import igraph as ig
import numpy as np

from .centrality import compute_reach_curves, qgc_from_reach
from .metrics import topk_set
from .quantifiers import Quantifier


@dataclass
class BreakdownResult:
    target_node: int
    initial_rank: int
    k: int
    budget_used: int
    demoted: bool
    final_rank: int


def _rank_of_node(scores: np.ndarray, v: int) -> int:
    """1-based rank of node v (1 = highest score, ties broken by smaller index)."""
    order = np.argsort(-scores, kind="mergesort")
    return int(np.flatnonzero(order == v)[0]) + 1


def targeted_incident_deletion_breakdown(
    g: ig.Graph,
    target_v: int,
    k: int,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
    max_budget: int = 25,
    max_candidates: int | None = 20,
) -> BreakdownResult:
    """Heuristic (greedy) attack budget for pushing top-k node `target_v` below rank k.

    At each step every candidate incident edge is tried; the attack stops as soon as a
    single deletion demotes `target_v`, otherwise it deletes the edge that minimizes the
    margin of `target_v` over the current (k+1)-th ranked node. With the default
    ``max_candidates=20``, for targets of degree > 20 only 20 candidate edges are tried per
    step (the 15 highest-degree and 5 lowest-degree neighbors); ``max_candidates=None``
    evaluates every incident edge at every step ("full-candidate greedy").

    Interpretation: if ``demoted`` is True, ``budget_used`` is an upper bound on the
    minimum number of incident deletions needed (the true minimum within this threat
    model). If ``demoted`` is False, ``budget_used`` equals ``max_budget`` (the cap) and
    only shows that this heuristic did not succeed within the cap; it is NOT a lower
    bound on the minimum. Use :func:`exact_incident_deletion_search` for certified
    lower bounds / exact minima on small instances. Ranks break ties by node index.
    """
    g_cur = g.copy()
    reach0 = compute_reach_curves(g_cur, directed=False)
    scores0 = qgc_from_reach(reach0, quantifier, decay=decay, delta=delta)
    init_rank = _rank_of_node(scores0, target_v)
    if init_rank > k:
        return BreakdownResult(target_v, init_rank, k, 0, True, init_rank)

    budget = 0
    cur_rank = init_rank
    while budget < max_budget:
        inc_edges = g_cur.incident(target_v)
        if not inc_edges:
            break

        # Evaluate candidate deletions; to stay fast on high-degree hubs, prioritize
        # neighbors with highest degree / score if degree > 20
        if max_candidates is not None and len(inc_edges) > max_candidates:
            nbrs = [
                g_cur.es[eid].target if g_cur.es[eid].source == target_v else g_cur.es[eid].source
                for eid in inc_edges
            ]
            # Mix top-15 highest-degree neighbors and 5 lowest-degree (bridge candidates)
            degs = np.array([g_cur.degree(u) for u in nbrs])
            n_top = int(round(0.75 * max_candidates))
            top_idx = np.argsort(-degs)[:n_top]
            bot_idx = np.argsort(degs)[: max_candidates - n_top]
            cand_idx = sorted(set(top_idx.tolist()) | set(bot_idx.tolist()))
            cand_edges = [inc_edges[i] for i in cand_idx]
        else:
            cand_edges = inc_edges

        best_eid = None
        best_margin = float("inf")
        best_rank = cur_rank

        for eid in cand_edges:
            g_tmp = g_cur.copy()
            g_tmp.delete_edges([eid])
            r_tmp = compute_reach_curves(g_tmp, directed=False)
            s_tmp = qgc_from_reach(r_tmp, quantifier, decay=decay, delta=delta)
            rank_tmp = _rank_of_node(s_tmp, target_v)
            # Margin = score(target_v) - score(k-th rival)
            order = np.argsort(-s_tmp, kind="mergesort")
            kth_score = s_tmp[order[k - 1]] if rank_tmp <= k else s_tmp[order[k - 1]]
            # Specifically margin relative to the (k+1)-th node (or k-th if already demoted)
            rival_idx = order[k] if k < len(order) else order[-1]
            margin = float(s_tmp[target_v] - s_tmp[rival_idx])
            if rank_tmp > k:
                # Immediately achieved demotion!
                return BreakdownResult(target_v, init_rank, k, budget + 1, True, rank_tmp)
            if margin < best_margin:
                best_margin = margin
                best_eid = eid
                best_rank = rank_tmp

        if best_eid is None:
            break
        g_cur.delete_edges([best_eid])
        budget += 1
        cur_rank = best_rank

    return BreakdownResult(target_v, init_rank, k, budget, cur_rank > k, cur_rank)


def decoy_addition_breakdown(
    g: ig.Graph,
    target_v: int,
    k: int,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
    max_budget: int = 25,
) -> BreakdownResult:
    """Heuristic (greedy) non-incident decoy-addition attack budget.

    The adversary is NOT allowed to touch edges incident to `target_v` (non-incident decoy attack),
    instead adding edges to the strongest rival outside the top-k (the current rank k+1 node) to
    boost it into the top-k and push `target_v` below rank k. Per step only 15 candidate partners
    (ranked by degree x distance from the rival) are tried. As for
    :func:`targeted_incident_deletion_breakdown`, a success gives an upper bound on the minimum
    number of non-incident additions; a failure (``budget_used == max_budget``) is not a lower bound.
    """
    g_cur = g.copy()
    n = g_cur.vcount()
    reach0 = compute_reach_curves(g_cur, directed=False)
    scores0 = qgc_from_reach(reach0, quantifier, decay=decay, delta=delta)
    init_rank = _rank_of_node(scores0, target_v)
    if init_rank > k:
        return BreakdownResult(target_v, init_rank, k, 0, True, init_rank)

    # Identify top rival just outside top-k (rank k+1)
    order0 = np.argsort(-scores0, kind="mergesort")
    if k >= n:
        return BreakdownResult(target_v, init_rank, k, max_budget, False, init_rank)

    # We boost the highest-scoring non-top-k rival at each step by connecting it to a distant hub
    budget = 0
    cur_rank = init_rank
    cur_scores = scores0

    while budget < max_budget:
        order = np.argsort(-cur_scores, kind="mergesort")
        # Pick the top-3 rivals just outside top-k (or rank k+1)
        rival = int(order[k])
        if rival == target_v:
            break

        # Candidate partners for `rival`: non-neighbors excluding target_v, prioritizing
        # high-degree or high-centrality nodes far from `rival`
        nbrs = set(g_cur.neighbors(rival))
        nbrs.add(rival)
        nbrs.add(target_v)
        dist_from_rival = np.asarray(g_cur.distances(source=[rival], mode="all")[0], dtype=np.float64)
        degs = np.asarray(g_cur.degree(), dtype=np.float64)

        candidates = [u for u in range(n) if u not in nbrs]
        if not candidates:
            break

        # Score candidate endpoints: prioritize high-degree nodes at distance >= 2
        cand_arr = np.array(candidates, dtype=np.int64)
        d_vals = np.where(np.isfinite(dist_from_rival[cand_arr]), dist_from_rival[cand_arr], 10.0)
        heur = degs[cand_arr] * d_vals
        top_cands = cand_arr[np.argsort(-heur)[:15]].tolist()

        best_u = None
        best_gap = float("inf")
        best_scores = cur_scores
        best_rank = cur_rank

        for u in top_cands:
            g_tmp = g_cur.copy()
            g_tmp.add_edges([(rival, u)])
            r_tmp = compute_reach_curves(g_tmp, directed=False)
            s_tmp = qgc_from_reach(r_tmp, quantifier, decay=decay, delta=delta)
            rank_tmp = _rank_of_node(s_tmp, target_v)
            if rank_tmp > k:
                return BreakdownResult(target_v, init_rank, k, budget + 1, True, rank_tmp)
            gap = float(s_tmp[target_v] - s_tmp[rival])
            if gap < best_gap:
                best_gap = gap
                best_u = u
                best_scores = s_tmp
                best_rank = rank_tmp

        if best_u is None:
            break
        g_cur.add_edges([(rival, best_u)])
        budget += 1
        cur_scores = best_scores
        cur_rank = best_rank

    return BreakdownResult(target_v, init_rank, k, budget, cur_rank > k, cur_rank)


def topk_jaccard_under_targeted_removal(
    g: ig.Graph,
    k: int,
    quantifier: Quantifier,
    budgets: list[int],
    decay: str = "harmonic",
    delta: float = 0.5,
) -> dict[int, float]:
    """Global adversarial edge deletion: iteratively delete highest-betweenness/hub-incident edge."""
    g_cur = g.copy()
    r0 = compute_reach_curves(g_cur, directed=False)
    s0 = qgc_from_reach(r0, quantifier, decay=decay, delta=delta)
    top0 = topk_set(s0, k)

    max_b = max(budgets) if budgets else 0
    budget_set = set(budgets)
    out: dict[int, float] = {}
    if 0 in budget_set:
        out[0] = 1.0

    for step in range(1, max_b + 1):
        if g_cur.ecount() == 0:
            break
        # Delete edge incident to current top-k with highest product of endpoints' scores
        r_cur = compute_reach_curves(g_cur, directed=False)
        s_cur = qgc_from_reach(r_cur, quantifier, decay=decay, delta=delta)
        cur_top = topk_set(s_cur, k)
        edges = g_cur.get_edgelist()
        best_eid = -1
        best_w = -1.0
        for eid, (u, v) in enumerate(edges):
            if u in cur_top or v in cur_top:
                w = float(s_cur[u] + s_cur[v])
                if w > best_w:
                    best_w = w
                    best_eid = eid
        if best_eid < 0:
            break
        g_cur.delete_edges([best_eid])
        if step in budget_set:
            r_new = compute_reach_curves(g_cur, directed=False)
            s_new = qgc_from_reach(r_new, quantifier, decay=decay, delta=delta)
            top_new = topk_set(s_new, k)
            out[step] = len(top0 & top_new) / len(top0 | top_new)

    return out


# ---------------------------------------------------------------------------
# Margins and exact (exhaustive) attack search for small instances
# ---------------------------------------------------------------------------


def topk_margin(scores: np.ndarray, target_v: int, k: int) -> dict[str, float]:
    """Score margin of `target_v` over the (k+1)-th ranked node.

    Returns a dict with the absolute margin ``abs`` = s(v) - s(rank k+1), the relative margin
    ``rel`` = abs / s(v), and the scale-free margin ``z`` = abs / sd(scores), which is invariant to
    positive affine rescaling of the scores and therefore comparable across quantifiers.
    Ranks break ties by node index (stable sort), as in the attack functions.
    """
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    rival = int(order[k]) if k < s.size else int(order[-1])
    m = float(s[target_v] - s[rival])
    sv = float(s[target_v])
    sd = float(np.std(s))
    return {
        "abs": m,
        "rel": m / sv if sv > 0 else float("nan"),
        "z": m / sd if sd > 0 else float("nan"),
        "rival": float(rival),
    }


@dataclass
class ExactSearchResult:
    """Outcome of an exhaustive search over subsets of candidate edge edits.

    ``min_budget`` is the exact minimum subset size that demotes the target (within the given
    candidate edit set) if one was found, else None. ``lower_bound`` is certified: every subset of
    size < ``lower_bound`` was evaluated and none demoted the target. ``complete`` is True when the
    minimum was found (then ``lower_bound == min_budget``).
    """

    target_node: int
    k: int
    n_candidates: int
    min_budget: int | None
    lower_bound: int
    max_size_checked: int
    evaluations: int
    complete: bool


def _reach_fast(g: ig.Graph) -> np.ndarray:
    """Vectorized undirected reach curves (identical to ``compute_reach_curves`` for small graphs)."""
    n = g.vcount()
    if n <= 1:
        return np.zeros((n, 0), dtype=np.float64)
    d = np.asarray(g.distances(mode="all"), dtype=np.float64)
    fin = np.isfinite(d) & (d > 0)
    if not fin.any():
        return np.zeros((n, 0), dtype=np.float64)
    dint = np.where(fin, d, 0.0).astype(np.int64)
    max_d = int(dint.max())
    idx = np.arange(n, dtype=np.int64)[:, None] * (max_d + 1) + dint
    counts = np.bincount(idx[fin], minlength=n * (max_d + 1)).reshape(n, max_d + 1)[:, 1:]
    return np.cumsum(counts, axis=1, dtype=np.float64) / float(n - 1)


def _is_demoted(g: ig.Graph, target_v: int, k: int, quantifier: Quantifier, decay: str, delta: float) -> bool:
    r = _reach_fast(g) if g.vcount() <= 150 else compute_reach_curves(g, directed=False)
    s = qgc_from_reach(r, quantifier, decay=decay, delta=delta)
    return _rank_of_node(s, target_v) > k


def _n_choose(n: int, r: int) -> int:
    from math import comb

    return comb(n, r) if 0 <= r <= n else 0


def exact_edit_search(
    g: ig.Graph,
    target_v: int,
    k: int,
    quantifier: Quantifier,
    deletions: list[tuple[int, int]] | None = None,
    additions: list[tuple[int, int]] | None = None,
    max_size: int | None = None,
    max_evaluations: int = 20000,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> ExactSearchResult:
    """Exhaustive search for the smallest set of edits (from a candidate set) demoting `target_v`.

    Subset sizes 1, 2, ... are enumerated in order; the search stops at the first size containing a
    successful subset (exact minimum), at ``max_size``, or before a size whose number of subsets
    would push the total number of evaluations above ``max_evaluations``.
    """
    from itertools import combinations

    edits: list[tuple[str, tuple[int, int]]] = [("del", e) for e in (deletions or [])]
    edits += [("add", e) for e in (additions or [])]
    n_cand = len(edits)
    if max_size is None:
        max_size = n_cand
    max_size = min(max_size, n_cand)

    if _is_demoted(g, target_v, k, quantifier, decay, delta):
        return ExactSearchResult(target_v, k, n_cand, 0, 0, 0, 1, True)

    evals = 0
    lower = 1
    checked = 0
    for size in range(1, max_size + 1):
        n_sub = _n_choose(n_cand, size)
        if evals + n_sub > max_evaluations:
            break
        for combo in combinations(range(n_cand), size):
            g_tmp = g.copy()
            dels = [edits[i][1] for i in combo if edits[i][0] == "del"]
            adds = [edits[i][1] for i in combo if edits[i][0] == "add"]
            if dels:
                g_tmp.delete_edges(g_tmp.get_eids(dels, directed=False))
            if adds:
                g_tmp.add_edges(adds)
            evals += 1
            if _is_demoted(g_tmp, target_v, k, quantifier, decay, delta):
                return ExactSearchResult(target_v, k, n_cand, size, size, size, evals, True)
        checked = size
        lower = size + 1
    return ExactSearchResult(target_v, k, n_cand, None, lower, checked, evals, False)


def exact_incident_deletion_search(
    g: ig.Graph,
    target_v: int,
    k: int,
    quantifier: Quantifier,
    max_size: int | None = None,
    max_evaluations: int = 20000,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> ExactSearchResult:
    """Exact minimum number of incident deletions (all incident edges are candidates)."""
    dels = [(target_v, u) for u in g.neighbors(target_v)]
    return exact_edit_search(
        g, target_v, k, quantifier, deletions=dels, max_size=max_size,
        max_evaluations=max_evaluations, decay=decay, delta=delta,
    )


def exact_decoy_addition_search(
    g: ig.Graph,
    target_v: int,
    k: int,
    quantifier: Quantifier,
    max_size: int = 1,
    max_evaluations: int = 200000,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> ExactSearchResult:
    """Exact minimum number of non-incident edge additions (all non-edges avoiding `target_v`)."""
    n = g.vcount()
    adj = set(tuple(sorted(e)) for e in g.get_edgelist())
    adds = [
        (a, b)
        for a in range(n)
        for b in range(a + 1, n)
        if a != target_v and b != target_v and (a, b) not in adj
    ]
    return exact_edit_search(
        g, target_v, k, quantifier, additions=adds, max_size=max_size,
        max_evaluations=max_evaluations, decay=decay, delta=delta,
    )


def censored_budget_summary(budgets, demoted, cap: int) -> dict[str, float]:
    """Censoring-aware summary of heuristic attack budgets.

    Failed attacks are right-censored at ``cap`` (the heuristic did not succeed within the cap).
    Returns the success rate, the restricted mean ``E[min(T, cap)]`` (failures counted as ``cap``;
    this equals the naive mean of ``budget_used`` reported by the attack functions), the mean
    among successful attacks only, and the Kaplan--Meier median of the success time (NaN when fewer
    than half of the attacks succeed within the cap, i.e. median > cap). With only administrative
    censoring at the cap, the Kaplan--Meier estimate equals the empirical success CDF.
    """
    b = np.asarray(budgets, dtype=np.float64)
    d = np.asarray(demoted, dtype=bool)
    if b.size == 0:
        return {"n": 0, "success_rate": float("nan"), "restricted_mean": float("nan"),
                "mean_if_success": float("nan"), "km_median": float("nan")}
    t = np.where(d, np.minimum(b, cap), cap)
    succ_times = np.sort(b[d])
    km_median = float("nan")
    if succ_times.size >= 0.5 * b.size and succ_times.size > 0:
        idx = int(np.ceil(0.5 * b.size)) - 1
        km_median = float(succ_times[idx])
    return {
        "n": int(b.size),
        "success_rate": float(d.mean()),
        "restricted_mean": float(t.mean()),
        "mean_if_success": float(b[d].mean()) if d.any() else float("nan"),
        "km_median": km_median,
    }
