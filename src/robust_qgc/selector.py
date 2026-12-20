"""Quantifier / andness selection rules for noisy and incomplete networks.

The perturbation-bootstrap selector is a direct application of the observed-graph
robustness estimator of Martin & Niemeyer (2019, Network Science 7(2), doi:10.1017/nws.2019.12):
the assumed error mechanism is applied repeatedly to the *observed* graph and the agreement
between the centrality ranking on the observed graph and on each re-perturbed graph is averaged.
Here that estimate is computed for every candidate power quantifier (re-using one reach matrix
per draw) and the candidate with the largest estimated agreement is selected. No clean reference
graph is used, but the procedure is conditional on a user-specified error mechanism and rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence, Union
import igraph as ig
import numpy as np

from .centrality import compute_reach_curves, qgc_multi_from_reach
from .metrics import kendall_tau, rbo, topk_jaccard
from .perturbations import (
    boundary_community_missing,
    combined_missing_spurious,
    missing_edges_degree_biased,
    missing_edges_random,
    nodes_missing_random,
    nonresponse_reconstructed,
    spurious_edges_random,
)
from .quantifiers import PowerQuantifier, Quantifier, standard_power_quantifiers

# A mechanism specification is either a registered mechanism name (used with rate ``q_est``),
# a sequence of ``(name, rate)`` pairs applied in order (a mixed / compound mechanism, in which
# case ``q_est`` is ignored), or a callable ``f(graph, rng) -> (graph, surviving_indices|None)``.
MechanismSpec = Union[
    str,
    Sequence[tuple[str, float]],
    Callable[[ig.Graph, np.random.Generator], tuple[ig.Graph, "np.ndarray | None"]],
]


@dataclass
class SelectionResult:
    selected_quantifier: PowerQuantifier
    scores_by_quantifier: dict[str, float]
    method: str
    # Per-draw agreement values (n_boot,) per candidate name; populated by the bootstrap selector.
    draws_by_quantifier: dict[str, np.ndarray] | None = field(default=None)


@dataclass
class StabilityEstimate:
    """Martin--Niemeyer-style observed-graph stability estimates for several candidates.

    ``values[f"{reference}_{metric}"]`` has shape ``(n_boot, n_candidates)``; column ``j``
    corresponds to ``candidate_names[j]``. ``reference="self"`` compares Q_p(G_obs) with
    Q_p(G_b) (self-stability); ``reference="harmonic"`` compares the observed-graph harmonic
    ranking Q_1(G_obs) with Q_p(G_b) (plug-in proxy for recovery of a fixed harmonic target).
    """

    candidate_names: list[str]
    candidate_p: np.ndarray
    values: dict[str, np.ndarray]

    def mean(self, key: str = "self_rbo", n_boot: int | None = None) -> dict[str, float]:
        arr = self.values[key]
        if n_boot is not None:
            arr = arr[: int(n_boot)]
        m = arr.mean(axis=0)
        return {name: float(v) for name, v in zip(self.candidate_names, m)}

    def argmax(self, key: str = "self_rbo", n_boot: int | None = None) -> int:
        """Index of the best candidate; ties resolve to the first candidate in list order."""
        arr = self.values[key]
        if n_boot is not None:
            arr = arr[: int(n_boot)]
        return int(np.argmax(arr.mean(axis=0)))

    def concat(self, other: "StabilityEstimate") -> "StabilityEstimate":
        if other.candidate_names != self.candidate_names:
            raise ValueError("Cannot concatenate estimates over different candidate sets")
        vals = {k: np.vstack([v, other.values[k]]) for k, v in self.values.items()}
        return StabilityEstimate(list(self.candidate_names), self.candidate_p.copy(), vals)


# Mechanism-matched a-priori lookup table (fixed before seeing a given observed graph; the values
# were set by inspecting the controlled benchmark on the same networks, i.e. not held out).
MECHANISM_RULE_DEFAULT_P: dict[str, float] = {
    "missing_edges": 0.25,
    "spurious_edges": 0.10,
    "degree_biased_peripheral": 0.25,
    "degree_biased_hub_fatigue": 2.0,
    "nonresponse_reconstructed": 2.0,
    "nodes_missing": 0.50,
    "boundary_community": 0.50,
    "combined_noise": 0.25,
}


def select_by_mechanism_rule(mechanism: str) -> PowerQuantifier:
    """Closed-form lookup mapping diagnosed error mechanism -> recommended power quantifier."""
    if mechanism not in MECHANISM_RULE_DEFAULT_P:
        raise ValueError(
            f"Unknown mechanism '{mechanism}'. Known: {sorted(MECHANISM_RULE_DEFAULT_P)}"
        )
    return PowerQuantifier(MECHANISM_RULE_DEFAULT_P[mechanism])


def _apply_mechanism(
    g: ig.Graph,
    mechanism: str,
    q: float,
    rng: np.random.Generator,
) -> tuple[ig.Graph, np.ndarray | None]:
    if mechanism == "missing_edges":
        return missing_edges_random(g, q, rng), None
    if mechanism == "spurious_edges":
        return spurious_edges_random(g, q, rng), None
    if mechanism == "degree_biased_peripheral":
        return missing_edges_degree_biased(g, q, rng, bias="peripheral"), None
    if mechanism == "degree_biased_hub_fatigue":
        return missing_edges_degree_biased(g, q, rng, bias="hub_fatigue"), None
    if mechanism == "nonresponse_reconstructed":
        return nonresponse_reconstructed(g, q, rng), None
    if mechanism == "nodes_missing":
        return nodes_missing_random(g, q, rng)
    if mechanism == "boundary_community":
        return boundary_community_missing(g, q, rng)
    if mechanism == "combined_noise":
        return combined_missing_spurious(g, q, q, rng), None
    raise ValueError(f"Unknown mechanism: {mechanism}")


def apply_mechanism_spec(
    g: ig.Graph,
    mechanism: MechanismSpec,
    q: float,
    rng: np.random.Generator,
) -> tuple[ig.Graph, np.ndarray | None]:
    """Apply a (possibly compound) mechanism specification.

    Returns ``(perturbed_graph, surviving)`` where ``surviving`` maps vertices of the perturbed
    graph to vertex indices of ``g`` (``None`` if the vertex set is unchanged).
    """
    if callable(mechanism):
        return mechanism(g, rng)
    if isinstance(mechanism, str):
        return _apply_mechanism(g, mechanism, q, rng)
    g_cur = g
    surv: np.ndarray | None = None
    for name, rate in mechanism:
        g_cur, s = _apply_mechanism(g_cur, name, float(rate), rng)
        if s is not None:
            surv = s if surv is None else surv[s]
    return g_cur, surv


def _agreement(metric: str, ref: np.ndarray, pert: np.ndarray, k_frac: float) -> float:
    if metric == "rbo":
        return rbo(ref, pert, p=0.95)
    if metric == "jaccard":
        return topk_jaccard(ref, pert, k_frac=k_frac)
    if metric == "kendall":
        return kendall_tau(ref, pert)
    raise ValueError(f"Unknown metric: {metric}")


def estimate_perturbation_stability(
    g_obs: ig.Graph,
    mechanism: MechanismSpec,
    q_est: float = 0.15,
    candidates: Sequence[PowerQuantifier] | None = None,
    n_boot: int = 8,
    metrics: Sequence[str] = ("rbo",),
    references: Sequence[str] = ("self",),
    k_frac: float = 0.05,
    decay: str = "harmonic",
    rng: np.random.Generator | None = None,
) -> StabilityEstimate:
    """Observed-graph (Martin--Niemeyer 2019 style) stability estimate for each candidate.

    For b = 1..n_boot, draws G_b ~ M(G_obs, q_est) and records the agreement between the
    reference ranking on G_obs and Q_p(G_b) for every candidate p and every requested metric
    (``"rbo"``, ``"jaccard"``, ``"kendall"``). Uses only G_obs; the result is an estimate of
    clean-to-observed agreement *conditional on* the specified mechanism and rate, obtained by
    corrupting an already-corrupted graph (plug-in), and is not unbiased in general.
    Random draws are consumed in exactly the same order as the original selector.
    """
    if candidates is None:
        candidates = standard_power_quantifiers()
    if rng is None:
        rng = np.random.default_rng(123)
    candidates = list(candidates)
    names = [c.name for c in candidates]
    harm = PowerQuantifier(1.0)

    r_obs = compute_reach_curves(g_obs, directed=False)
    s_obs = qgc_multi_from_reach(r_obs, candidates + [harm], decay=decay)

    keys = [f"{ref}_{m}" for ref in references for m in metrics]
    vals = {k: np.zeros((n_boot, len(candidates)), dtype=np.float64) for k in keys}
    for b in range(n_boot):
        g_b, surv = apply_mechanism_spec(g_obs, mechanism, q_est, rng)
        r_b = compute_reach_curves(g_b, directed=False)
        s_b = qgc_multi_from_reach(r_b, candidates, decay=decay)
        for j, cand in enumerate(candidates):
            pert = s_b[cand.name]
            for ref_kind in references:
                if ref_kind == "self":
                    ref = s_obs[cand.name]
                elif ref_kind == "harmonic":
                    ref = s_obs[harm.name]
                else:
                    raise ValueError(f"Unknown reference: {ref_kind}")
                if surv is not None:
                    ref = ref[surv]
                for m in metrics:
                    vals[f"{ref_kind}_{m}"][b, j] = _agreement(m, ref, pert, k_frac)
    return StabilityEstimate(names, np.array([c.p for c in candidates], dtype=np.float64), vals)


def select_by_perturbation_bootstrap(
    g_obs: ig.Graph,
    mechanism: MechanismSpec,
    q_est: float = 0.15,
    candidates: Sequence[PowerQuantifier] | None = None,
    n_boot: int = 8,
    metric: str = "rbo",
    k_frac: float = 0.05,
    decay: str = "harmonic",
    rng: np.random.Generator | None = None,
    reference: str = "self",
) -> SelectionResult:
    """Observed-graph perturbation-bootstrap selector (argmax of a Martin--Niemeyer estimate).

    Applies the hypothesised error mechanism (at assumed rate ``q_est``) to G_obs itself across
    ``n_boot`` replicates, estimates the agreement of each candidate quantifier's ranking on G_obs
    with its ranking on the re-perturbed graph, and returns the candidate with the largest mean
    agreement (ties: first candidate). It does not use a clean reference graph, but it is
    conditional on the specified mechanism and rate and targets self-stability
    (``reference="self"``), not recovery of clean harmonic closeness. ``reference="harmonic"``
    instead scores agreement with the observed-graph harmonic ranking (plug-in target proxy).
    """
    if candidates is None:
        candidates = standard_power_quantifiers()
    est = estimate_perturbation_stability(
        g_obs,
        mechanism,
        q_est=q_est,
        candidates=candidates,
        n_boot=n_boot,
        metrics=(metric,),
        references=(reference,),
        k_frac=k_frac,
        decay=decay,
        rng=rng,
    )
    key = f"{reference}_{metric}"
    mean_scores = est.mean(key)
    best_idx = est.argmax(key)
    draws = {name: est.values[key][:, j].copy() for j, name in enumerate(est.candidate_names)}
    method = f"bootstrap_{metric}" if reference == "self" else f"bootstrap_{reference}_{metric}"
    return SelectionResult(
        selected_quantifier=list(candidates)[best_idx],
        scores_by_quantifier=mean_scores,
        method=method,
        draws_by_quantifier=draws,
    )
