"""Perturbation bounds, local sensitivity, and reach-level SNR analysis."""

from __future__ import annotations

import numpy as np

from .centrality import decay_increments
from .quantifiers import Quantifier


def align_reach_matrices(r1: np.ndarray, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pad two reach matrices (n, D1) and (n, D2) to common width max(D1, D2).

    Since r_v(t) is constant for t >= D_i (equal to r_v(D_i)), padding repeats the last column.
    """
    n1, d1 = r1.shape
    n2, d2 = r2.shape
    if n1 != n2:
        raise ValueError(f"Node count mismatch: {n1} vs {n2}")
    d = max(d1, d2)
    if d == 0:
        return r1, r2

    def _pad(r: np.ndarray, target_d: int) -> np.ndarray:
        if r.shape[1] == target_d:
            return r
        if r.shape[1] == 0:
            return np.zeros((r.shape[0], target_d), dtype=np.float64)
        pad_width = target_d - r.shape[1]
        tail = np.repeat(r[:, -1:], pad_width, axis=1)
        return np.concatenate([r, tail], axis=1)

    return _pad(r1, d), _pad(r2, d)


def global_perturbation_bound(
    r_clean: np.ndarray,
    r_pert: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """Theorem 1 global modulus-of-continuity bound:

    |QGC(v; G') - QGC(v; G)| <= sum_t Delta g(t) * omega_Q(|r'_v(t) - r_v(t)|).
    """
    rc, rp = align_reach_matrices(r_clean, r_pert)
    if rc.shape[1] == 0:
        return np.zeros(rc.shape[0], dtype=np.float64)
    dg = decay_increments(rc.shape[1], decay=decay, delta=delta)
    diff = np.abs(rp - rc)
    return quantifier.modulus(diff) @ dg


def local_perturbation_bound(
    r_clean: np.ndarray,
    r_pert: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """Tighter localized modulus bound:

    |QGC(v; G') - QGC(v; G)| <= sum_t Delta g(t) * omega_{Q, r_v(t)}(|r'_v(t) - r_v(t)|).
    """
    rc, rp = align_reach_matrices(r_clean, r_pert)
    if rc.shape[1] == 0:
        return np.zeros(rc.shape[0], dtype=np.float64)
    dg = decay_increments(rc.shape[1], decay=decay, delta=delta)
    diff = np.abs(rp - rc)
    return quantifier.local_modulus(rc, diff) @ dg


def first_order_perturbation_approx(
    r_clean: np.ndarray,
    r_pert: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """First-order Taylor approximation of QGC(v; G') - QGC(v; G)."""
    rc, rp = align_reach_matrices(r_clean, r_pert)
    if rc.shape[1] == 0:
        return np.zeros(rc.shape[0], dtype=np.float64)
    dg = decay_increments(rc.shape[1], decay=decay, delta=delta)
    # Clamp r slightly away from 0 for derivative stability when p < 1
    r_safe = np.maximum(rc, 1.0 / max(2, rc.shape[0]))
    q_prime = quantifier.deriv(r_safe)
    return (q_prime * (rp - rc)) @ dg


def certified_pairwise_fraction(scores: np.ndarray, bounds: np.ndarray, tol: float = 0.0) -> float:
    """Fraction of strictly ordered pairs (u, v) whose order is certified preserved:

    |s_u - s_v| > bound_u + bound_v + tol.

    The default tol=0 reproduces the original exp6 numbers; use a small positive tol
    (e.g. 1e-12) to avoid certifying floating-point ties when bounds are attained.
    """
    s = np.asarray(scores, dtype=np.float64)
    b = np.asarray(bounds, dtype=np.float64)
    n = s.size
    if n <= 1:
        return 1.0
    # Compute in chunks for large n
    certified = 0
    strict_total = 0
    chunk = 512
    for i in range(0, n, chunk):
        i_end = min(n, i + chunk)
        diff = np.abs(s[i:i_end, None] - s[None, :])
        bsum = b[i:i_end, None] + b[None, :]
        # Upper triangle mask: col > row
        rows = np.arange(i, i_end)[:, None]
        cols = np.arange(n)[None, :]
        mask = cols > rows
        strict = mask & (diff > 1e-12)
        strict_total += int(np.sum(strict))
        certified += int(np.sum(strict & (diff > bsum + tol)))
    if strict_total == 0:
        return 1.0
    return certified / strict_total


def reach_level_snr_profile(
    r_clean: np.ndarray,
    r_pert_list: list[np.ndarray],
    max_t: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-hop reach perturbation diagnostics across perturbation replicates.

    For each hop t = 1, ..., T:
      - signal_var[t-1]: Var_v(r_v(t)) across nodes in clean graph
      - raw_mse[t-1]: E[(r'_v(t) - r_v(t))^2]
      - rank_noise_var[t-1]: E[(delta_v(t) - mean_v(delta_v(t)))^2]  (rank-distorting variance!)
      - snr[t-1]: signal_var[t-1] / (rank_noise_var[t-1] + 1e-15)
      - mean_reach[t-1]: mean_v(r_v(t))
    """
    if not r_pert_list:
        raise ValueError("r_pert_list must be non-empty")
    d_max = max(r_clean.shape[1], *(rp.shape[1] for rp in r_pert_list))
    if max_t is not None:
        d_max = min(d_max, max_t)

    def _fit(r: np.ndarray) -> np.ndarray:
        if r.shape[1] >= d_max:
            return r[:, :d_max]
        pad = np.repeat(r[:, -1:], d_max - r.shape[1], axis=1)
        return np.concatenate([r, pad], axis=1)

    rc = _fit(r_clean)
    signal_var = np.var(rc, axis=0)
    mean_reach = np.mean(rc, axis=0)

    raw_mses = []
    centered_vars = []
    for rp in r_pert_list:
        delta_r = _fit(rp) - rc
        raw_mses.append(np.mean(delta_r ** 2, axis=0))
        centered = delta_r - np.mean(delta_r, axis=0, keepdims=True)
        centered_vars.append(np.mean(centered ** 2, axis=0))

    raw_mse = np.mean(raw_mses, axis=0)
    rank_noise_var = np.mean(centered_vars, axis=0)
    snr = signal_var / (rank_noise_var + 1e-15)
    return {
        "hops": np.arange(1, d_max + 1),
        "mean_reach": mean_reach,
        "signal_var": signal_var,
        "raw_mse": raw_mse,
        "rank_noise_var": rank_noise_var,
        "snr": snr,
    }


# ---------------------------------------------------------------------------
# Prospective (envelope-based) certificates
# ---------------------------------------------------------------------------


def pad_reach(r: np.ndarray, width: int) -> np.ndarray:
    """Pad (or keep) a reach-type matrix to `width` hops by repeating its last column.

    Reach curves are constant beyond the finite diameter, so this is exact for reach
    matrices. For envelopes it encodes the assumption e_v(t) = e_v(T_env) for t > T_env.
    """
    r = np.asarray(r, dtype=np.float64)
    if r.shape[1] >= width:
        return r[:, :width] if r.shape[1] > width else r
    if r.shape[1] == 0:
        return np.zeros((r.shape[0], width), dtype=np.float64)
    return np.concatenate([r, np.repeat(r[:, -1:], width - r.shape[1], axis=1)], axis=1)


def envelope_local_bound(
    r_ref: np.ndarray,
    envelope: np.ndarray,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """Localized bound evaluated with a reach envelope e_v(t) instead of the realized |delta_v(t)|.

    B^env(v) = sum_t Delta g(t) * omega_{Q, r_v(t)}(e_v(t)).

    Because omega_{Q,r}(h) is non-decreasing in h, B^env(v) >= |QGC(v; G') - QGC(v; G)| for every
    G' whose reach change satisfies |delta_v(t)| <= e_v(t) for all t. Here G is the reference
    graph whose reach curve `r_ref` is known (in prospective use: the observed graph).
    """
    width = max(r_ref.shape[1], envelope.shape[1])
    if width == 0:
        return np.zeros(r_ref.shape[0], dtype=np.float64)
    rr = pad_reach(r_ref, width)
    ee = np.clip(pad_reach(envelope, width), 0.0, 1.0)
    dg = decay_increments(width, decay=decay, delta=delta)
    return quantifier.local_modulus(rr, ee) @ dg


def trivial_reach_envelope(r_ref: np.ndarray) -> np.ndarray:
    """Largest possible reach change at every hop: |delta_v(t)| <= max(r_v(t), 1 - r_v(t))."""
    r = np.asarray(r_ref, dtype=np.float64)
    return np.maximum(r, 1.0 - r)


def edit_budget_hop1_envelope(r_ref: np.ndarray, incident_edits: np.ndarray | int) -> np.ndarray:
    """Deterministic envelope from an edit budget.

    Hop 1 is controlled exactly: an edit changes deg(v) only if it is incident to v, so
    |delta_v(1)| <= a_v / N where a_v is the number of edits incident to v (or the total
    budget if incidence is unknown). For t >= 2 no non-trivial envelope follows from an edit
    count alone (a single addition or deletion can move r_v(t) by 1 - O(t/N)), so the
    trivial envelope max(r, 1 - r) is used.
    """
    r = np.asarray(r_ref, dtype=np.float64)
    n = r.shape[0]
    env = trivial_reach_envelope(r)
    if env.shape[1] == 0:
        return env
    a = np.broadcast_to(np.asarray(incident_edits, dtype=np.float64), (n,))
    env[:, 0] = np.minimum(env[:, 0], a / float(max(1, n - 1)))
    return env


def plugin_reach_envelope(
    r_ref: np.ndarray,
    r_resampled: list[np.ndarray],
    level: float = 0.95,
    inflation: float = 1.0,
) -> np.ndarray:
    """Plug-in per-node, per-hop reach envelope from re-perturbations of the reference graph.

    Given reach curves r^(b) of graphs obtained by re-applying the assumed error mechanism
    to the observed graph, returns e_v(t) = inflation * quantile_level_b |r^(b)_v(t) - r_v(t)|
    (order-statistic quantile, method='higher'; level=1 gives the maximum over draws).
    This is a heuristic high-probability envelope; its coverage of the unknown
    clean-versus-observed change must be checked empirically.
    """
    if not r_resampled:
        raise ValueError("r_resampled must be non-empty")
    width = max(r_ref.shape[1], *(rb.shape[1] for rb in r_resampled))
    rr = pad_reach(r_ref, width)
    devs = np.stack([np.abs(pad_reach(rb, width) - rr) for rb in r_resampled], axis=0)
    if level >= 1.0:
        env = devs.max(axis=0)
    else:
        env = np.quantile(devs, level, axis=0, method="higher")
    return np.minimum(inflation * env, trivial_reach_envelope(rr))


def certified_pair_errors(
    scores_ref: np.ndarray,
    bounds: np.ndarray,
    scores_target: np.ndarray,
    tol: float = 1e-12,
) -> dict[str, float]:
    """Certified pairs under margin |s_u - s_v| > B_u + B_v and their realized correctness.

    Returns counts of strict reference pairs, certified pairs, certified pairs whose strict
    order is not preserved in `scores_target` (false certificates), and pairs whose strict order
    is preserved in the target (an upper limit for any valid certificate). The margin must exceed
    the bound sum by `tol`: when a bound is attained (Remark on attainability) the exact margin
    condition is a knife edge, and floating-point rounding would otherwise certify exact ties.
    """
    s = np.asarray(scores_ref, dtype=np.float64)
    b = np.asarray(bounds, dtype=np.float64)
    st = np.asarray(scores_target, dtype=np.float64)
    n = s.size
    strict_total = certified = false_cert = preserved = 0
    chunk = 512
    for i in range(0, n, chunk):
        i_end = min(n, i + chunk)
        diff = s[i:i_end, None] - s[None, :]
        diff_t = st[i:i_end, None] - st[None, :]
        bsum = b[i:i_end, None] + b[None, :]
        mask = np.arange(n)[None, :] > np.arange(i, i_end)[:, None]
        strict = mask & (np.abs(diff) > tol)
        same = strict & (np.sign(diff) == np.sign(diff_t)) & (np.abs(diff_t) > 0.0)
        cert = strict & (np.abs(diff) > bsum + tol)
        strict_total += int(strict.sum())
        certified += int(cert.sum())
        false_cert += int((cert & ~same).sum())
        preserved += int(same.sum())
    return {
        "strict_pairs": float(strict_total),
        "certified": float(certified),
        "false_certified": float(false_cert),
        "preserved": float(preserved),
    }


def random_deletion_expected_bound(
    g,
    k: int,
    quantifier: Quantifier,
    decay: str = "harmonic",
    delta: float = 0.5,
) -> np.ndarray:
    """A-priori bound on E|QGC(v; G minus F) - QGC(v; G)| for F a uniformly random k-subset of E.

    A vertex w with d(v, w) <= t can leave the t-ball of v only if F meets a fixed shortest
    v-w path (probability <= k d(v, w) / m), so E|delta_v(t)| <= (k / (m N)) sum_{w: d<=t} d(v, w)
    (the path-hitting argument of Murai & Yoshida, 2019). If omega_Q is concave (Q_p, Yager),
    Jensen's inequality and Theorem 1 give
        E|Delta QGC(v)| <= sum_t Delta g(t) omega_Q( min(1, (k/(m N)) sum_{w: d(v,w)<=t} d(v,w)) ).
    Undirected graphs only; deletions only.
    """
    n = g.vcount()
    m = g.ecount()
    if n <= 1 or m == 0:
        return np.zeros(n, dtype=np.float64)
    N = n - 1
    dist = np.asarray(g.distances(), dtype=np.float64)
    finite = np.isfinite(dist) & (dist > 0)
    dmax = int(dist[finite].max())
    dd = np.where(finite, dist, 0.0)
    # S[v, t-1] = sum_{w: 0 < d(v,w) <= t} d(v, w)
    S = np.stack([np.where(finite & (dist <= t), dd, 0.0).sum(axis=1) for t in range(1, dmax + 1)], axis=1)
    h = np.minimum(1.0, (k / (m * N)) * S)
    return quantifier.modulus(h) @ decay_increments(dmax, decay=decay, delta=delta)


# ---------------------------------------------------------------------------
# CVaR finite-sample radius (clipped and data-adaptive DKW form)
# ---------------------------------------------------------------------------


def cvar_dkw_radius_adaptive(
    samples: np.ndarray,
    alpha: float,
    delta: float = 0.05,
    score_max: float = 1.0,
    n_nodes: int | None = None,
) -> np.ndarray:
    """Simultaneous DKW radius for lower-tail CVaR, clipped and localized to the empirical tail.

    For scores in [0, score_max] and eps = sqrt(ln(2 n / delta) / (2 M)), with probability
    >= 1 - delta simultaneously for all nodes v,
        |CVaR_hat_alpha(X_v) - CVaR_alpha(X_v)| <= min(eps / alpha, 1) * x*_v,
    where x*_v = X_{v,(ceil((alpha + eps) M))} if (alpha + eps) M <= M and score_max otherwise.
    Since x*_v <= score_max this is never larger than min(score_max, score_max * eps / alpha).
    `samples` has shape (M, n).
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    m, n = arr.shape
    nn = n if n_nodes is None else int(n_nodes)
    eps = float(np.sqrt(np.log(2.0 * max(1, nn) / delta) / (2.0 * m)))
    k_star = int(np.ceil((alpha + eps) * m - 1e-12))
    if k_star > m:
        x_star = np.full(n, float(score_max))
    else:
        x_star = np.minimum(np.sort(arr, axis=0)[max(k_star, 1) - 1], score_max)
    return min(eps / alpha, 1.0) * x_star


# ---------------------------------------------------------------------------
# Hop-level SNR: exact hop-1 moments and hop-2 non-response loss probabilities
# ---------------------------------------------------------------------------


def spurious_hop1_snr_exact(degrees: np.ndarray, k_add: int) -> dict[str, float]:
    """Exact hop-1 SNR under k_add uniformly chosen non-edges (fixed-count design).

    deg-increments are hypergeometric: X_v ~ Hyp(M0, K_v = N - d_v, k_add) with
    M0 = n N / 2 - m. Since sum_v X_v = 2 k_add, the cross-node mean shift is deterministic and
        E_v,pert[(delta_v(1) - mean)^2] = N^-2 [ mean_v Var(X_v) + (k_add / M0)^2 Var_v(d_v) ].
    """
    d = np.asarray(degrees, dtype=np.float64)
    n = d.size
    N = n - 1
    m = d.sum() / 2.0
    M0 = n * N / 2.0 - m
    eps = k_add / M0
    K = N - d
    var_x = K * eps * (1.0 - eps) * (M0 - K) / max(M0 - 1.0, 1.0)
    noise = (np.mean(var_x) + eps ** 2 * np.var(d)) / N ** 2
    signal = np.var(d) / N ** 2
    binom_noise = (np.mean(K * eps * (1.0 - eps)) + eps ** 2 * np.var(d)) / N ** 2
    return {
        "eps": eps,
        "signal_var": signal,
        "noise_var": noise,
        "snr": signal / noise,
        "noise_var_binomial_approx": binom_noise,
    }


def nonresponse_hop1_snr_exact(g, k_nr: int) -> dict[str, float]:
    """Exact hop-1 SNR under union-reconstructed non-response with k_nr non-respondents
    drawn without replacement (the benchmark design).

    delta_v(1) = -X_v / N with X_v = I_v * sum_{u in N(v)} I_u. Uses inclusion probabilities
    P_j = prod_{i<j} (k - i)/(n - i) for j distinct nodes, and the exact second moment of the
    number D of dropped edges for the cross-node mean (delta_bar = -2 D / (n N)).
    """
    d = np.asarray(g.degree(), dtype=np.float64)
    n = d.size
    N = n - 1
    m = d.sum() / 2.0
    k = float(k_nr)

    def P(j: int) -> float:
        out = 1.0
        for i in range(j):
            out *= (k - i) / (n - i)
        return max(out, 0.0)

    p2, p3, p4 = P(2), P(3), P(4)
    ex = d * p2
    ex2 = d * p2 + d * (d - 1.0) * p3
    s_pairs = float(np.sum(d * (d - 1.0)))
    e_d2 = m * p2 + s_pairs * p3 + (m * m - m - s_pairs) * p4
    noise = (np.mean(ex2) / N ** 2) - 4.0 * e_d2 / (n * N) ** 2
    signal = np.var(d) / N ** 2
    q = k / n
    # Bernoulli(q) approximation via the law of total variance
    r1 = d / N
    bern = q ** 2 * (1 - q) * (np.mean(r1) / N + q * np.mean(r1 ** 2)) + q ** 4 * np.var(r1)
    return {
        "q": q,
        "signal_var": signal,
        "noise_var": noise,
        "snr": signal / noise,
        "mean_shift": -float(np.mean(ex)) / N,
        "noise_var_bernoulli_approx": bern,
        "between_status_term": q ** 3 * (1 - q) * float(np.mean(r1 ** 2)),
    }


def nonresponse_two_hop_loss(g, q: float, k_nr: int | None = None) -> dict[str, np.ndarray]:
    """Expected hop-2 reach loss under union-reconstructed non-response.

    A 2-path v-w-u survives iff I_w = 0, or I_w = 1 and I_v = I_u = 0. Conditioning on the
    endpoints, a node u with d(v,u) = 2 and c common neighbours leaves the 2-ball of v with
    probability (1 - (1-q)^2) q^c = (2 - q) q^(c+1); a neighbour u leaves only if the edge is
    dropped (I_v = I_u = 1) and all c common neighbours are non-respondents: q^(c+2).
    These are the independent Bernoulli(q) formulas (default). If `k_nr` is given, the exact
    probabilities for k_nr non-respondents drawn without replacement (benchmark design) are used,
    via h(s, t) = P(s given nodes non-respondents and t given nodes respondents).
    Returns the expected delta_v(2) and its conditional means given I_v.
    """
    A = np.asarray(g.get_adjacency().data, dtype=np.float64)
    n = A.shape[0]
    N = n - 1
    C = A @ A  # common-neighbour counts
    np.fill_diagonal(C, 0.0)
    off = ~np.eye(n, dtype=bool)
    dist2 = (A == 0) & (C > 0) & off
    nbr = A > 0
    if k_nr is None:
        qc = np.power(q, C)
        p_d2, p_nb = (2.0 - q) * q * qc, q * q * qc
        c1_d2, c1_nb, c0_d2 = qc, q * qc, q * qc
        q_eff = q
    else:
        from scipy.special import gammaln

        k = int(k_nr)

        def h(s: np.ndarray, t: int) -> np.ndarray:
            s = np.asarray(s, dtype=np.float64)
            ok = (s <= k) & (n - s - t >= k - s) & (k - s >= 0)
            val = (gammaln(n - s - t + 1) - gammaln(k - s + 1) - gammaln(n - k - t + 1)) - (
                gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            )
            return np.where(ok, np.exp(np.where(ok, val, 0.0)), 0.0)

        q_eff = k / n
        p_d2 = h(C, 0) - h(C, 2)
        p_nb = h(C + 2, 0)
        c1_d2 = h(C + 1, 0) / h(np.array(1.0), 0)
        c1_nb = h(C + 2, 0) / h(np.array(1.0), 0)
        c0_d2 = h(C + 1, 1) / h(np.array(0.0), 1)
    loss_d2 = np.where(dist2, p_d2, 0.0).sum(axis=1)
    loss_nb = np.where(nbr, p_nb, 0.0).sum(axis=1)
    cond1 = np.where(dist2, c1_d2, 0.0).sum(axis=1) + np.where(nbr, c1_nb, 0.0).sum(axis=1)
    cond0 = np.where(dist2, c0_d2, 0.0).sum(axis=1)
    return {
        "expected_delta2": -(loss_d2 + loss_nb) / N,
        "cond_mean_nonresp": -cond1 / N,
        "cond_mean_resp": -cond0 / N,
        "between_status_term": q_eff * (1 - q_eff) * ((cond1 - cond0) / N) ** 2,
    }
