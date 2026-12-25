"""Hierarchical cooling likelihood over EOS draws, gap models and a mass population.

For cooling source i with thermal datum d_i and age datum a_i,

    L_i(e, g, Lam) = int dM p(M | Lam, Mmax_e) int deta p(eta) int dt p(a_i | t) p_birth(t)
                     p(d_i | log10 L_gamma^inf(t; M, e, g, eta))

on a precomputed curve grid logL[M, g, eta, t] per EOS draw e (paper 7,
analyses/inference/grid).  Each star's mass, envelope and age are marginalized;
the population enters only through p(M | Lam).  Selection is a constant (clean
subsample, nmb-papers paper7 SELECTION-SCOPE option O3) unless supplied.

Pipeline:
  source_mass_kernels  -> S_i[e, g, m]  on a common fine mass grid (zero above Mmax_e)
  population_density   -> F[k, m]       unnormalized p(M | Lam_k); Z[k, e] by truncation
  log_like_grid        -> lnL[k, e, g] = sum_i ln(F @ S_i) - N ln Z
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp
from scipy.stats import norm

__all__ = ["mixture_density", "split_at_onset", "CoolingSource", "age_weights", "thermal_loglike", "source_mass_kernels",
           "IsoPopulation", "population_density", "log_like_grid", "posterior_weights",
           "star_mass_posterior"]

M_ECSN, SIG_ECSN = 1.25, 0.01
_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class CoolingSource:
    """One source; ages and luminosities in log10 (yr, erg/s).

    age: dict with "form" one of
      split_normal_log10t (mode_log10, sigma_lo, sigma_hi), loguniform_t (lo, hi),
      uniform_t (lo, hi), box_log10t (lo, hi in log10), with soft edges of width
      sigma_age_edge dex.  The stated density is read as the age posterior under a
      uniform birth rate (see age_weights); bounds-only ranges are log-uniform.
    thermal: dict with "form" one of
      split_normal_log10L (mode, sigma_lo, sigma_hi), uniform_log10L (lo, hi; soft edges),
      upper_limit (log10_L_max; P(L < max) with width sigma_lim).
    sigma_sys (dex) is added in quadrature to every thermal width (distance, atmosphere).
    """
    name: str
    age: dict
    thermal: dict
    sigma_sys: float = 0.0
    sigma_lim: float = 0.1
    sigma_age_edge: float = 0.03
    meta: dict = field(default_factory=dict)

    @property
    def kind(self):
        return "upper_limit" if self.thermal["form"] == "upper_limit" else "detection"

    @classmethod
    def from_record(cls, r, **kw):
        """From a nmb-papers paper7 analyses/inference/data/sources.json record."""
        return cls(r["name"], dict(r["age"]["likelihood"]), dict(r["thermal"]["likelihood"]),
                   meta=r, **kw)


def _soft_box_ln(x, lo, hi, s):
    z1 = (x - lo) / s
    z2 = (x - hi) / s
    left = (z1 + z2) <= 0
    a = np.where(left, log_ndtr(z1), log_ndtr(-z2))
    b = np.where(left, log_ndtr(z2), log_ndtr(-z1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log(-np.expm1(np.minimum(b - a, 0.0)))


def _soft_box(x, lo, hi, s):
    return np.exp(_soft_box_ln(x, lo, hi, s))


def _split_normal_ln(x, mode, slo, shi):
    s = np.where(x < mode, slo, shi)
    return -0.5 * ((x - mode) / s) ** 2 - np.log(np.sqrt(2 * np.pi) * 0.5 * (slo + shi))


def age_weights(log_t, src: CoolingSource) -> np.ndarray:
    """Normalized age weights per log10 t node.

    The tabulated age is read as the age posterior under a uniform birth rate,
    i.e. p(a | t) p_birth(t) dt is the stated density: split normal or uniform in
    log10 t, or uniform in t ("uniform_t", historical ages).
    """
    a, f, s = src.age, src.age["form"], src.sigma_age_edge
    if f == "split_normal_log10t":
        pa = np.exp(_split_normal_ln(log_t, a["mode_log10"], np.hypot(a["sigma_lo"], s),
                                     np.hypot(a["sigma_hi"], s)))
    elif f in ("loguniform_t", "uniform_t"):
        pa = _soft_box(log_t, np.log10(a["lo"]), np.log10(a["hi"]), s)
        if f == "uniform_t":
            pa = pa * 10.0 ** log_t
    elif f == "box_log10t":
        pa = _soft_box(log_t, a["lo"], a["hi"], s)
    else:
        raise ValueError(f)
    w = pa * np.gradient(log_t)
    return w / w.sum()


def thermal_loglike(logL, src: CoolingSource, sigma_model=0.0):
    """ln p(d_i | model log10 L) elementwise; sigma_model broadcasts against logL."""
    th, f = src.thermal, src.thermal["form"]
    extra = np.square(src.sigma_sys) + np.square(sigma_model)
    if f == "split_normal_log10L":
        slo, shi = np.sqrt(th["sigma_lo"] ** 2 + extra), np.sqrt(th["sigma_hi"] ** 2 + extra)
        return _split_normal_ln(logL, th["mode"], slo, shi)
    if f == "uniform_log10L":
        s = np.sqrt(0.03 ** 2 + extra)
        return _soft_box_ln(logL, th["lo"], th["hi"], s) - np.log(th["hi"] - th["lo"])
    if f == "upper_limit":
        s = np.sqrt(src.sigma_lim ** 2 + extra)
        return log_ndtr((th["log10_L_max"] - logL) / s)
    raise ValueError(f)


def _mass_interp_weights(M_knots, m_fine):
    """Bracketing knot indices, weights, and in-bounds mask for 1-D mass interpolation."""
    M_knots = np.asarray(M_knots, float)
    if M_knots.ndim != 1 or M_knots.size < 2 or not np.all(np.isfinite(M_knots)):
        raise ValueError("M_knots must be a finite 1-D array with at least 2 knots")
    if np.any(np.diff(M_knots) < 0):
        raise ValueError("M_knots must be sorted in ascending order")
    m_fine = np.asarray(m_fine, float)
    idx = np.clip(np.searchsorted(M_knots, m_fine) - 1, 0, M_knots.size - 2)
    dm = M_knots[idx + 1] - M_knots[idx]
    w = np.where(dm > 0, (m_fine - M_knots[idx]) / np.where(dm > 0, dm, 1.0), 0.0)
    in_bounds = np.isfinite(m_fine) & (m_fine >= M_knots[0]) & (m_fine <= M_knots[-1])
    return idx, w, in_bounds


def _interp_mass(logL, M_knots, m_fine):
    """Linear interpolation of logL[M, ...] onto m_fine (values outside the knots: nan)."""
    idx, w, in_bounds = _mass_interp_weights(M_knots, m_fine)
    w_exp = w[(...,) + (None,) * (logL.ndim - 1)]
    out = (1.0 - w_exp) * logL[idx] + w_exp * logL[idx + 1]
    out[~in_bounds] = np.nan
    return out


def split_at_onset(M_knots, n_durca, *arrays, eps=0.0):
    """Stop mass interpolation across the dUrca switch.

    Unpaired dUrca turns on as a near step in mass (the first dUrca zone drops
    log L by ~3 dex), so linear interpolation between a slow and a fast knot
    invents intermediate luminosities.  Inserts two knots at the midpoint of the
    first slow->fast pair (n_durca 0 -> >0), carrying each side's nearest values.
    With the default ``eps=0.0``, both knots sit at ``mid`` so no ``m_fine``
    node (including ``m_fine == mid``) can be linearly blended across the step.
    Returns (M_knots, *arrays) with the mass axis first in every array.
    """
    M_knots = np.asarray(M_knots, float)
    if M_knots.ndim != 1 or M_knots.size < 2 or not np.all(np.isfinite(M_knots)):
        raise ValueError("M_knots must be a finite 1-D array with at least 2 knots")
    if np.any(np.diff(M_knots) < 0):
        raise ValueError("M_knots must be sorted in ascending order")
    if eps < 0:
        raise ValueError("eps must be non-negative")
    fast = np.asarray(n_durca) > 0
    if fast.shape != M_knots.shape:
        raise ValueError("n_durca must have the same shape as M_knots")
    j = np.flatnonzero(~fast[:-1] & fast[1:])
    if j.size == 0:
        return (M_knots,) + arrays
    j = int(j[0])
    mid = 0.5 * (M_knots[j] + M_knots[j + 1])
    eps_eff = min(float(eps), 0.25 * (M_knots[j + 1] - M_knots[j]))
    M2 = np.concatenate([M_knots[:j + 1], [mid - eps_eff, mid + eps_eff], M_knots[j + 1:]])
    out = [np.concatenate([a[:j + 1], a[j:j + 1], a[j + 1:j + 2], a[j + 1:]]) for a in arrays]
    return (M2, *out)


def source_mass_kernels(logL, M_knots, log_t, sources: Sequence[CoolingSource], m_fine,
                        eta_weights=None, sigma_model=None, valid=None):
    """S[i, g, m] = sum_eta w_eta sum_t w_i(t) p(d_i | logL) for one EOS draw.

    logL: [nM, nG, nEta, nT]; M_knots ascending (top knot ~ Mmax of the draw);
    sigma_model: None, scalar, array over log_t, or array shaped like logL.  Mass points outside the knots get 0.
    valid: optional bool [nM, nG, nEta] or [nM, nG, nEta, nT]; invalid curves (evaluated on each
    source's age support) are excluded from the eta average (renormalized) and a mass point with
    no valid curve gets 0.
    """
    nM, nG, nE, nT = logL.shape
    ew = np.full(nE, 1.0 / nE) if eta_weights is None else np.asarray(eta_weights, float)
    idx, w, in_bounds = _mass_interp_weights(M_knots, m_fine)
    w_left_zero = (w == 1.0)[:, None, None]
    w_right_zero = (w == 0.0)[:, None, None]
    in_b = in_bounds[:, None, None]
    valid_arr = None
    if valid is not None:
        valid_arr = np.asarray(valid, bool)
        if valid_arr.shape not in ((nM, nG, nE), (nM, nG, nE, nT)):
            raise ValueError(
                f"valid must have shape {(nM, nG, nE)} or {(nM, nG, nE, nT)}, got {valid_arr.shape}"
            )
    L0 = np.where(np.isfinite(logL), logL, 0.0)
    full_sm = sigma_model is not None and np.ndim(sigma_model) == 4
    w4 = w[:, None, None, None]
    out = np.zeros((len(sources), len(m_fine), nG))
    for i, src in enumerate(sources):
        aw = age_weights(log_t, src)
        cols = np.nonzero(aw > 1e-5 * aw.max())[0]           # age support (weight > 1e-5 peak)
        aw_c = aw[cols]
        aw_c = aw_c / aw_c.sum()
        knot_ok = np.isfinite(logL[..., cols]).all(axis=-1)  # [M, G, E]
        if valid_arr is not None:
            knot_ok &= valid_arr if valid_arr.ndim == 3 else valid_arr[..., cols].all(axis=-1)
        ok = in_b & (w_left_zero | knot_ok[idx]) & (w_right_zero | knot_ok[idx + 1])
        wE = ew[None, None, :] * ok                           # [m, G, E]
        norm_e = wE.sum(-1)
        L_sub = L0[..., cols]
        lf = (1.0 - w4) * L_sub[idx] + w4 * L_sub[idx + 1]   # [m, G, E, t]
        if sigma_model is None:
            sm = 0.0
        elif full_sm:
            sm_sub = np.nan_to_num(np.asarray(sigma_model, float)[..., cols])
            sm = (1.0 - w4) * sm_sub[idx] + w4 * sm_sub[idx + 1]
        else:
            sm = np.broadcast_to(sigma_model, log_t.shape)[cols]
        ll = thermal_loglike(lf, src, sm)                     # [m, G, E, t]
        log_pe = logsumexp(ll + np.log(aw_c), axis=-1)        # [m, G, E]
        valid_e = wE > 0
        log_w = np.where(valid_e, np.log(np.where(valid_e, wE, 1.0)), -np.inf)
        log_terms = np.where(valid_e, log_pe + log_w, -np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_num = logsumexp(log_terms, axis=-1)
            log_den = np.log(np.where(norm_e > 0, norm_e, 1.0))
            out[i] = np.where(norm_e > 0, np.exp(log_num - log_den), 0.0)
    return out.transpose(0, 2, 1)                             # [i, G, m]


@dataclass
class IsoPopulation:
    """Isolated-NS birth masses: truncated skew-normal plus an ECSN Gaussian (W3 form)."""
    mu: np.ndarray
    sigma: np.ndarray
    alpha: np.ndarray
    f_ecsn: np.ndarray
    M_min: float = 1.0

    @property
    def n(self):
        return len(np.atleast_1d(self.mu))


def population_density(pop: IsoPopulation, m_fine):
    """Untruncated densities F[k, m] and their CDF along m_fine (for truncation)."""
    n = pop.n
    mu, sg, al, fe = (np.broadcast_to(np.asarray(x, float), (n,))[:, None]
                      for x in (pop.mu, pop.sigma, pop.alpha, pop.f_ecsn))
    m = m_fine[None, :]
    z = (m - mu) / sg
    f_sn = np.exp(-0.5 * z * z) / (sg * np.sqrt(2 * np.pi)) * (1 + erf(al * z / np.sqrt(2)))
    # CDF by trapezoid on m_fine from M_min (scipy's skewnorm.cdf is far too slow here);
    # same quadrature as the likelihood, so truncation normalizations are consistent
    fa = f_sn * (m >= pop.M_min)
    F_sn = np.concatenate([np.zeros((fa.shape[0], 1)),
                           np.cumsum(0.5 * (fa[:, 1:] + fa[:, :-1]) * np.diff(m_fine), axis=1)], 1)
    f_ec = norm.pdf(m, M_ECSN, SIG_ECSN)
    F_ec = norm.cdf(m, M_ECSN, SIG_ECSN) - norm.cdf(pop.M_min, M_ECSN, SIG_ECSN)
    above = m >= pop.M_min
    return ((1 - fe) * f_sn * above, fe * f_ec * above), ((1 - fe) * F_sn, fe * F_ec)


def _trunc_norm(cdfs, m_fine, Mmax):
    """Per-component normalizations on [M_min, Mmax_e] -> arrays [k, e]."""
    return [np.stack([np.interp(Mmax, m_fine, row) for row in C]) for C in cdfs]


def mixture_density(pop: IsoPopulation, m_fine, mmax):
    """p(M | Lam_k) on m_fine, each component truncated to [M_min, mmax] and
    renormalized, then mixed with weights (1 - f_ecsn, f_ecsn); [k, m].
    mmax: scalar or per-sample array."""
    (f_sn, f_ec), (F_sn, F_ec) = population_density(pop, m_fine)
    mm = np.broadcast_to(np.asarray(mmax, float), (pop.n,))
    Zs = np.array([np.interp(x, m_fine, r) for x, r in zip(mm, F_sn)])
    Ze = np.array([np.interp(x, m_fine, r) for x, r in zip(mm, F_ec)])
    fe = np.broadcast_to(np.asarray(pop.f_ecsn, float), (pop.n,))[:, None]
    p = ((1 - fe) * f_sn / np.where(Zs > 0, Zs, np.inf)[:, None]
         + fe * f_ec / np.where(Ze > 1e-300, Ze, np.inf)[:, None])
    return p * (m_fine[None, :] <= mm[:, None])


def log_like_grid(S, Mmax, pop: IsoPopulation, m_fine, chunk=64):
    """lnL[k, e, g] for kernels S[e, i, g, m] (all draws) and population samples k.

    Each component (skew-normal, ECSN) is renormalized on [M_min, Mmax_e] separately,
    as in nmb-papers W3 popmodel.p_mass, so f_ecsn stays the ECSN share.
    """
    S = np.asarray(S)
    nE, nI, nG, nm = S.shape
    (f_sn, f_ec), (F_sn, F_ec) = population_density(pop, m_fine)
    Zsn, Zec = _trunc_norm((F_sn, F_ec), m_fine, np.asarray(Mmax))   # [k, e]
    fe_k = np.broadcast_to(np.asarray(pop.f_ecsn, float), (pop.n,))[:, None, None, None]
    dm = np.gradient(m_fine)
    out = np.empty((pop.n, nE, nG))
    for e0 in range(0, nE, chunk):
        sl = slice(e0, min(nE, e0 + chunk))
        Se = S[sl] * dm                                                 # [e, i, g, m]
        flat = Se.reshape(-1, nm).T                                     # [m, e*i*g]
        a = (f_sn @ flat).reshape((pop.n,) + Se.shape[:3])
        b = (f_ec @ flat).reshape((pop.n,) + Se.shape[:3])
        zs, ze = Zsn[:, sl, None, None], Zec[:, sl, None, None]
        # f_sn, F_sn carry the weight (1 - f_ecsn) and f_ec, F_ec carry f_ecsn: each
        # ratio below is a unit-normalized component, so the weights are put back
        lik = (1 - fe_k) * np.where(zs > 0, a / np.where(zs > 0, zs, 1), 0.0) \
            + fe_k * np.where(ze > 1e-300, b / np.where(ze > 1e-300, ze, 1), 0.0)
        with np.errstate(divide="ignore"):
            out[:, sl, :] = np.log(lik).sum(axis=2)
    return out


def posterior_weights(lnL, ln_prior_e=None, ln_prior_g=None, ln_prior_k=None):
    """Normalized weights over the (k, e, g) product of sample/draw/gap grids.

    Population samples k are draws from the population (hyper)prior, so ln_prior_k is
    only for extra factors (e.g. a mass-proxy likelihood); EOS draws e are prior draws
    reweighted by ln_prior_e (e.g. the macroscopic likelihood).
    """
    lw = np.array(lnL, float)
    if ln_prior_k is not None:
        lw = lw + np.asarray(ln_prior_k)[:, None, None]
    if ln_prior_e is not None:
        lw = lw + np.asarray(ln_prior_e)[None, :, None]
    if ln_prior_g is not None:
        lw = lw + np.asarray(ln_prior_g)[None, None, :]
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    lz = logsumexp(lw)
    w = np.exp(lw - lz)
    return w, lz, 1.0 / np.sum(w ** 2)


def star_mass_posterior(w, S_i, Mmax, pop: IsoPopulation, m_fine):
    """Posterior density of source i's mass on m_fine, averaged over weights w[k, e, g].

    S_i: [e, g, m] kernel of that source.
    """
    (f_sn, f_ec), (F_sn, F_ec) = population_density(pop, m_fine)
    Zsn, Zec = _trunc_norm((F_sn, F_ec), m_fine, np.asarray(Mmax))
    fe_arr = np.broadcast_to(np.asarray(pop.f_ecsn, float), (pop.n,))
    out = np.zeros_like(m_fine)
    for k in np.nonzero(w.sum(axis=(1, 2)) > 1e-12 * w.sum())[0]:
        fe = fe_arr[k]
        prior = ((1 - fe) * f_sn[k][None, :] / np.where(Zsn[k] > 0, Zsn[k], np.inf)[:, None]
                 + fe * f_ec[k][None, :] / np.where(Zec[k] > 1e-300, Zec[k], np.inf)[:, None])
        prior = prior * (m_fine[None, :] <= np.asarray(Mmax)[:, None])   # [e, m]
        post = prior[:, None, :] * S_i                                    # [e, g, m]
        z = _trapz(post, m_fine, axis=-1)
        post = np.where(z[..., None] > 0, post / np.where(z > 0, z, 1)[..., None], 0.0)
        out += np.einsum("eg,egm->m", w[k], post)
    return out / w.sum()
