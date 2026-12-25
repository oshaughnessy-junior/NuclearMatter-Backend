"""First-order phase-transition (hybrid hadron-quark) EOS + tidal junction.

The decisive check: the production enthalpy solver with the analytic tidal junction
(`tov.phase_transition.solve_hybrid`) vs an *independent* radius-domain solver with
the junction in the (H,beta) formulation (`reference.scipy_tov.solve_reference_hybrid`).
Agreement to <0.5% corroborates the junction code across two formulations.  (The
external arbiter remains RePrimAnd; see docs/environment.md.)
"""
import numpy as np
import pytest

from nmbackend.eos import HybridEOS
from nmbackend.tov.solver import _HAVE_DIFFRAX
from nmbackend.tov.phase_transition import solve_hybrid
from nmbackend.reference.scipy_tov import solve_reference_hybrid

pytestmark = pytest.mark.skipif(not _HAVE_DIFFRAX, reason="diffrax required")


def _hybrid():
    return HybridEOS(p_trans_mev=80.0, delta_eps_mev=250.0, cs2_quark=1.0)


def test_transition_metadata_sane():
    hy = _hybrid()
    tr = hy.transition
    assert tr.eps_in > tr.eps_out > 0.0     # density jumps up going inward
    assert 0.0 < tr.h_t < float(hy.segments[0].h[-1])  # within inner segment range


def test_hybrid_sequence_physical():
    hy = _hybrid()
    tr = hy.transition
    # below transition: purely hadronic; above: quark core
    lo = solve_hybrid(hy, 0.7 * tr.h_t)
    hi = solve_hybrid(hy, 1.8 * tr.h_t)
    assert float(hi.M_msun) > float(lo.M_msun)        # heavier with quark core
    assert float(hi.R_km) < float(lo.R_km)            # transition softens -> smaller R
    assert 0.0 < float(hi.Lambda) < float(lo.Lambda)  # and smaller Lambda


def test_junction_matches_independent_reference():
    hy = _hybrid()
    tr = hy.transition
    for fr in (0.7, 1.4, 2.0):                         # hadronic + two quark-core
        hc = fr * tr.h_t
        a = solve_hybrid(hy, hc, rtol=1e-9, atol=1e-11)
        b = solve_reference_hybrid(hy, hc, rtol=1e-10, atol=1e-12)
        assert abs(float(a.M_msun) - b.M_msun) <= 5e-3 * b.M_msun
        assert abs(float(a.R_km) - b.R_km) <= 5e-3 * b.R_km
        assert abs(float(a.Lambda) - b.Lambda) <= 5e-3 * abs(b.Lambda)


def test_hadronic_only_branch_matches_plain_solver():
    from nmbackend.tov.solver import solve_structure
    hy = _hybrid()
    tr = hy.transition
    _, outer = hy.segments
    hc = 0.6 * tr.h_t
    a = solve_hybrid(hy, hc)
    b = solve_structure(outer, hc, backend="diffrax")
    assert abs(float(a.Lambda) - float(b.Lambda)) <= 1e-6 * float(b.Lambda)


def test_junction_matches_smeared_transition():
    """Sign of the tidal junction.  The sharp transition with the junction must be
    the limit of the same transition smeared over a pressure width w and
    integrated by the plain solver (continuous tidal term).  On HybridEOS() at
    h_c = h_t + 0.08 the smeared Lambda converges linearly in w: -3.8e-4,
    -7.6e-5, -1.9e-5 at w = 1e-3, 2e-4, 5e-5 against the junction's 97.726.
    With the junction sign of before 2026-10-14 the hybrid gave 95.60 (-2.2%).
    (The smeared table no longer adds 1e-12 k MeV/fm^3 to every pressure,
    which left a +2e-4 floor.)"""
    from nmbackend.tov.solver import solve_structure
    hy = HybridEOS()
    hc = float(hy.transition.h_t) + 0.08
    sm = solve_structure(hy.eos_table_smeared(width_frac=5e-5), hc,
                         rtol=1e-10, atol=1e-12)
    hyb = solve_hybrid(hy, hc, rtol=1e-10, atol=1e-12)
    assert abs(float(hyb.M_msun) / float(sm.M_msun) - 1.0) < 1e-5
    assert abs(float(hyb.Lambda) / float(sm.Lambda) - 1.0) < 1e-4


def test_nudged_plateau_is_continuous():
    """A density jump at fixed p written into one table (the raw combined
    HybridEOS table), with the quark side nudged by delta p_t to make p strictly
    increasing.  Lambda from the plain solver, and from the consistent_cs2
    reference, must stay at the junction value of solve_hybrid for every delta.
    Before the chord test for jump cells, a cell between 1e3 ulp and ~3e-11 wide
    lost most of its Delta eps to the 1e10 (eps + p) clip (delta 1e-12..1e-10:
    -1.2e-2), and the reference skipped thin segments (delta 1e-11..3e-8:
    -1.24e-2).  Measured now: solver +1.43e-5 (junction bubble) up to delta 1e-8,
    -1e-8 above; reference <= 1.1e-6."""
    import math
    import jax
    import jax.numpy as jnp
    from nmbackend.eos.base import build_h_and_cs2
    from nmbackend.reference.scipy_tov import solve_reference
    from nmbackend.tov.solver import solve_structure
    hy = HybridEOS(n_hadronic=None)
    hc = float(hy.transition.h_t) + 0.08
    L = float(solve_hybrid(hy, hc, rtol=1e-10, atol=1e-12).Lambda)
    no, eo, po = hy._had_seg
    nq, eq, pq = hy._quark_seg
    pt = float(hy.p_trans_mev)
    lam = jax.jit(lambda t: solve_structure(t, hc, rtol=1e-10, atol=1e-12).Lambda)
    for d in (0.0, 1e-13, 1e-11, 1e-9, 3e-8, 1e-6, 1e-5):   # 1e-5 crosses the
        # reference's 1e-6 chord threshold (delta ~2.5e-6)
        t = build_h_and_cs2(np.concatenate([no, nq]), np.concatenate([eo, eq]),
                            np.concatenate([po, pq + d * pt]))
        assert abs(float(lam(t)) / L - 1.0) < 5e-5, d
        p_c = float(t.at_h(hc)[1])
        hr = np.interp(math.log(p_c), np.log(np.asarray(t.p)), np.asarray(t.h))
        ref = solve_reference(t, hr, rtol=1e-10, atol=1e-40, consistent_cs2=True)
        assert abs(ref.Lambda / L - 1.0) < 5e-5, d


def _percolated_eos_table(n1_fm3=0.24, n2_fm3=0.52, bump_amp=0.45,
                          cs2_high=1.0 / 3.0, n_pts=300):
    """Thermodynamically consistent 3rd/4th-order percolated EOS.

    Joins a smooth MetaModel hadronic segment below n1_fm3 (with n_match_fac=3.0
    so no CSS jump precedes the bump) to a high-density cs2 = cs2_high branch
    above n2_fm3 via a continuous cs2(n) bump with a kink in d(cs2)/dn at n1_fm3
    (C^0 cs2, 3rd-order) and a C^1 join at n2_fm3 where d(cs2)/dn = 0 on both
    sides with a kink in d^2(cs2)/dn^2 (4th-order) (cf. Clevinger+2026
    arXiv:2506.24069 and Hammond+2026 arXiv:2508.10698).  Integrating
    d(ln mu)/d(ln n) = cs2(n) and dp/dn = mu * cs2(n) with eps = mu * n - p
    enforces exact T=0 consistency.
    """
    from nmbackend.eos.base import build_h_and_cs2
    from nmbackend.eos.metamodel import DEFAULT_PARAMS, MetaModelEOS

    base = MetaModelEOS().eos_table(params=dict(DEFAULT_PARAMS, n_match_fac=3.0))
    n_b = np.asarray(base.n, dtype=float)
    e_b = np.asarray(base.eps_mevfm3, dtype=float)
    p_b = np.asarray(base.p_mevfm3, dtype=float)
    c_b = np.asarray(base.cs2, dtype=float)

    mask = n_b < n1_fm3
    i1 = int(np.sum(mask)) - 1
    n1 = n_b[i1]
    e1 = e_b[i1]
    p1 = p_b[i1]
    mu1 = (e1 + p1) / n1
    cs2_1 = float(np.clip(c_b[i1], 0.02, 0.45))
    assert cs2_1 == float(c_b[i1]), f"cs2_1 clipped at n1={n1}: {c_b[i1]}"

    n_hi = np.geomspace(n1, 1.6, n_pts)
    ln_n = np.log(n_hi)
    x = np.clip((ln_n - np.log(n1)) / (np.log(n2_fm3) - np.log(n1)), 0.0, 1.0)
    step = 3.0 * x ** 2 - 2.0 * x ** 3
    cs2_hi = cs2_1 + (cs2_high - cs2_1) * step + bump_amp * np.sin(np.pi * x) ** 2
    assert np.all((cs2_hi > 0.0) & (cs2_hi <= 1.0))

    dln_n = np.diff(ln_n)
    ln_mu = np.empty_like(n_hi)
    ln_mu[0] = np.log(mu1)
    ln_mu[1:] = ln_mu[0] + np.cumsum(0.5 * (cs2_hi[:-1] + cs2_hi[1:]) * dln_n)
    mu_hi = np.exp(ln_mu)

    dn = np.diff(n_hi)
    integrand = mu_hi * cs2_hi
    p_hi = np.empty_like(n_hi)
    p_hi[0] = p1
    p_hi[1:] = p1 + np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * dn)
    e_hi = mu_hi * n_hi - p_hi

    n_all = np.concatenate([n_b[:i1], n_hi])
    e_all = np.concatenate([e_b[:i1], e_hi])
    p_all = np.concatenate([p_b[:i1], p_hi])
    return build_h_and_cs2(n_all, e_all, p_all)


def test_percolated_higher_order_transition_matches_reference():
    """Adversarial 3rd/4th-order percolated EOS (Clevinger+2026 / Hammond+2026):
    verify diffrax Hermite tidal solve agrees with the independent radius-domain
    SciPy (H, beta) reference across pre-bump, in-bump, and post-bump central
    enthalpies, and that an earlier (<2 n_sat) cs2 bump increases R(1.4) and
    Lambda(1.4) at fixed M = 1.4 M_sun (Tan+2022 arXiv:2106.03890,
    Yao+2024 arXiv:2311.18819)."""
    from nmbackend.reference.scipy_tov import solve_reference
    from nmbackend.tov import build_family
    from nmbackend.tov.family import default_hc_grid
    from nmbackend.tov.solver import solve_structure

    early = _percolated_eos_table(n1_fm3=0.24, n2_fm3=0.52, bump_amp=0.45)
    late = _percolated_eos_table(n1_fm3=0.40, n2_fm3=0.72, bump_amp=0.45)

    for tab, n1_fm3, n2_fm3, hcs in (
        (early, 0.24, 0.52, (0.05, 0.25, 0.45)),
        (late, 0.40, 0.72, (0.12, 0.28, 0.50)),
    ):
        assert np.all(np.diff(np.asarray(tab.p)) > 0.0)
        assert np.all(np.diff(np.asarray(tab.eps)) > 0.0)
        n_arr = np.asarray(tab.n, dtype=float)
        h_arr = np.asarray(tab.h, dtype=float)
        h_n1 = float(np.interp(n1_fm3, n_arr, h_arr))
        h_n2 = float(np.interp(n2_fm3, n_arr, h_arr))
        assert hcs[0] < h_n1 < hcs[1] < h_n2 < hcs[2], (hcs, h_n1, h_n2)
        for hc in hcs:
            a = solve_structure(tab, hc, rtol=1e-9, atol=1e-11)
            b = solve_reference(tab, hc, rtol=1e-10, atol=1e-12,
                                consistent_cs2=True)
            assert abs(float(a.M_msun) - b.M_msun) <= 1e-3 * b.M_msun
            assert abs(float(a.R_km) - b.R_km) <= 1e-3 * b.R_km
            assert abs(float(a.Lambda) - b.Lambda) <= 2e-3 * abs(b.Lambda)

    def _obs_at_1p4(tab):
        fam = build_family(tab, default_hc_grid(tab, 50), rtol=1e-7, atol=1e-9)
        m = np.asarray(fam.M_msun)
        r = np.asarray(fam.R_km)
        lam = np.asarray(fam.Lambda)
        top = int(np.argmax(np.where(np.asarray(fam.stable), m, -np.inf)))
        assert np.all(np.diff(m[:top + 1]) > 0.0)
        assert m[0] < 1.4 < m[top]
        r14 = float(np.interp(1.4, m[:top + 1], r[:top + 1]))
        l14 = float(np.interp(1.4, m[:top + 1], lam[:top + 1]))
        return r14, l14

    r14_early, l14_early = _obs_at_1p4(early)
    r14_late, l14_late = _obs_at_1p4(late)
    assert r14_early > r14_late + 0.2
    assert l14_early > l14_late
