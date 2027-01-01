"""Symmetric, planar Woods–Saxon trial surface (Lopes, arXiv:2612.49668v1).

Equations 39–50 use local homogeneous fields and their leading gradients.
No Coulomb, isovector, shell or crust matching terms enter this diagnostic.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import HBARC
from . import rmft


class TrialSurface(NamedTuple):
    bulk: jax.Array         # coefficient of d [MeV/fm^3]
    gradient: jax.Array     # coefficient of 1/d [MeV/fm]
    d: jax.Array            # diffuseness [fm]
    sigma: jax.Array        # tension [MeV/fm^2]
    a_s: jax.Array          # surface coefficient [MeV]
    valid: jax.Array


def woods_saxon(state, n0, *, order=64):
    """Minimize d*bulk + gradient/d at supplied saturation density [fm^-3].

    state(n) returns (energy per baryon, bare sigma, bare omega), all MeV.
    A constant rest mass cancels. Use static Gauss order and float64.
    The caller must verify saturation. A failed minimum gives NaN outputs.
    """
    if order < 2:
        raise ValueError("order must be at least two")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = jnp.asarray((nodes + 1) / 2)
    dn = jnp.asarray(weights) * n0 / 2
    e0 = state(n0)[0]

    def terms(t):
        n = n0 * t
        (e, _, _), (_, ds, dw) = jax.jvp(state, (n,), (jnp.ones_like(n),))
        # MeV fields differentiated with respect to fm^-3 need one hbar*c.
        return (e - e0) / (1 - t), (ds**2 - dw**2) * n * (1 - t) / (2 * HBARC)

    a, b = jax.vmap(terms)(x)
    bulk, gradient = dn @ a, dn @ b
    valid = (n0 > 0) & (bulk > 0) & (gradient > 0) & jnp.isfinite(bulk + gradient)
    d = jnp.sqrt(jnp.where(valid, gradient / bulk, jnp.nan))
    sigma = 2 * bulk * d
    area = 4 * jnp.pi * (3 / (4 * jnp.pi * n0)) ** (2 / 3)
    return TrialSurface(bulk, gradient, d, sigma, area * sigma, valid)


def rmft_surface(params, n0, *, ms_mev, mv_mev, order=64):
    """Trial surface for rmft.RMFTEOS couplings at fixed C_sigma and C_omega.

    Supply meson masses separately. Example for Lopes Tables I–II:
    rmft_surface(rmft.GM1, 0.1532, ms_mev=512., mv_mev=783.).
    Parameter derivatives hold n0 fixed unless the caller also varies n0.
    """
    cs, cv = params["C_sigma"], params["C_omega"]
    mass = params["M_mev"] / HBARC

    def state(n):
        kf = rmft._kf(n / 2)

        def gap(phi):
            return (phi / cs + params["b"] * mass * phi**2 + params["c"] * phi**3
                    - 2 * rmft._rho_s_one(kf, mass - phi))

        # Differentiate the physical root, independent of bisection decisions.
        phi = jax.lax.custom_root(
            gap, jnp.zeros_like(n),
            lambda f, guess: rmft._solve_phi(n / 2, n / 2, params),
            lambda g, rhs: rhs / g(jnp.ones_like(rhs)),
        )
        ok = (jnp.abs(gap(phi)) < 1e-10) & (ms_mev > 0) & (mv_mev > 0)
        eps = rmft._eps_p_from_state(n, 0.5, phi, params, leptons=False)[0]
        scalar = phi * HBARC**2 / (ms_mev * jnp.sqrt(cs))
        vector = n * jnp.sqrt(cv) * HBARC**2 / mv_mev
        return jnp.where(ok, eps / n, jnp.nan), scalar, vector

    return woods_saxon(state, n0, order=order)
