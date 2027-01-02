"""Lopes v1 Tables I–II, plus a quadrature oracle independent of RMFT."""
import jax
import jax.numpy as jnp
import pytest

from nmbackend.constants import HBARC
from nmbackend.eos.rmft import GM1
from nmbackend.eos.rmf_surface import woods_saxon, rmft_surface


def test_polynomial_and_no_minimum():
    n0 = 0.16
    def state(n):
        return (n0 - n)**2, 3*n, n

    r = woods_saxon(state, n0, order=4)
    assert r.bulk == pytest.approx(n0**3/2)
    assert r.gradient == pytest.approx(4*n0**2/(6*HBARC))
    bad = woods_saxon(lambda n: ((n0-n)**2, n, 3*n), n0)
    assert not bad.valid and jnp.isnan(bad.a_s)


@pytest.mark.parametrize("cs,cv,b,c,n0,ms,mv,d,a_s", [
    (12.108, 7.132, .004138, -.003900, .1555, 495., 783., .455, 19.29),
    (11.785, 7.148, .002947, -.001070, .1532, 512., 783., .426, 19.37),
    (15.738, 10.530, .002055, -.002651, .1482, 540., 782.5, .471, 19.56),
])
def test_table_ii(cs, cv, b, c, n0, ms, mv, d, a_s):
    # Rounded inputs. IU-FSU requires an omega quartic absent in rmft.
    params = dict(GM1, C_sigma=cs, C_omega=cv, b=b, c=c)
    r = rmft_surface(params, n0, ms_mev=ms, mv_mev=mv)
    assert r.valid
    assert r.d == pytest.approx(d, abs=.0005)
    assert r.a_s == pytest.approx(a_s, abs=.01)


def test_gm1_resolution_and_derivatives():
    def energy(ms, cs, order=64):
        return rmft_surface(dict(GM1, C_sigma=cs), .1532, ms_mev=ms,
                            mv_mev=783., order=order).a_s

    args = (512., GM1["C_sigma"])
    assert energy(*args, 32) == pytest.approx(float(energy(*args)), abs=2e-5)
    f = jax.jit(energy)
    for i, step in enumerate((.01, .0001)):
        def shifted(dx):
            x = list(args)
            x[i] += dx
            return f(*x)
        fd = (shifted(step) - shifted(-step)) / (2*step)
        assert jax.grad(f, i)(*args) == pytest.approx(float(fd), rel=1e-5)
    assert jax.grad(f, 0)(*args) < 0
