"""HS(DD2), CompOSE 17, strong-sector isotherm for Mroczek Fig. 2."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import qcd_eos_bounds as reference
from scipy.special import kn

HASHES = {
    "nb": "60c14347dedc62cc6ec73b9903511f31301c9f8d8ea293898f1f0ed6461e6c75",
    "t": "040deff3603f675233ec312e637ce566785a290c9b2dda56d8e5e5ce13cb7492",
    "yq": "81762b3adb624fa6c41383a9d4fa8c64a63b2a4ce4d55a470ee76a691e9153a2",
    "thermo": "ba2d02aa24666c13f7190d4be4e33ce2d8741072ebdb18a539cc8b58563c765b",
}


def checked(prefix, key):
    path = Path(f"{prefix}.{key}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != HASHES[key]:
        raise ValueError(f"Unexpected CompOSE input {path}")
    return path


def isotherm(prefix):
    temperature, density, charge = [
        np.loadtxt(checked(prefix, key), skiprows=2) for key in ("t", "nb", "yq")
    ]
    index = temperature.tolist().index(100) + 1
    with checked(prefix, "thermo").open("rb") as source:
        mass, _, flag = map(float, next(source).split())
        if flag != 0:
            raise ValueError("Expected strong-sector data")
        rows = np.loadtxt(line for line in source if int(line[:6]) == index)
    grid = rows[np.lexsort((rows[:, 2], rows[:, 1]))].reshape(
        len(density), len(charge), -1
    )
    np.testing.assert_array_equal(
        grid[:, :, 1],
        np.broadcast_to(np.arange(1, len(density) + 1)[:, None], grid.shape[:2]),
    )
    np.testing.assert_array_equal(
        grid[:, :, 2], np.broadcast_to(np.arange(1, len(charge) + 1), grid.shape[:2])
    )
    result = []
    for n, row in zip(density, grid):
        # Include one bracketing node on each side of the plotted interval.
        if not 0.0075 <= n <= 0.44:
            continue
        mu_q = row[:, 6]
        roots = np.flatnonzero((mu_q[:-1] <= 0) & (mu_q[1:] > 0))
        if len(roots) != 1 or np.any(np.diff(mu_q) <= 0):
            raise ValueError(f"Ambiguous charge interpolation at {n}")
        j = roots.item()
        weight = -mu_q[j] / (mu_q[j + 1] - mu_q[j])
        q = row[j] + weight * (row[j + 1] - row[j])
        p, s, mu, energy = n * q[3], n * q[4], mass * (1 + q[5]), n * mass * (1 + q[9])
        residual = (energy + p - 100 * s - mu * n) / (energy + p)
        result.append(
            (n, mu, p, s, charge[j] + weight * (charge[j + 1] - charge[j]), residual)
        )
    states = np.array(result).T
    if np.any(np.diff(states[1]) <= 0):
        raise ValueError("Multiple density branches require a phase construction")
    return states


def pion_pressure():
    k = np.arange(1, 41)
    return (
        3
        * 138**2
        * 100**2
        * np.sum(kn(2, k * 1.38) / k**2)
        / (2 * np.pi**2 * 197.3269804**3)
    )


def lower_deficits(boundary, mu, p):
    """Eq. 1 in factored form, with one density at a time in memory."""
    scale = 197.3269804**3
    enthalpy = boundary.s * boundary.T + boundary.nB * boundary.muB
    thermal = boundary.s * (100 - boundary.T)
    for chemical, pressure in zip(mu, p):
        shift = thermal + boundary.nB * (chemical - boundary.muB)
        lower = boundary.p + shift * (1 + shift / (2 * enthalpy))
        yield np.maximum(lower.max(axis=1) / scale - pressure, 0)


def calculate(prefix):
    if reference.__version__ != "1.0.0":
        raise ValueError("Expected qcd-eos-bounds 1.0.0")
    n, mu, p, s, y, residual = isotherm(prefix)
    if max(abs(residual)) > 1e-4:
        raise ValueError("Euler residual exceeds 1e-4")
    # The example CSV is used only to check the independently reconstructed rows.
    path = Path(reference.__file__).resolve().parents[1] / "examples/hsdd2_points.csv"
    examples = np.loadtxt(path, delimiter=",", skiprows=1)
    for _, chemical, pressure, entropy, density in examples[examples[:, 0] == 100]:
        i = np.flatnonzero(n == density).item()
        np.testing.assert_allclose(
            [mu[i], p[i], s[i]], [chemical, pressure, entropy], rtol=1e-8
        )
    print("Euler max", max(abs(residual)), "pion", pion_pressure())
    cols = dict(n=n, ratio=n / 0.16, muB=mu, p=p, s=s, YQ=y, euler=residual)
    for reach in (2.5, 3.0, 3.5):
        result = reference.evaluate(100, mu, p, s, n, r=reach)
        if not result.tested.all():
            raise ValueError("Untested state")
        boundary = reference.load_boundary("lattice", reach)
        deficits = np.array(list(lower_deficits(boundary, mu, p)))
        np.testing.assert_allclose(deficits, result.missing_pressure, atol=1e-9, rtol=0)
        print(reach, deficits.size, np.max(abs(deficits - result.missing_pressure)))
        for percentile in (16, 50, 84):
            deficit = np.percentile(deficits, percentile, axis=1)
            cols[f"r{reach}_q{percentile}"] = deficit / pion_pressure()
    return cols


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = calculate(args.prefix)
    np.savetxt(
        args.output,
        np.array(list(data.values())).T,
        delimiter=",",
        header=",".join(data),
        comments="",
        fmt="%.12g",
    )
