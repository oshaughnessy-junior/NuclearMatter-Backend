"""Compare the scalar pressure windows with Mroczek's Zenodo 25455461 release."""

from pathlib import Path

import numpy as np
import qcd_eos_bounds as reference

from pressure_window import State, pressure_window


VOLUME = 197.3269804**3  # Convert MeV/fm^3 to MeV^4


def geq(a, b):
    """The release applies its absolute tolerance in natural units."""
    return a >= b - 1e-6 * (1 / VOLUME + np.maximum(np.abs(a), np.abs(b)))


def compare(points, boundary):
    expected = reference.evaluate(*points.T, boundary=boundary)
    if not expected.tested.all():
        raise ValueError("The six reference points must all lie outside the QCD region")
    targets = [State(t, mu, s, n, p) for t, mu, p, s, n in points]
    windows = np.empty((*expected.p_min.shape, 2))
    for k in range(boundary.n_realizations):
        anchors = [
            State(t, mu, s / VOLUME, n / VOLUME, p / VOLUME)
            for t, mu, s, n, p in zip(boundary.T, boundary.muB, boundary.s[k],
                                      boundary.nB[k], boundary.p[k])
        ]
        for i, target in enumerate(targets):
            windows[i, k] = pressure_window(target, anchors)
    lower, upper = windows.transpose(2, 0, 1)
    pressure = points[:, 2, None]
    passed = geq(pressure, lower) & geq(upper, pressure)
    np.testing.assert_array_equal(passed, expected.passed)
    for actual, wanted in [(lower, expected.p_min), (upper, expected.p_max)]:
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=1e-8)
    error = max(np.max(abs(lower - expected.p_min)), np.max(abs(upper - expected.p_max)))
    print(boundary.name, "windows", passed.size, "max error", error)
    print("pass counts in CSV order", passed.sum(axis=1))
    print("median deficits", np.median(np.maximum(lower - pressure, 0), axis=1))
    print("empty windows", (lower > upper).sum(axis=1))


if __name__ == "__main__":
    if reference.__version__ != "1.0.0":
        raise ValueError("Use qcd-eos-bounds 1.0.0 from the extracted archive")
    root = Path(reference.__file__).resolve().parents[1]
    points = np.loadtxt(root / "examples/hsdd2_points.csv", delimiter=",", skiprows=1)
    if points.shape != (6, 5):
        raise ValueError("Expected the six HS(DD2) example rows")
    for reach in (2.5, 3.0, 3.5):
        compare(points, reference.load_boundary("lattice", reach))
    compare(points, reference.load_boundary("pqcd"))
