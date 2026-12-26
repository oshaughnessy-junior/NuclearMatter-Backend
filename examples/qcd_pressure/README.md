# HS(DD2) pressure-window replay

The [Fig. 2 reproduction](FIGURE2.md) starts from the original CompOSE table and checks all three density curves. The six-state replay below tests the two-sided pressure window.

This standalone example checks Eqs. 1–3 of [Mroczek (2026)](https://arxiv.org/pdf/2612.33592v1) on all six HS(DD2) rows distributed with [qcd-eos-bounds 1.0.0](https://doi.org/10.5281/zenodo.25455461). It shares the author's boundary arrays and input rows. The scalar calculation factors the difference of squares and intersects bounds one realization at a time. The reference uses matrix products. This checks the pressure calculation downstream of table preparation.

## Run

From this directory with Python 3.9+ and NumPy, download and extract the release in a temporary directory. The replay reads the CSV from the extracted source tree.

```sh
python3 -B -m unittest discover -v
work=$(mktemp -d)
curl -fLsS https://zenodo.org/records/25455461/files/qcd-eos-bounds-1.0.0.zip -o "$work/release.zip"
shasum -a 256 "$work/release.zip"
unzip -q "$work/release.zip" -d "$work"
PYTHONPATH="$work/qcd-eos-bounds-1.0.0" python3 -B replay.py
```

Verify SHA-256 `cf43beb4ec54d49dcfa0b3f00d183c714f57656a336ba324d70b2b2875938b22` before extraction. The script requires exact agreement of pass masks and absolute errors below 1e-8 MeV/fm³ for both window endpoints. The mask uses the release's 1e-6 tolerance in natural units. Empty windows use the strict lower > upper comparison.

## Observed with NumPy 1.26.4

All 16,362 masks agreed. The largest endpoint difference was 5.46e-12 MeV/fm³. Each count below refers to one input row in CSV order. Each boundary realization is shared across all six states.

| Boundary | Realizations | Passing counts for rows 1–6 | Empty window counts for rows 1–6 |
|---|---:|---|---|
| Lattice 2.5 | 960 | 960 960 955 0 960 960 | 0 0 0 0 0 0 |
| Lattice 3.0 | 953 | 953 953 45 0 911 953 | 0 0 0 5 0 0 |
| Lattice 3.5 | 713 | 713 713 0 0 256 713 | 0 0 0 8 0 0 |
| pQCD | 101 | 0 101 101 101 101 101 | 101 0 0 0 0 0 |

Row 3 has T = 100 MeV and n_B = 0.15848932 fm⁻³. Median positive-part deficits are 0, 6.43255 and 21.55159 MeV/fm³ in order of increasing lattice reach. With the README's rounded arguments, `np.median(reference.evaluate(100, 785.8, 19.73, 0.662, 0.1585).missing_pressure)` gives 21.54776, reproducing the quoted 21.5 to one decimal. Keep the two input precisions distinct.

These states contain only strong-sector contributions at zero charge and strangeness chemical potentials, with rest mass included in mu_B. The example requires positive enthalpy. A negative window width precludes a pressure-only repair at fixed densities. Compatibility fractions describe the supplied realizations. A test over several states must intersect their masks within each realization. The sample gives no remnant occupancy, full CompOSE curve or beta-equilibrated constraint.
