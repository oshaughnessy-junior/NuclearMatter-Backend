# HS(DD2) at 100 MeV

![Median missing pressure and percentile bands](figure2.png)

[Computed values](hsdd2.csv) for the HS(DD2) curves in [Mroczek, Fig. 2](https://arxiv.org/pdf/2612.33592v1#page=3). Each row uses the same physical state across the three lattice expansion limits. The pressure deficit is the positive part of the maximum lower bound minus the table pressure, evaluated separately for each realization before taking percentiles.

| Reach | Peak median in free-pion units | Density at peak in saturation units | Last sampled positive median | Largest median vertex error |
|---|---:|---:|---:|---:|
| 2.5 | 0.88230 | 0.15699 | 0.51985 | 0.000208 |
| 3.0 | 3.11407 | 0.51985 | 1.43179 | 0.000182 |
| 3.5 | 7.60662 | 0.99056 | 2.26924 | 0.000199 |

Errors are absolute upper bounds rounded up in free-pion units. Peak locations and last positive values are grid diagnostics. The latter do not locate a phase boundary.

## Reproduction

Use the extracted [Zenodo release](https://doi.org/10.5281/zenodo.25455461) and shell variable `work` from [the six-state replay](README.md). Also install SciPy and Matplotlib. Run from this directory.

```sh
url=https://compose.obspm.fr/download//3D/Hempel_SchaffnerBielich/hs_dd2_compose/no_electrons
curl -fsSL "$url/eos.{t,nb,yq,thermo}" -o "$work/eos.#1"
PYTHONPATH="$work/qcd-eos-bounds-1.0.0" python3 figure2.py "$work/eos" "$work/hsdd2.csv"
python3 plot_figure2.py "$work/hsdd2.csv" "$work/figure2.png"
curl -fsSL https://arxiv.org/pdf/2612.33592v1 -o "$work/paper.pdf"
pdftocairo -f 3 -l 3 -svg "$work/paper.pdf" "$work/page3.svg"
python3 check_figure2.py "$work/hsdd2.csv" "$work/page3.svg"
```

The input hashes in [figure2.py](figure2.py) pin [CompOSE 17, Hempel and Schaffner-Bielich with DD2, no electrons](https://compose.obspm.fr/eos/17). The reader assumes the fixed columns and one-based indices of this release. It checks the 326 by 60 grid at T index 76. The 45 density nodes bracket the displayed 0.05–2.5 interval in saturation units. Fig. 2 uses the native density spacing of 0.04 dex, as verified by the plotted vertices. The separate 20 MeV chemical-potential sampling described in Appendix C is unnecessary for this curve.

Interpolate each row linearly in charge fraction to zero Q4. The single root lies slightly above 0.5. With neutron mass from the header, reconstruct p = n Q1, s = n Q2, μB = mₙ(1 + Q3) and ε = n mₙ(1 + Q7). The chemical potential increases strictly with density here. The maximum absolute Euler residual divided by ε + p is 6.98 × 10⁻⁶ or less. Both 100 MeV example rows match within 10⁻⁸ relative error. Those rows are independent checks on the table reader.

The calculation shares the author's lattice boundary draws and independently evaluates Eq. 1. The largest absolute discrepancy with the released evaluator over 118,170 deficits was 2.56 × 10⁻¹³ MeV/fm³. The CSV stores n and s in fm⁻³, μB in MeV and p in MeV/fm³. The ratio uses 0.16 fm⁻³. All q columns are dimensionless. The normalization assumes three ideal Bose pion species at zero chemical potential with common mass 138 MeV, giving 2.83326541 MeV/fm³ from the Bessel sum. These normalization choices were inferred from the figure and checked against its paths.

The PDF check uses Poppler 26.01.0 and arXiv v1 PDF SHA-256 `3b606fb4dab61ddb07c0166e9c1e601694ffa92b5406391ed6ce5e45376b1178`. It maps the blue paths to the nearest native density using the labeled logarithmic ticks and checks 59 median vertices and 82 band vertices within the horizontal axes. The maximum absolute band error was below 0.00020. Path simplification removes some native points. The check requires the recorded path structure and may need recalibration with other SVG converters. The r = 3.0 percentiles in the CSV are additional calculations. The paper shows bands only for 2.5 and 3.5.
