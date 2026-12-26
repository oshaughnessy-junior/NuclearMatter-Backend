"""Plot the HS(DD2) part of Fig. 2 from the independent CSV."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

data = np.genfromtxt(sys.argv[1], delimiter=",", names=True, deletechars="")
fig, ax = plt.subplots(figsize=(8.5, 5.3))
fig.subplots_adjust(left=0.11, bottom=0.18, top=0.81, right=0.97)
fig.text(0.11, 0.91, "HS(DD2) pressure deficit at 100 MeV", fontsize=18, weight="bold")
fig.text(
    0.11,
    0.85,
    "CompOSE 17   /   Strong sector   /   $\\mu_Q=\\mu_S=0$   /   Lattice expansion limit $r$",
    fontsize=11,
)
x = data["ratio"]
ax.set_xscale("log")
ax.axhline(1, color="#737a84", lw=1)
for reach, color, style in [
    (3.5, "#13457b", "-"),
    (3.0, "#bc4616", "--"),
    (2.5, "#007967", ":"),
]:
    median = data[f"r{reach}_q50"]
    if reach != 3:
        ax.fill_between(
            x, data[f"r{reach}_q16"], data[f"r{reach}_q84"], color=color, alpha=0.14
        )
    ax.plot(x, median, ls=style, lw=2.5, color=color, label=f"r = {reach}")
    print(
        reach,
        "peak",
        median.max(),
        "at",
        x[median.argmax()],
        "last positive",
        x[median > 0][-1],
    )
ax.set(
    xlim=(0.05, 2.5),
    ylim=(0, 10),
    xlabel=r"$n_B/n_{\rm sat}$",
    ylabel=r"$\Delta p_{\rm min}/p_{\pi}^{\rm free}$",
)
ax.set_xticks([0.05, 0.1, 0.3, 1, 2.5], ["0.05", "0.1", "0.3", "1", "2.5"])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.spines[["right", "top"]].set_visible(False)
ax.legend(loc="upper left", frameon=False)
fig.text(
    0.11,
    0.037,
    "Mroczek (2026), Fig. 2   /   Medians with 16th–84th percentiles for r = 2.5 and 3.5",
    fontsize=10,
)
fig.savefig(sys.argv[2], dpi=160)
