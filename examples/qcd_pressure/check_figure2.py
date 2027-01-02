"""Check the native density samples against pdftocairo SVG paths on page 3."""

import argparse
import re
import xml.etree.ElementTree as ET

import numpy as np


def vertices(path):
    return np.array(re.findall(r"[ML] ([-.0-9]+) ([-.0-9]+)", path.attrib["d"]), float)


def compare(data, svg):
    # Local coordinates of the 0.1 and 1 density ticks and the 0 and 10 pressure ticks.
    x = 377.002432 + (377.002432 - 135.945924) * np.log10(data["ratio"])
    paths = ET.parse(svg).findall(".//{*}path")
    blue = "rgb(9.01947%, 30.979919%, 58.03833%)"
    lines = [
        vertices(p)
        for p in paths
        if p.get("stroke") == blue
        and "503.569" in p.get("transform", "")
        and len(vertices(p)) > 2
    ]
    bands = [
        vertices(p)
        for p in paths
        if p.get("fill") == blue and p.get("fill-opacity") == "0.18"
    ]
    if len(lines) != 3 or len(bands) != 2:
        raise ValueError(
            "Unexpected Fig. 2 paths, check PDF version and SVG conversion"
        )
    counts = {
        (3.5, 50): 26,
        (3.0, 50): 20,
        (2.5, 50): 13,
        (3.5, 16): 26,
        (3.5, 84): 27,
        (2.5, 16): 13,
        (2.5, 84): 16,
    }
    curves = {}
    for reach, line in zip((3.5, 3.0, 2.5), lines):
        curves[(reach, 50)] = line
    for reach, band in zip((3.5, 2.5), bands):
        # Poppler flattens filled polygons to page coordinates.
        local = (band - [54, 503.569]) / [0.50267, -0.50267]
        turn = np.argmax(local[:, 0])
        curves[(reach, 16)] = local[:turn]
        curves[(reach, 84)] = local[turn + 1 :]
    for (reach, q), curve in curves.items():
        xx, yy = curve.T
        use = (xx >= 63.380299) & (xx <= 472.935462)
        indices = np.argmin(abs(xx[use, None] - x), axis=1)
        if len(indices) != counts[(reach, q)]:
            raise ValueError("Unexpected number of in-frame path vertices")
        np.testing.assert_allclose(x[indices], xx[use], atol=0.015, rtol=0)
        expected = (yy[use] - 61.68361) / 26.8495919
        actual = data[f"r{reach}_q{q}"][indices]
        print(reach, q, len(indices), max(abs(expected - actual)))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("svg")
    args = parser.parse_args()
    compare(
        np.genfromtxt(args.csv, delimiter=",", names=True, deletechars=""), args.svg
    )
