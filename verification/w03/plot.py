#!/usr/bin/env python3
"""Regenerate the W03 velocity figure. Matplotlib is optional for verification."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import json
from moments import ARCHIVE, score
from reference import LAMBDA, bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, failures = score(json.loads(ARCHIVE.read_text()))
    if failures:
        raise ValueError(failures)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "w03-v1", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.975, bottom=.22, top=.78, wspace=.1)
    h = np.linspace(0, .5, 251)
    for ax, (band, interval), label in zip(axes, bands("baoab").items(),
                                            ("Modes 0–127", "Modes 128–255"), strict=True):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7e9")
        ax.axhline(1, color="#586979", linestyle="--", label="Continuous equilibrium")
        ax.plot(h, 1 - h*h*np.mean(LAMBDA[interval])/4, color="#136b70", lw=2,
                label="Finite-step prediction")
        points = [rows["host", name, band, "y2"] for name in ("baoab", "quarter", "half")]
        ax.errorbar([1/64, 1/4, 1/2], [p[0] for p in points], yerr=[2*p[1] for p in points],
                    fmt="o", markersize=6, color="#bc492c", capsize=4, elinewidth=1.6,
                    label="Measured ± 2 standard errors")
        ax.set(xlim=(-.015, .535), ylim=(.70, 1.035), xlabel="Time step h")
        ax.set_xticks([1/64, 1/4, 1/2], ["1/64", "1/4", "1/2"])
        ax.set_title(label, loc="left", fontsize=12, weight="bold", color="#23394a")
        for spine in ax.spines.values():
            spine.set_color("#98a6b0")
    axes[0].set_ylabel("Velocity second moment / thermal target")
    fig.suptitle("Larger time steps suppress velocity variance most in the upper modes",
                 x=.045, y=.97, ha="left", weight="bold", fontsize=15, color="#1b3143")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=10)
    fig.savefig(args.output, dpi=140, metadata={"Date": None})


if __name__ == "__main__":
    main()
