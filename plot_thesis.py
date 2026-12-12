"""Rekonstrukciós hibák ábrázolása gráftípus és gráfméret szerint.

Használat: python plot_thesis.py results/compare.csv abra.png
A pont a futások mediánját, a vonal a minimum és maximum közötti
tartományt jelöli.
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from summarize import colors_for, pretty, validate_data

ALGORITHMS = ["ABC", "SA_N50", "SA_N2000"]
GRAPH_TYPES = ("ER", "BA", "WS")
INK2, GRID, SURFACE = "#52514e", "#e1e0d9", "#fcfcfb"


def plot_thesis(df: pd.DataFrame, out: str) -> None:
    """A fő összehasonlító vizsgálat összesített ábrájának elkészítése."""
    validate_data(df)
    if set(df["algorithm"]) != set(ALGORITHMS):
        raise ValueError("Az ábra a compare vizsgálat eredményeihez készült.")

    df = df.assign(graph_type=df["instance"].str[:2])
    groups = [(t, n) for n in sorted(df["n"].unique()) for t in GRAPH_TYPES]
    colors = colors_for(ALGORITHMS)
    offsets = (np.arange(len(ALGORITHMS)) - 1) * 0.22

    fig, ax = plt.subplots(figsize=(max(7.5, len(groups) * 1.15), 4.2), dpi=200)
    try:
        fig.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)

        # A pont a mediánt, a vonal a teljes megfigyelt tartományt mutatja.
        for j, (algo, color) in enumerate(zip(ALGORITHMS, colors)):
            for i, (kind, n) in enumerate(groups):
                values = df.loc[
                    (df["graph_type"] == kind) & (df["n"] == n)
                    & (df["algorithm"] == algo), "eps"
                ]
                if values.empty:
                    raise ValueError(f"Hiányzó eredmény: {kind}-{n}, {algo}.")
                x = i + offsets[j]
                ax.plot([x, x], [values.min(), values.max()], color=color,
                        lw=1.5, solid_capstyle="round", zorder=2)
                ax.plot(x, values.median(), "o", ms=8, mfc=color,
                        mec=SURFACE, mew=1.5, zorder=3)

        # A nulla értékeket szimmetrikus logaritmikus skála őrzi meg.
        if (df["eps"] == 0).any():
            ax.set_yscale("symlog", linthresh=1e-12)
            ylabel = "ε (szimmetrikus logaritmikus skála)"
        else:
            ax.set_yscale("log")
            ylabel = "ε (logaritmikus skála, kisebb = jobb)"

        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{t}-{n}" for t, n in groups])
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="both", which="both", colors=INK2,
                       length=0, labelsize=9)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)

        handles = [
            Line2D([0], [0], marker="o", ls="-", lw=1.5, ms=8,
                   color=c, mfc=c, mec=SURFACE)
            for c in colors
        ]
        fig.legend(handles, [pretty(a) for a in ALGORITHMS],
                   loc="lower center", ncol=3, frameon=False,
                   fontsize=9, labelcolor=INK2)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        fig.savefig(out, facecolor=SURFACE)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="A compare vizsgálat CSV-fájlja.")
    parser.add_argument("out", help="A mentendő ábra elérési útja.")
    args = parser.parse_args()
    try:
        plot_thesis(pd.read_csv(args.csv), args.out)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Az ábra mentve: {args.out}")


if __name__ == "__main__":
    main()