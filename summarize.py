"""Összesítő a mérési CSV-hez: táblázat, átlagos rangok, Wilcoxon-teszt, ábra.

Használat:
  python summarize.py results/compare.csv
  python summarize.py results/pls.csv

Kimenet: gráfonkénti és méretenkénti összesítés, rangok, Wilcoxon-próba és ábra.
Az ábra az ε értékét mutatja gráfonként: pont = medián a seedek között, vékony
vonal = a legjobb és legrosszabb futás. Kisebb ε = jobb. A skála logaritmikus (nulla esetén szimmetrikus logaritmikus),
mert az algoritmusok között nagyságrendi különbségek vannak. A pontos számokat
a *_summary.csv táblázat tartalmazza.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Ábra-színek (validált alappaletta, világos felület)
SURFACE, INK, INK2, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fix sorrend: kék, narancs, aqua, sárga
ORDINAL_BLUE = ["#86b6ef", "#3987e5", "#256abf", "#184f95"]  # rendezett paraméter: világostól sötétig


def pretty(algo: str) -> str:
    """Olvasható név az ábrához."""
    names = {"ABC": "ABC-NR", "SA_N50": "SA (N_sa=50)", "SA_N2000": "SA (N_sa=2000, cikk)"}
    if algo in names:
        return names[algo]
    if algo.startswith("ABC_pls"):
        return "p_ls = " + algo[len("ABC_pls"):].replace(".", ",")
    return algo


def order_algorithms(algos: list[str]) -> list[str]:
    if algos and all(a.startswith("ABC_pls") for a in algos):
        return sorted(algos, key=lambda a: float(a[len("ABC_pls"):]))
    return sorted(algos, key=lambda a: (["ABC", "SA_N50", "SA_N2000"].index(a) if a in ["ABC", "SA_N50", "SA_N2000"] else 99, a))


def colors_for(algos: list[str]) -> list[str]:
    if len(algos) > 4:
        raise ValueError("Az ábra legfeljebb 4 algoritmust kezel (több sorozatot nem érdemes "
                         "egy ábrára tenni). Szűkítsd a vizsgálatot.")
    if all(a.startswith("ABC_pls") for a in algos):
        # rendezett paraméter -> egy színárnyalat, a nagyobb érték sötétebb
        return ORDINAL_BLUE[-len(algos):] if len(algos) < 4 else ORDINAL_BLUE
    return CATEGORICAL[:len(algos)]


def plot_eps(df: pd.DataFrame, algos: list[str], instances: list[str], out_png: str) -> None:
    colors = colors_for(algos)
    k = len(algos)
    width = 0.7
    offsets = (np.arange(k) - (k - 1) / 2) * (width / k)

    fig, ax = plt.subplots(figsize=(max(7.0, 0.95 * len(instances) + 3.0), 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for j, a in enumerate(algos):
        for i, inst in enumerate(instances):
            vals = df[(df["instance"] == inst) & (df["algorithm"] == a)]["eps"]
            if vals.empty:
                continue
            x = i + offsets[j]
            ax.plot([x, x], [vals.min(), vals.max()], color=colors[j], lw=1.5,
                    solid_capstyle="round", zorder=2)
            ax.plot(x, vals.median(), "o", ms=8, mfc=colors[j], mec=SURFACE, mew=1.5, zorder=3)

    has_zero = (df["eps"] == 0).any()
    if has_zero:
        ax.set_yscale("symlog", linthresh=1e-12)
    else:
        ax.set_yscale("log")
    ax.set_xticks(range(len(instances)))
    ax.set_xticklabels(instances)
    ax.set_xlim(-0.6, len(instances) - 0.4)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", which="both", colors=INK2, length=0, labelsize=9)
    ax.tick_params(axis="y", which="minor", labelleft=False)
    ax.set_ylabel("ε (szimmetrikus logaritmikus skála)" if has_zero else
                  "ε (logaritmikus skála, kisebb = jobb)", color=INK2, fontsize=9)
    ax.set_title("Rekonstrukciós hiba gráfonként (medián és legjobb–legrosszabb futás)",
                 loc="left", color=INK, fontsize=11)

    handles = [Line2D([0], [0], marker="o", ls="-", lw=1.5, ms=8, color=colors[j],
                      mfc=colors[j], mec=SURFACE, mew=1.5) for j in range(k)]
    fig.legend(handles, [pretty(a) for a in algos], loc="lower center", ncol=k,
               frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def validate_data(df: pd.DataFrame) -> None:
    """A mérési adatok szerkezetének és teljességének ellenőrzése."""
    required = {"instance", "algorithm", "seed", "eps", "time_limit", "n",
                "runtime", "TPR", "PPV", "OPI", "density_orig", "density_rec",
                "avg_deg_orig", "avg_deg_rec", "evaluations", "iterations",
                "operator_calls", "local_search_steps", "cooling_levels",
                "final_temperature", "sizes", "graphs", "seeds", "jobs"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Hiányzó oszlopok: {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("A CSV nem tartalmaz futásokat.")
    for col in ("time_limit", "sizes", "graphs", "seeds", "jobs"):
        if df[col].isna().any() or df[col].nunique() != 1:
            raise ValueError(f"Eltérő vagy hiányzó beállítás: {col}.")
    keys = ["instance", "algorithm", "seed"]
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Hiányzó azonosító vagy duplikált futás.")
    for col in ("eps", "runtime", "evaluations", "iterations", "operator_calls", "local_search_steps"):
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f"Érvénytelen érték: {col}.")
    for col in ("TPR", "PPV", "OPI", "density_orig", "density_rec"):
        vals = df[col].dropna()
        if not vals.between(0, 1).all():
            raise ValueError(f"Érvénytelen mérőszám: {col}.")
    sizes = [int(n) for n in str(df["sizes"].iloc[0]).split()]
    graphs = int(df["graphs"].iloc[0])
    seeds = int(df["seeds"].iloc[0])
    compare = {"ABC", "SA_N50", "SA_N2000"}
    pls = {"ABC_pls0", "ABC_pls0.25", "ABC_pls0.5", "ABC_pls0.66"}
    long_ = {"ABC", "ABC_pls0.66", "SA_N50"}
    observed = set(df["algorithm"])
    algos = (compare if observed <= compare else pls if observed <= pls
             else long_ if observed == long_ else None)
    if algos is None:
        raise ValueError("Ismeretlen vagy kevert algoritmuskonfigurációk.")
    expected = {(f"{kind}-{n}" + (f"#{k}" if k > 1 else ""), a, seed)
                for n in sizes for kind in ("ER", "BA", "WS")
                for k in range(1, graphs + 1) for a in algos for seed in range(seeds)}
    actual = set(df[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"Hiányos vagy eltérő mérés: {len(expected - actual)} hiányzó, "
                         f"{len(actual - expected)} váratlan futás.")
    sa = df[df["algorithm"].str.startswith("SA_")]
    if not sa.empty and (sa[["cooling_levels", "final_temperature"]].isna().any().any()
                         or not np.isfinite(sa[["cooling_levels", "final_temperature"]]).all().all()
                         or (sa["cooling_levels"] < 0).any()):
        raise ValueError("Hiányzó vagy érvénytelen SA-statisztika.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="A mérőszkript kimenete.")
    args = ap.parse_args()
    try:
        df = pd.read_csv(args.csv)
        validate_data(df)
    except (ValueError, OSError, TypeError) as exc:
        ap.error(str(exc))

    base = str(Path(args.csv).with_suffix(""))
    instances = sorted(df["instance"].unique(), key=lambda x: (int(x.split("-")[1].split("#")[0]), x))
    algos = order_algorithms(list(df["algorithm"].unique()))
    print(f"{len(instances)} gráf, {len(algos)} konfiguráció, {df['seed'].nunique()} seed, "
          f"{df['time_limit'].iloc[0]} s időkeret, {len(df)} futás.")

    # Összesítés gráfonként és algoritmuskonfigurációnként.
    df["cooled"] = (df["cooling_levels"] > 0).astype(float).where(df["cooling_levels"].notna()) * 100
    metrics = dict(runs=("eps", "size"), eps_median=("eps", "median"),
                   eps_min=("eps", "min"), eps_max=("eps", "max"),
                   TPR=("TPR", "mean"), PPV=("PPV", "mean"), OPI=("OPI", "mean"),
                   runtime_mean=("runtime", "mean"), evaluations_median=("evaluations", "median"),
                   iterations_median=("iterations", "median"),
                   operator_calls_median=("operator_calls", "median"),
                   local_search_steps_median=("local_search_steps", "median"),
                   cooling_levels_median=("cooling_levels", "median"),
                   final_temperature_median=("final_temperature", "median"),
                   cooled_pct=("cooled", "mean"))
    for col in ("density_orig", "density_rec", "avg_deg_orig", "avg_deg_rec"):
        metrics[col] = (col, "mean")
    summary = df.groupby(["instance", "algorithm"], sort=False).agg(**metrics).reset_index()
    summary["algorithm"] = pd.Categorical(summary["algorithm"], categories=algos, ordered=True)
    summary["instance"] = pd.Categorical(summary["instance"], categories=instances, ordered=True)
    summary = summary.sort_values(["instance", "algorithm"])
    summary.to_csv(base + "_summary.csv", index=False)
    by_size = df.groupby(["n", "algorithm"]).agg(**metrics).reset_index()
    by_size.to_csv(base + "_by_size.csv", index=False)
    print(summary[["instance", "algorithm", "runs", "eps_median", "TPR", "PPV", "OPI"]].to_string(index=False))
    print("\nFutási statisztikák gráfméretenként:")
    print(by_size[["n", "algorithm", "runtime_mean", "evaluations_median", "cooling_levels_median", "cooled_pct"]].to_string(index=False))

    # Páros összehasonlítás azonos gráf és kezdőérték mellett.
    piv = df.pivot(index=["instance", "seed"], columns="algorithm", values="eps")[algos]
    ranks = piv.rank(axis=1, method="average")
    best = piv.eq(piv.min(axis=1), axis=0).mean() * 100
    rank_tbl = pd.DataFrame({"mean_rank": ranks.mean(), "best_pct": best}).sort_values("mean_rank")
    rank_tbl.to_csv(base + "_ranks.csv")
    print(f"\nÁtlagos rang és legjobb eredmények aránya ({len(piv)} páros eset, holtversenyekkel):")
    print(rank_tbl.to_string(float_format=lambda x: f"{x:.2f}"))

    # Wilcoxon-próba gráfonkénti mediánokon, előre rögzített referenciával.
    if "ABC" in algos:
        from scipy.stats import wilcoxon
        med = df.groupby(["instance", "algorithm"])["eps"].median().unstack()
        tests = []
        for a in algos:
            if a == "ABC":
                continue
            diff = med["ABC"] - med[a]
            p = 1.0 if (diff == 0).all() else float(wilcoxon(diff, alternative="two-sided").pvalue)
            tests.append(dict(reference="ABC", algorithm=a, graphs=len(diff),
                              nonzero=int((diff != 0).sum()), better=int((diff < 0).sum()),
                              equal=int((diff == 0).sum()), p_value=p))
        # Holm-korrekció a két összehasonlításra.
        adjusted = 0.0
        for i, test in enumerate(sorted(tests, key=lambda t: t["p_value"])):
            adjusted = max(adjusted, min(1.0, (len(tests) - i) * test["p_value"]))
            test["p_holm"] = adjusted
        pd.DataFrame(tests).to_csv(base + "_wilcoxon.csv", index=False)
        print("\nWilcoxon-próba (kétoldali, gráfonkénti mediánok):")
        for test in tests:
            print(f"ABC-NR vs. {pretty(test['algorithm'])}: p = {test['p_value']:.3e}, "
                  f"Holm: {test['p_holm']:.3e}; jobb: {test['better']}/{test['graphs']}")
    else:
        print("\nA p_ls vizsgálatnál leíró statisztikák készülnek.")

    plot_eps(df, algos, instances, base + "_eps.png")
    print(f"\nAz összesítő fájlok mentve: {base}_*.")


if __name__ == "__main__":
    main()