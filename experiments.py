"""Mérőszkript: ABC és SA futtatása több gráfon és több seeddel, eredmények CSV-be.

Használat (a projekt mappájában, aktivált környezettel):

  python experiments.py compare               # ABC vs. SA (alapból: 6 gráf, 5 seed, 10 s)
  python experiments.py pls                   # a p_ls (lokális keresés időhányad) hatása
  python experiments.py compare --jobs 4      # 4 futás párhuzamosan
  python experiments.py compare --graphs 3 --jobs 3   # 3 gráfpéldány típusonként (18 gráf)
  python experiments.py compare --time 2 --seeds 2 --sizes 20 --out results_test   # füstteszt

Kimenet: <out>/<study>.csv (alapból results/compare.csv, results/pls.csv).
Ha a fájl már létezik, a már kész futásokat kihagyja, így megszakítás (Ctrl+C) után
onnan folytatható azonos beállításokkal. Új méréshez használj új --out mappát.
A mérési paraméterek a CSV-fájlban szerepelnek.

Megjegyzés: a futások időkorlátosak, ezért az eredmények gépfüggők. Több párhuzamos
futásnál (--jobs) a processzormagok számánál többet ne adj meg, különben a futások
lassítják egymást, és az algoritmusok kevesebb lépést tudnak megtenni.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import networkx as nx

from nrbc import abc_nr, bc_vector, reconstruction_report, sa_nr

# Vizsgálatok: melyik algoritmus-beállításokat futtassuk
STUDIES = {
    "compare": ["ABC", "SA_N50", "SA_N2000"],
    "pls": ["ABC_pls0", "ABC_pls0.25", "ABC_pls0.5", "ABC_pls0.66"],
    "long": ["ABC", "ABC_pls0.66", "SA_N50"],
}
DEFAULT_SIZES = {"compare": [20, 50], "pls": [20, 50, 100], "long": [50]}
ABC_DEFAULT_PLS = 0.25  # Az összehasonlításban használt lokális keresési arány.

FIELDS = ["instance", "n", "m", "algorithm", "seed", "time_limit", "runtime",
          "eps", "TPR", "PPV", "OPI", "density_orig", "density_rec",
          "avg_deg_orig", "avg_deg_rec", "edges_rec", "evaluations", "iterations",
          "operator_calls", "local_search_steps", "cooling_levels", "final_temperature",
          "jobs", "sizes", "graphs", "seeds", "NP", "limit", "p_ls", "temp0", "temp_min", "alpha", "n_sa"]


# Tesztgráfok
def connected_er(n: int, avg_deg: float = 4.0, seed: int = 1) -> nx.Graph:
    """Összefüggő Erdős–Rényi gráf, az összefüggőség szerinti szűrés előtt avg_deg várható átlagfokszámmal."""
    p = avg_deg / (n - 1)
    for k in range(1000):
        G = nx.gnp_random_graph(n, p, seed=seed + k)
        if nx.is_connected(G):
            return G
    raise RuntimeError(f"Nem sikerült összefüggő ER gráfot generálni (n={n})")


def make_instances(sizes: list[int], graphs: int = 1) -> dict[str, nx.Graph]:
    """Rögzített kezdőértékű gráfok: ER, BA, WS minden megadott méretben.

    graphs: hány különböző példány készüljön típusonként és méretenként.
    Az első példány neve ER-20, a továbbiaké ER-20#2, ER-20#3 stb.
    """
    inst = {}
    for n in sizes:
        for k in range(graphs):
            tag = "" if k == 0 else f"#{k + 1}"
            inst[f"ER-{n}{tag}"] = connected_er(n, seed=1 + 100 * k)
            inst[f"BA-{n}{tag}"] = nx.barabasi_albert_graph(n, 2, seed=1 + k)
            inst[f"WS-{n}{tag}"] = nx.connected_watts_strogatz_graph(n, 4, 0.1, tries=1000, seed=1 + k)
    return inst


def algorithm_params(algo: str, n: int) -> dict:
    """Az adott algoritmuskonfiguráció paraméterei."""
    if algo == "ABC":
        return {"NP": 20, "limit": 20 * n, "p_ls": ABC_DEFAULT_PLS}
    if algo.startswith("ABC_pls"):
        return {"NP": 20, "limit": 20 * n, "p_ls": float(algo[len("ABC_pls"):])}
    if algo.startswith("SA_N"):
        return {"temp0": 1.0, "temp_min": 1e-6, "alpha": 0.9,
                "n_sa": int(algo[len("SA_N"):])}
    raise ValueError(f"Ismeretlen algoritmus: {algo}")


# Egy kísérleti futás
def run_job(job: tuple) -> dict:
    inst, n, edges, algo, seed, time_limit = job
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    T = bc_vector(G)

    params = algorithm_params(algo, n)
    run = abc_nr if algo.startswith("ABC") else sa_nr
    res = run(T, time_limit=time_limit, seed=seed, **params)
    rep = reconstruction_report(G, res.graph)
    st = res.stats
    return {
        "instance": inst, "n": n, "m": len(edges), "algorithm": algo, "seed": seed,
        "time_limit": time_limit, "runtime": round(st.runtime, 2), "eps": res.eps,
        "TPR": rep["TPR"], "PPV": rep["PPV"], "OPI": rep["OPI"],
        "density_orig": rep["density_orig"], "density_rec": rep["density_rec"],
        "avg_deg_orig": rep["avg_deg_orig"], "avg_deg_rec": rep["avg_deg_rec"],
        "edges_rec": res.graph.number_of_edges(),
        "evaluations": st.evaluations, "iterations": st.iterations,
        "operator_calls": st.operator_calls, "local_search_steps": st.local_search_steps,
        "cooling_levels": st.cooling_levels, "final_temperature": st.final_temperature,
        **params,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=list(STUDIES), help="melyik vizsgálatot futtassuk")
    ap.add_argument("--time", type=float, default=10.0, help="időkeret futásonként (mp)")
    ap.add_argument("--seeds", type=int, default=5, help="seedek száma (0..seeds-1)")
    ap.add_argument("--sizes", type=int, nargs="+", help="gráfméretek (csúcsok száma)")
    ap.add_argument("--graphs", type=int, default=1,
                    help="gráfpéldányok száma típusonként és méretenként")
    ap.add_argument("--jobs", type=int, default=1, help="párhuzamos futások száma")
    ap.add_argument("--out", default="results", help="kimeneti mappa")
    args = ap.parse_args()

    sizes = args.sizes or DEFAULT_SIZES[args.study]
    if not math.isfinite(args.time) or args.time <= 0:
        ap.error("Az időkeret pozitív, véges szám legyen.")
    if min(args.seeds, args.graphs, args.jobs) < 1:
        ap.error("A futások, gráfpéldányok és folyamatok száma pozitív legyen.")
    if any(n < 5 for n in sizes) or len(set(sizes)) != len(sizes):
        ap.error("A gráfméretek különböző, legalább 5 értékű egész számok legyenek.")
    if args.jobs > (os.cpu_count() or 1):
        ap.error("A folyamatok száma meghaladja a logikai processzorok számát.")
    algos = STUDIES[args.study]
    instances = make_instances(sizes, args.graphs)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.study}.csv")

    # A meglévő eredmények csak azonos mérési beállításokkal folytathatók.
    settings = {
        "time_limit": args.time,
        "jobs": args.jobs,
        "sizes": " ".join(map(str, sorted(sizes))),
        "graphs": args.graphs,
        "seeds": args.seeds,
    }
    done = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                ap.error("Eltérő CSV-szerkezet. Használj új --out mappát.")
            for row in reader:
                try:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError
                    if any(row[k] != str(v) for k, v in settings.items()):
                        raise ValueError
                    key = (row["instance"], row["algorithm"], int(row["seed"]),
                           float(row["time_limit"]))
                    if (key in done or key[0] not in instances or key[1] not in algos
                            or not 0 <= key[2] < args.seeds):
                        raise ValueError
                    G = instances[key[0]]
                    if int(row["n"]) != len(G) or int(row["m"]) != G.number_of_edges():
                        raise ValueError
                    params = algorithm_params(key[1], len(G))
                    if any(float(row[k]) != v for k, v in params.items()):
                        raise ValueError
                except (ValueError, TypeError, KeyError):
                    ap.error("Hibás vagy eltérő beállítású CSV-sor. Használj új --out mappát.")
                done.add(key)

    jobs = []
    for seed in range(args.seeds):
        for inst, G in instances.items():
            edges = list(G.edges())
            for algo in algos:
                if (inst, algo, seed, args.time) not in done:
                    jobs.append((inst, G.number_of_nodes(), edges, algo, seed, args.time))

    total = len(jobs)
    if total == 0:
        print("Minden futás kész, nincs teendő.")
        return
    est_min = total * args.time / max(1, args.jobs) / 60
    print(f"{len(instances)} gráf × {len(algos)} konfiguráció × {args.seeds} seed; "
          f"hátralévő futás: {total}, becsült idő: {est_min:.1f} perc")

    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
            f.flush()

        def save(k: int, row: dict) -> None:
            row.update(settings)
            writer.writerow(row)
            f.flush()
            print(f"[{k}/{total}] {row['instance']:8s} {row['algorithm']:12s} "
                  f"seed={row['seed']}  eps={row['eps']:.2e}", flush=True)

        try:
            if args.jobs <= 1:
                for k, job in enumerate(jobs, 1):
                    save(k, run_job(job))
            else:
                with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                    futures = [ex.submit(run_job, j) for j in jobs]
                    try:
                        for k, fut in enumerate(as_completed(futures), 1):
                            save(k, fut.result())
                    except KeyboardInterrupt:
                        for fut in futures:
                            fut.cancel()
                        raise
        except KeyboardInterrupt:
            print("\nMegszakítva. A kész futások el vannak mentve, "
                  "ugyanezzel a paranccsal folytathatod.")
            return

    print(f"\nKész. Eredmények: {path}\nÖsszesítés: python summarize.py {path}")


if __name__ == "__main__":
    main()