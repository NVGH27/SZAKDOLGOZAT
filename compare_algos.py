"""ABC és SA összehasonlítása ugyanazon a feladaton, azonos időkerettel, több seeddel.

Használat: python compare_algos.py [időkeret_másodpercben]
"""
import sys

import networkx as nx
import numpy as np

from nrbc import abc_nr, bc_vector, reconstruction_report, sa_nr

n = 20
time_limit = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
seeds = range(5)

G_orig = nx.barabasi_albert_graph(n, 2, seed=1)
T = bc_vector(G_orig)

configs = {
    "ABC (p_ls=0.25)": lambda s: abc_nr(T, NP=20, time_limit=time_limit, p_ls=0.25, seed=s),
    "SA (N_sa=2000, cikk)": lambda s: sa_nr(T, n_sa=2000, time_limit=time_limit, seed=s),
    "SA (N_sa=50)": lambda s: sa_nr(T, n_sa=50, time_limit=time_limit, seed=s),
}

print(f"n={n}, időkeret={time_limit:.0f} s/futás, {len(seeds)} seed\n")
for name, run in configs.items():
    eps, tpr, opi = [], [], []
    for s in seeds:
        res = run(s)
        rep = reconstruction_report(G_orig, res.graph)
        eps.append(res.eps)
        tpr.append(rep["TPR"])
        opi.append(rep["OPI"])
        print(f"  {name}: {s + 1}/{len(seeds)}. futás kész, eps={res.eps:.2e}", flush=True)
    print(f"{name:22s} eps medián={np.median(eps):.2e}  min={min(eps):.2e}  "
          f"max={max(eps):.2e}  TPR={np.mean(tpr):.2f}  OPI={np.mean(opi):.2f}")
