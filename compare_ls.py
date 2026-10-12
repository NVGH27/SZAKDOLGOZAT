"""Gyors ellenőrzés: ugyanazon a feladaton ABC lokális keresés nélkül (p_ls=0)
és lokális kereséssel (p_ls=0.66), több seeddel, azonos időkerettel."""
import sys

import networkx as nx
import numpy as np

from nrbc import abc_nr, bc_vector, reconstruction_report

n = 20
time_limit = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
seeds = range(5)

G_orig = nx.barabasi_albert_graph(n, 2, seed=1)
T = bc_vector(G_orig)

for p_ls in (0.0, 0.25, 0.5, 0.66):
    eps, tpr = [], []
    for s in seeds:
        res = abc_nr(T, NP=20, time_limit=time_limit, p_ls=p_ls, seed=s)
        eps.append(res.eps)
        tpr.append(reconstruction_report(G_orig, res.graph)["TPR"])
    print(f"p_ls={p_ls:4.2f}  eps medián={np.median(eps):.2e}  "
          f"min={min(eps):.2e}  max={max(eps):.2e}  TPR átlag={np.mean(tpr):.2f}")
