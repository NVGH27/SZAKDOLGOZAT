"""Gyors kipróbálás: egy kis BA gráf BC-jéből próbáljuk rekonstruálni a hálózatot."""
import sys

import networkx as nx

from nrbc import abc_nr, bc_vector, objective, reconstruction_report

n = 20
time_limit = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0

G_orig = nx.barabasi_albert_graph(n, 2, seed=1)
T = bc_vector(G_orig)

# Ellenőrzés: az eredeti gráfra a hibának 0-nak kell lennie
assert objective(G_orig, T) < 1e-12

res = abc_nr(T, NP=20, time_limit=time_limit, seed=42, verbose=True)

print("\nLegjobb eps:", res.eps)
for k, v in reconstruction_report(G_orig, res.graph).items():
    print(f"{k:14s} {v:.3f}")
