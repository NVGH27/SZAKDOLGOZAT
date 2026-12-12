
"""Az ABC-NR algoritmus bemutatása egy 20 csúcsos BA-gráfon.

Használat: python demo.py [időkeret]
"""

import argparse

import networkx as nx

from nrbc import abc_nr, bc_vector, objective, reconstruction_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Az ABC-NR algoritmus gyors kipróbálása."
    )
    parser.add_argument(
        "time_limit",
        type=float,
        nargs="?",
        default=30.0,
        help="A futás időkerete másodpercben (alapértelmezés: 30).",
    )
    args = parser.parse_args()

    n = 20
    G_orig = nx.barabasi_albert_graph(n, 2, seed=1)
    T = bc_vector(G_orig)

    # Az eredeti gráf célfüggvényértékének ellenőrzése.
    assert objective(G_orig, T) < 1e-12

    res = abc_nr(
        T,
        NP=20,
        time_limit=args.time_limit,
        p_ls=0.25,
        seed=42,
        verbose=True,
    )

    print("\nRekonstrukció eredménye")
    print(f"Legjobb hibaérték: {res.eps:.6e}")
    print(f"Futási idő: {res.stats.runtime:.3f} s")
    print(f"Célfüggvény-kiértékelések: {res.stats.evaluations}")
    print(f"ABC-ciklusok: {res.stats.iterations}")
    print(f"Operátorhívások: {res.stats.operator_calls}")
    print(f"Lokális keresési lépések: {res.stats.local_search_steps}")

    print("\nRekonstrukciós mérőszámok")
    for key, value in reconstruction_report(G_orig, res.graph).items():
        print(f"{key:14s} {value:.3f}")


if __name__ == "__main__":
    main()
