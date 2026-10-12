"""NR-BC: hálózat rekonstrukciója betweenness centrality (BC) célértékekből.

Egyszerűsített ABC (artificial bee colony) megvalósítás Lozano & Rodriguez
(2021, Swarm and Evolutionary Computation 62, 100851) cikke alapján:
  - A/D szomszédsági operátor (cikk 1. ábra)
  - ABC fő ciklus: employed / onlooker / scout fázis (cikk 3. ábra)
  - BC-frissítés (BC-UP) helyett minden lépésnél teljes újraszámolás (Brandes)

A csúcsok mindig 0..n-1 számok.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np


# --------------------------------------------------------------------------
# BC és célfüggvény
# --------------------------------------------------------------------------
def bc_vector(G: nx.Graph) -> np.ndarray:
    """Normalizált BC vektor, a csúcsok 0..n-1 sorrendjében."""
    bc = nx.betweenness_centrality(G, normalized=True)
    return np.array([bc[v] for v in range(G.number_of_nodes())])


def objective(G: nx.Graph, T: np.ndarray) -> float:
    """Négyzetes hiba: eps = sum_i (beta_i - t_i)^2."""
    return float(np.sum((bc_vector(G) - T) ** 2))


def random_graph(n: int, p: float, rng: random.Random) -> nx.Graph:
    """Erdős–Rényi gráf n csúccsal, élvalószínűség p."""
    return nx.gnp_random_graph(n, p, seed=rng.randrange(2**31))


# --------------------------------------------------------------------------
# Megoldás (food source) és A/D operátor
# --------------------------------------------------------------------------
@dataclass
class Solution:
    graph: nx.Graph
    eps: float
    trials: int = 0  # hány egymást követő lépés volt javulás nélkül


def new_solution(n: int, T: np.ndarray, rng: random.Random,
                 p_range=(0.05, 0.5)) -> Solution:
    G = random_graph(n, rng.uniform(*p_range), rng)
    return Solution(G, objective(G, T))


def ad_operator(sol: Solution, T: np.ndarray, rng: random.Random) -> bool:
    """A/D operátor: véletlen u csúcsnál 50% eséllyel élhozzáadás, 50%-kal
    élelhagyás. Ha az eps romlik, a lépést visszavonjuk.

    Igazzal tér vissza, ha az eps szigorúan javult. (A cikk pszeudokódja szerint
    az egyenlő értékű lépést is elfogadjuk, csak a romlót vetjük el.)
    """
    G = sol.graph
    n = G.number_of_nodes()
    u = rng.randrange(n)

    if rng.random() < 0.5:  # add move
        candidates = [v for v in range(n) if v != u and not G.has_edge(u, v)]
        if not candidates:
            return False
        v = rng.choice(candidates)
        G.add_edge(u, v)
        undo = lambda: G.remove_edge(u, v)  # noqa: E731
    else:  # delete move
        neighbors = list(G[u])
        if not neighbors:
            return False
        w = rng.choice(neighbors)
        G.remove_edge(u, w)
        undo = lambda: G.add_edge(u, w)  # noqa: E731

    new_eps = objective(G, T)
    if new_eps > sol.eps:
        undo()
        return False
    improved = new_eps < sol.eps
    sol.eps = new_eps
    return improved


# --------------------------------------------------------------------------
# ABC fő ciklus
# --------------------------------------------------------------------------
@dataclass
class Result:
    graph: nx.Graph
    eps: float
    history: list = field(default_factory=list)  # (eltelt mp, legjobb eps)


def binary_tournament(pop: list[Solution], rng: random.Random) -> Solution:
    a, b = rng.sample(pop, 2)
    return a if a.eps <= b.eps else b


def abc_nr(T: np.ndarray, NP: int = 20, limit: int | None = None,
           time_limit: float = 60.0, p_ls: float = 0.66, seed: int = 0,
           verbose: bool = False) -> Result:
    """ABC-NR (cikk 3. ábra): elitista stratégiával és lokális keresési fázissal.

    NP        : food source-ok száma (= employed = onlooker méhek száma)
    limit     : ennyi sikertelen lépés után a food source-t elhagyjuk (alap: NP*n)
    time_limit: teljes futási idő másodpercben (a cikkben 900 s)
    p_ls      : az időkeret hányada, amit a végén a lokális keresés kap
                (a cikk 0.66-ot választott; p_ls=0 esetén nincs lokális keresés)

    Elitista stratégia: a populáció legjobb food source-át a scout fázis sosem
    dobja el, akkor sem, ha elérte a limitet.
    """
    rng = random.Random(seed)
    n = len(T)
    limit = limit if limit is not None else NP * n
    start = time.time()
    abc_time = (1.0 - p_ls) * time_limit

    pop = [new_solution(n, T, rng) for _ in range(NP)]
    best = min(pop, key=lambda s: s.eps)
    best_graph, best_eps = best.graph.copy(), best.eps
    history = [(0.0, best_eps)]

    def step(sol: Solution) -> None:
        nonlocal best_graph, best_eps
        improved = ad_operator(sol, T, rng)
        sol.trials = 0 if improved else sol.trials + 1
        if sol.eps < best_eps:
            best_eps, best_graph = sol.eps, sol.graph.copy()
            history.append((time.time() - start, best_eps))

    # --- ABC fázis: employed / onlooker / scout ---------------------------
    it = 0
    while time.time() - start < abc_time and best_eps > 1e-12:
        for sol in pop:                      # employed bees phase
            step(sol)
        for _ in range(NP):                  # onlooker bees phase
            step(binary_tournament(pop, rng))
        elite = min(pop, key=lambda s: s.eps)
        for i, sol in enumerate(pop):        # scout bees phase
            if sol is not elite and sol.trials >= limit:
                pop[i] = new_solution(n, T, rng)
                if pop[i].eps < best_eps:    # ritka, de előfordulhat
                    best_eps, best_graph = pop[i].eps, pop[i].graph.copy()
                    history.append((time.time() - start, best_eps))
        it += 1
        if verbose and it % 10 == 0:
            print(f"iter {it:4d}  t={time.time() - start:6.1f}s  best eps={best_eps:.3e}")

    # --- Lokális keresés a legjobb megoldáson (cikk 22-24. sor) -----------
    if p_ls > 0:
        ls = Solution(best_graph.copy(), best_eps)
        while time.time() - start < time_limit and ls.eps > 1e-12:
            if ad_operator(ls, T, rng) and ls.eps < best_eps:
                best_eps, best_graph = ls.eps, ls.graph.copy()
                history.append((time.time() - start, best_eps))
        if verbose:
            print(f"LS vége   t={time.time() - start:6.1f}s  best eps={best_eps:.3e}")

    return Result(best_graph, best_eps, history)


# --------------------------------------------------------------------------
# Rekonstrukció minősége (cikk 5. fejezet)
# --------------------------------------------------------------------------
def opi(B_orig: np.ndarray, B_rec: np.ndarray) -> float:
    """Order preservation index: minden v-re az eredetiben nála szigorúan
    kisebb BC-jű csúcsok mekkora hányada marad kisebb a rekonstruáltban is."""
    vals = []
    for v in range(len(B_orig)):
        lower = np.where(B_orig < B_orig[v])[0]
        if len(lower) == 0:
            continue
        vals.append(np.mean(B_rec[lower] < B_rec[v]))
    return float(np.mean(vals)) if vals else float("nan")


def reconstruction_report(G_orig: nx.Graph, G_rec: nx.Graph) -> dict:
    E = {frozenset(e) for e in G_orig.edges()}
    Er = {frozenset(e) for e in G_rec.edges()}
    common = len(E & Er)
    n = G_orig.number_of_nodes()
    return {
        "density_orig": nx.density(G_orig),
        "density_rec": nx.density(G_rec),
        "avg_deg_orig": 2 * G_orig.number_of_edges() / n,
        "avg_deg_rec": 2 * G_rec.number_of_edges() / n,
        "TPR": common / len(E) if E else float("nan"),
        "PPV": common / len(Er) if Er else float("nan"),
        "OPI": opi(bc_vector(G_orig), bc_vector(G_rec)),
    }
