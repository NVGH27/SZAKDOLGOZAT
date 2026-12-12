"""Hálózat-rekonstrukció közöttiségi centralitás alapján (NR-BC).

Az ABC-NR és a szimulált lehűtés egyszerűsített megvalósítása
Lozano és Rodríguez (2021) tanulmánya alapján. A dinamikus BC-frissítés
helyett a centralitási értékek teljes újraszámítása történik Brandes
algoritmusával. A csúcsok számozása 0-tól n-1-ig terjed.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from numbers import Integral

import networkx as nx
import numpy as np

ERROR_TOL = 1e-12


# BC és célfüggvény

def bc_vector(G: nx.Graph) -> np.ndarray:
    """A normalizált BC-értékek vektora a csúcsok számozása szerint."""
    bc = nx.betweenness_centrality(G, normalized=True)
    return np.array([bc[v] for v in range(G.number_of_nodes())])


def objective(G: nx.Graph, T: np.ndarray) -> float:
    """A BC-vektor és a célvektor közötti négyzetes eltérések összege."""
    return float(np.sum((bc_vector(G) - T) ** 2))


def random_graph(n: int, p: float, rng: random.Random) -> nx.Graph:
    """Erdős–Rényi-gráf generálása n csúccsal és p élvalószínűséggel."""
    return nx.gnp_random_graph(n, p, seed=rng.randrange(2**31))


def validate_target(T: np.ndarray, time_limit: float) -> np.ndarray:
    """A célvektor és az időkeret ellenőrzése."""
    T = np.asarray(T, dtype=float)
    if T.ndim != 1 or len(T) < 3 or not np.all(np.isfinite(T)):
        raise ValueError("A célvektor legalább három véges értéket tartalmazzon.")
    if np.any(T < 0) or np.any(T > 1):
        raise ValueError("A normalizált BC-értékek 0 és 1 közé essenek.")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Az időkeret pozitív, véges szám legyen.")
    return T


# Megoldás és szomszédsági operátor

@dataclass
class Solution:
    """Az ABC-NR algoritmus egy lehetséges megoldása."""

    graph: nx.Graph
    eps: float
    # Egymást követő, szigorú javulás nélküli operátorhívások száma.
    trials: int = 0


@dataclass
class RunStats:
    """A keresés során rögzített futási adatok."""

    runtime: float = 0.0
    evaluations: int = 0
    iterations: int = 0
    operator_calls: int = 0
    local_search_steps: int = 0
    cooling_levels: int | None = None
    final_temperature: float | None = None


def new_solution(
    n: int, T: np.ndarray, rng: random.Random,
    p_range: tuple[float, float] = (0.05, 0.5),
) -> Solution:
    """Új véletlen megoldás létrehozása és kiértékelése."""
    G = random_graph(n, rng.uniform(*p_range), rng)
    return Solution(G, objective(G, T))


def ad_operator(
    sol: Solution, T: np.ndarray, rng: random.Random,
    stats: RunStats | None = None,
) -> bool:
    """Él hozzáadása vagy törlése egy véletlenül kiválasztott csúcsnál.

    A két művelet kiválasztásának valószínűsége azonos.
    A hibát növelő módosítás visszavonásra kerül. Az azonos hibájú
    módosítás elfogadható, de nem számít javulásnak.
    A visszatérési érték szigorú javulás esetén True.
    """
    if stats is not None:
        stats.operator_calls += 1
    G = sol.graph
    n = G.number_of_nodes()
    u = rng.randrange(n)
    add_edge = rng.random() < 0.5

    if add_edge:
        candidates = [v for v in range(n) if v != u and not G.has_edge(u, v)]
        if not candidates:
            return False
        v = rng.choice(candidates)
        G.add_edge(u, v)
    else:
        neighbors = list(G[u])
        if not neighbors:
            return False
        v = rng.choice(neighbors)
        G.remove_edge(u, v)

    new_eps = objective(G, T)
    if stats is not None:
        stats.evaluations += 1

    # A célfüggvény értékét növelő módosítás visszavonása.
    if new_eps > sol.eps:
        if add_edge:
            G.remove_edge(u, v)
        else:
            G.add_edge(u, v)
        return False

    improved = new_eps < sol.eps
    sol.eps = new_eps
    return improved


# ABC-NR algoritmus

@dataclass
class Result:
    """A rekonstrukció eredménye."""

    graph: nx.Graph
    eps: float
    # Eltelt idő másodpercben és az addigi legjobb hibaérték.
    history: list[tuple[float, float]] = field(default_factory=list)
    stats: RunStats = field(default_factory=RunStats)


def binary_tournament(pop: list[Solution], rng: random.Random) -> Solution:
    """Két véletlen megoldás közül a kisebb hibájú kiválasztása."""
    a, b = rng.sample(pop, 2)
    return a if a.eps <= b.eps else b


def abc_nr(
    T: np.ndarray, NP: int = 20, limit: int | None = None,
    time_limit: float = 60.0, p_ls: float = 0.66, seed: int = 0,
    verbose: bool = False,
) -> Result:
    """ABC-NR algoritmus elitista stratégiával és lokális kereséssel.

    A megvalósítás a tanulmány 3. ábráján bemutatott algoritmusra épül.

    Paraméterek:
        T: A célcentralitás-vektor.
        NP: A populáció mérete, a dolgozó és a megfigyelő méhek száma.
        limit: A javulás nélküli operátorhívások határértéke (alap: NP * n).
        time_limit: A futás időkerete másodpercben.
        p_ls: A lokális keresésre fenntartott idő aránya.
        seed: A véletlenszám-generátor kezdőértéke.
        verbose: A futás közbeni állapotjelzések megjelenítése.
    """
    T = validate_target(T, time_limit)
    if not isinstance(NP, Integral) or NP < 2:
        raise ValueError("NP legalább 2 legyen.")
    if not 0 <= p_ls <= 1:
        raise ValueError("p_ls értéke 0 és 1 közé essen.")
    n = len(T)
    limit = limit if limit is not None else NP * n
    if not isinstance(limit, Integral) or limit < 1:
        raise ValueError("A limit pozitív egész szám legyen.")

    rng = random.Random(seed)
    stats = RunStats()
    start = time.perf_counter()
    deadline = start + time_limit
    abc_deadline = start + (1.0 - p_ls) * time_limit
    pop = []
    best_eps = math.inf
    best_graph = None
    history = []

    def update_best(sol: Solution) -> None:
        nonlocal best_graph, best_eps
        if sol.eps < best_eps:
            best_eps, best_graph = sol.eps, sol.graph.copy()
            history.append((time.perf_counter() - start, best_eps))

    # Legalább egy kezdőmegoldás szükséges az eredmény visszaadásához.
    for _ in range(NP):
        if pop and (time.perf_counter() >= deadline or best_eps <= ERROR_TOL):
            break
        sol = new_solution(n, T, rng)
        stats.evaluations += 1
        pop.append(sol)
        update_best(sol)

    def can_search() -> bool:
        return time.perf_counter() < abc_deadline and best_eps > ERROR_TOL

    def step(sol: Solution) -> None:
        improved = ad_operator(sol, T, rng, stats)
        sol.trials = 0 if improved else sol.trials + 1
        update_best(sol)

    while len(pop) == NP and can_search():
        # Dolgozó méhek fázisa (employed bees).
        for sol in pop:
            if not can_search():
                break
            step(sol)
        else:
            # Megfigyelő méhek fázisa (onlooker bees).
            for _ in range(NP):
                if not can_search():
                    break
                step(binary_tournament(pop, rng))
            else:
                # Felderítő méhek fázisa (scout bees), az elit megőrzésével.
                elite = min(pop, key=lambda s: s.eps)
                for i, sol in enumerate(pop):
                    if not can_search():
                        break
                    if sol is not elite and sol.trials >= limit:
                        pop[i] = new_solution(n, T, rng)
                        stats.evaluations += 1
                        update_best(pop[i])
                else:
                    stats.iterations += 1
                    if verbose and stats.iterations % 10 == 0:
                        print(f"iter {stats.iterations:4d}  eps={best_eps:.3e}")
                    continue
        break

    # Lokális keresés a legjobb megoldáson.
    if p_ls > 0 and best_eps > ERROR_TOL and time.perf_counter() < deadline:
        ls = Solution(best_graph.copy(), best_eps)
        while time.perf_counter() < deadline and best_eps > ERROR_TOL:
            ad_operator(ls, T, rng, stats)
            stats.local_search_steps += 1
            update_best(ls)

    stats.runtime = time.perf_counter() - start
    return Result(best_graph, best_eps, history, stats)


# Szimulált lehűtés (SA)

def sa_nr(
    T: np.ndarray, temp0: float = 1.0, temp_min: float = 1e-6,
    alpha: float = 0.9, n_sa: int = 2000, time_limit: float = 60.0,
    seed: int = 0, verbose: bool = False,
) -> Result:
    """Szimulált lehűtés az NR-BC probléma megoldására.

    A megvalósítás a tanulmány 4. ábráján bemutatott algoritmusra épül.

    Paraméterek:
        T: A célcentralitás-vektor.
        temp0: A kezdeti hőmérséklet.
        temp_min: A hőmérséklet alsó határa.
        alpha: A hűtési tényező.
        n_sa: Az egy hőmérsékleti szinten végzett lépések száma.
        time_limit: A futás időkerete másodpercben.
        seed: A véletlenszám-generátor kezdőértéke.
        verbose: A futás közbeni állapotjelzések megjelenítése.
    """
    T = validate_target(T, time_limit)
    if not (math.isfinite(temp0) and math.isfinite(temp_min) and 0 < temp_min < temp0):
        raise ValueError("A hőmérsékletekre 0 < temp_min < temp0 teljesüljön.")
    if not 0 < alpha < 1:
        raise ValueError("Az alpha értéke 0 és 1 közé essen, a végpontok nélkül.")
    if not isinstance(n_sa, Integral) or n_sa < 1:
        raise ValueError("n_sa pozitív egész szám legyen.")

    rng = random.Random(seed)
    n = len(T)
    stats = RunStats(cooling_levels=0, final_temperature=temp0)
    start = time.perf_counter()
    deadline = start + time_limit
    cur = random_graph(n, 0.5, rng)
    cur_eps = objective(cur, T)
    stats.evaluations += 1
    # A jelölt gráf másolaton készül, így a legjobb gráf megmarad.
    best_graph, best_eps = cur, cur_eps
    history = [(time.perf_counter() - start, best_eps)]
    temp = temp0

    while temp > temp_min and time.perf_counter() < deadline and best_eps > ERROR_TOL:
        for _ in range(n_sa):
            if time.perf_counter() >= deadline or best_eps <= ERROR_TOL:
                break
            # Egy véletlen csúcs teljes szomszédságának lecserélése.
            cand = cur.copy()
            u = rng.randrange(n)
            cand.remove_edges_from([(u, w) for w in list(cand[u])])
            others = [v for v in range(n) if v != u]
            r = rng.randint(1, n - 1)
            cand.add_edges_from((u, v) for v in rng.sample(others, r))
            cand_eps = objective(cand, T)
            stats.evaluations += 1
            stats.iterations += 1
            stats.operator_calls += 1
            delta = cand_eps - cur_eps
            # Rosszabb megoldás is elfogadható a Metropolis-kritérium alapján.
            if delta < 0 or math.exp(-delta / temp) > rng.random():
                cur, cur_eps = cand, cand_eps
                if cur_eps < best_eps:
                    best_graph, best_eps = cur, cur_eps
                    history.append((time.perf_counter() - start, best_eps))
        else:
            # Lehűtés csak teljesen befejezett hőmérsékleti szint után.
            temp *= alpha
            stats.cooling_levels += 1
            if verbose and stats.cooling_levels % 10 == 0:
                print(f"szint {stats.cooling_levels:3d}  temp={temp:.2e}  eps={best_eps:.3e}")
            continue
        break

    stats.final_temperature = temp
    stats.runtime = time.perf_counter() - start
    return Result(best_graph, best_eps, history, stats)


# Rekonstrukciós mérőszámok

def opi(B_orig: np.ndarray, B_rec: np.ndarray) -> float:
    """A sorrendmegőrzési index (OPI) kiszámítása.

    A kisebb centralitású csúcsok közül a sorrendjüket megőrzők
    arányának átlaga. Az üres összehasonlítási halmazok kimaradnak.
    """
    vals = []
    for v in range(len(B_orig)):
        lower = np.where(B_orig < B_orig[v])[0]
        if len(lower) == 0:
            continue
        vals.append(np.mean(B_rec[lower] < B_rec[v]))
    return float(np.mean(vals)) if vals else float("nan")


def reconstruction_report(G_orig: nx.Graph, G_rec: nx.Graph) -> dict[str, float]:
    """A két gráf sűrűsége, átlagos fokszáma, TPR, PPV és OPI értéke.

    A nem definiált TPR, PPV és OPI értéke NaN.
    """
    # Az irányítatlan élek összehasonlítása a végpontok sorrendjétől függetlenül.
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