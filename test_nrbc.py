"""Az NR-BC megvalósítás automatikus ellenőrzése."""
import math
import random
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

from nrbc import (
    RunStats,
    Solution,
    abc_nr,
    ad_operator,
    bc_vector,
    objective,
    opi,
    reconstruction_report,
    sa_nr,
)

class TestNRBC(unittest.TestCase):
    def test_bc(self):
        np.testing.assert_allclose(bc_vector(nx.star_graph(4)), [1, 0, 0, 0, 0])
        np.testing.assert_allclose(bc_vector(nx.path_graph(5)), [0, .5, 2/3, .5, 0])
        np.testing.assert_allclose(bc_vector(nx.empty_graph(5)), np.zeros(5))

    def test_objective(self):
        G = nx.path_graph(5)

        self.assertEqual(objective(G, bc_vector(G)), 0)

        G = nx.star_graph(4)
        T = np.zeros(5)

        self.assertAlmostEqual(objective(G, T), 1.0)

    def test_ad_operator(self):
        T = bc_vector(nx.path_graph(8))
        G = nx.gnp_random_graph(8, .4, seed=2)
        sol = Solution(G, objective(G, T))
        rng = random.Random(3)
        stats = RunStats()
        for _ in range(200):
            old = sol.eps
            improved = ad_operator(sol, T, rng, stats)
            self.assertLessEqual(sol.eps, old)
            self.assertEqual(improved, sol.eps < old)
            self.assertAlmostEqual(sol.eps, objective(sol.graph, T))
        self.assertEqual(stats.operator_calls, 200)
        self.assertLessEqual(stats.evaluations, 200)

    def test_reports(self):
        G = nx.path_graph(5)
        report = reconstruction_report(G, G)
        for key in ('TPR', 'PPV', 'OPI'):
            self.assertEqual(report[key], 1)
        empty = nx.empty_graph(5)
        self.assertTrue(math.isnan(reconstruction_report(G, empty)['PPV']))
        self.assertTrue(math.isnan(reconstruction_report(empty, G)['TPR']))
        self.assertTrue(math.isnan(opi(np.zeros(5), np.zeros(5))))

        G_orig = nx.path_graph(5)
        G_rec = G_orig.copy()

        G_rec.remove_edge(0, 1)
        G_rec.add_edge(0, 4)
        G_rec.add_edge(0, 2)

        report = reconstruction_report(G_orig, G_rec)

        self.assertAlmostEqual(report["TPR"], 3 / 4)
        self.assertAlmostEqual(report["PPV"], 3 / 5)
        self.assertAlmostEqual(report["density_orig"], 0.4)
        self.assertAlmostEqual(report["density_rec"], 0.5)
        self.assertAlmostEqual(report["avg_deg_orig"], 1.6)
        self.assertAlmostEqual(report["avg_deg_rec"], 2.0)

    def test_results(self):
        T = bc_vector(nx.path_graph(8))
        for run in (abc_nr, sa_nr):
            res = run(T, time_limit=.05, seed=4)
            self.assertAlmostEqual(res.eps, objective(res.graph, T))
            self.assertGreaterEqual(res.stats.evaluations, 1)
            self.assertGreaterEqual(res.stats.runtime, 0)
            self.assertTrue(all(a[1] >= b[1] for a,b in zip(res.history, res.history[1:])))

    def test_sa_levels(self):
        T = bc_vector(nx.path_graph(8))
        with patch('nrbc.objective', return_value=1.0):
            res = sa_nr(T, n_sa=3, temp0=1, temp_min=.4, alpha=.5, time_limit=2)
        self.assertEqual(res.stats.cooling_levels, 2)
        self.assertEqual(res.stats.iterations, 6)
        self.assertEqual(res.stats.evaluations, 7)
        self.assertEqual(res.stats.final_temperature, .25)

    def test_sa_partial_level(self):
        # Hamis óra: minden célfüggvény-kiértékelés 1 másodpercet "tart".
        # A teszt így nem függ attól, hányszor kérdezi le a kód az időt.
        T = bc_vector(nx.path_graph(8))
        clock = [0.0]

        def fake_objective(G, T):
            clock[0] += 1.0
            return 1.0

        with patch('nrbc.objective', side_effect=fake_objective), \
                patch('nrbc.time.perf_counter', side_effect=lambda: clock[0]):
            res = sa_nr(T, n_sa=3, time_limit=1.5)
        # A kezdőgráf kiértékelése után 1 s telt el, az első lépés után 2 s,
        # ezért a futás egy lépés után megáll, a hőmérsékleti szint nem fejeződik be.
        self.assertEqual(res.stats.cooling_levels, 0)
        self.assertEqual(res.stats.iterations, 1)
        self.assertEqual(res.stats.evaluations, 2)
        self.assertEqual(res.stats.final_temperature, 1)

    def test_invalid_parameters(self):
        T = np.zeros(5)
        for run, kwargs in [(abc_nr, {'NP': 1}), (abc_nr, {'p_ls': 2}),
                            (abc_nr, {'limit': 0}), (sa_nr, {'alpha': 1}),
                            (sa_nr, {'n_sa': 0}), (sa_nr, {'temp_min': 2}),
                            (sa_nr, {'time_limit': 0})]:
            with self.assertRaises(ValueError):
                run(T, **kwargs)

    def test_invalid_target(self):
        targets = [
            np.array([]),
            np.zeros(2),
            np.zeros((3, 3)),
            np.array([0, np.nan, 0]),
            np.array([0, np.inf, 0]),
            np.array([0, -0.1, 0]),
            np.array([0, 1.1, 0]),
        ]

        for run in (abc_nr, sa_nr):
            for T in targets:
                with self.assertRaises(ValueError):
                    run(T)

if __name__ == '__main__':
    unittest.main()