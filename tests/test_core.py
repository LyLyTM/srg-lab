import itertools
import math
import unittest
from collections import Counter

from srg_lab.core import *


class TestConstructors(unittest.TestCase):
    def test_catalog_params(self):
        expected = {
            "C5": (5, 2, 0, 1), "Petersen": (10, 3, 0, 1),
            "rook3": (9, 4, 1, 2), "Paley13": (13, 6, 2, 3),
            "Paley17": (17, 8, 3, 4), "Shrikhande": (16, 6, 2, 2),
            "rook4": (16, 6, 2, 2), "Clebsch": (16, 5, 0, 2),
            "T(5)": (10, 6, 3, 4), "T(6)": (15, 8, 4, 4),
            "symplectic2": (15, 8, 4, 4), "T(7)": (21, 10, 5, 4),
        }
        for name, g in catalog().items():
            self.assertEqual(srg_params(g), expected[name], name)
            self.assertFalse(is_trivial_srg(g), name)

    def test_complement_params(self):
        # complement of (n,k,lam,mu) is (n, n-k-1, n-2k+mu-2, n-2k+lam)
        for g in catalog().values():
            n, k, lam, mu = srg_params(g)
            self.assertEqual(srg_params(complement(g)),
                             (n, n - k - 1, n - 2 * k + mu - 2, n - 2 * k + lam))

    def test_trivial_srg(self):
        g = disjoint_cliques(3, 4)
        self.assertEqual(srg_params(g), (12, 2, 1, 0))
        self.assertTrue(is_trivial_srg(g))
        self.assertTrue(is_trivial_srg(complement(g)))

    def test_symplectic_params(self):
        self.assertEqual(srg_params(symplectic(3)), (63, 32, 16, 16))
        self.assertEqual(symplectic_aut_order(2), 720)
        self.assertEqual(symplectic_aut_order(3), 1451520)

    def test_latin_square_params(self):
        for m in (4, 5, 6, 7):
            for seed in (None, 0, 1):
                g = latin_square_graph(m, seed=seed)
                self.assertEqual(srg_params(g), (m * m, 3 * m - 3, m, 6))

    def test_paley25(self):
        self.assertEqual(srg_params(paley25()), (25, 12, 5, 6))
        # cyclic Latin square graph of order 5 is the Paley graph
        self.assertTrue(are_isomorphic(paley25(), latin_square_graph(5, seed=None)))


class TestAutomorphisms(unittest.TestCase):
    def test_aut_counts(self):
        expected = {"C5": 10, "Petersen": 120, "rook3": 72, "Paley13": 78,
                    "Paley17": 136, "Shrikhande": 192, "rook4": 1152,
                    "Clebsch": 1920, "T(5)": 120, "T(6)": 720,
                    "symplectic2": 720}
        for name, count in expected.items():
            self.assertEqual(len(automorphisms(catalog()[name])), count, name)

    def test_vertex_transitive_catalog(self):
        for name, g in catalog().items():
            if name == "T(7)":
                continue
            auts = automorphisms(g)
            self.assertEqual([len(o) for o in orbits(auts, len(g))], [len(g)], name)

    def test_min_bases(self):
        expected = {"C5": 2, "Petersen": 3, "rook3": 3, "Paley13": 2,
                    "Paley17": 2, "Shrikhande": 3, "rook4": 4, "Clebsch": 4,
                    "T(5)": 3, "T(6)": 4, "symplectic2": 4}
        for name, base in expected.items():
            g = catalog()[name]
            self.assertEqual(min_base(g)[0], base, name)

    def test_base_witness_is_base(self):
        for name, g in catalog().items():
            if name == "T(7)":
                continue
            auts = automorphisms(g)
            _, pins = min_base(g, auts)
            self.assertTrue(is_base(auts, pins), name)
            self.assertEqual(len(greedy_base(g, auts)), min_base(g, auts)[0], name)

    def test_rook5_base_witness(self):
        # |Aut(rook5)| = 2 (5!)^2 by row/column permutations; a 5-pin base
        # is certified by the stabilizer search without enumerating it.
        g = rook(5)
        self.assertEqual(len(automorphisms_fixing(g, (2, 3, 6, 10, 15))), 1)
        self.assertGreater(len(automorphisms_fixing(g, (0, 6, 12, 18), limit=2)), 1)

    def test_t6_is_symplectic2(self):
        # exceptional isomorphism Sp(4,2) ~= S6 at graph level
        self.assertTrue(are_isomorphic(triangular(6), symplectic(2)))

    def test_shrikhande_not_rook(self):
        self.assertFalse(are_isomorphic(shrikhande(), rook(4)))
        self.assertEqual(clique_number(shrikhande()), 3)
        self.assertEqual(clique_number(rook(4)), 4)
        # local graphs: C6 versus two triangles
        self.assertEqual(triangles(local_graph(shrikhande(), 0)), 0)
        self.assertEqual(triangles(local_graph(rook(4), 0)), 2)

    def test_rigid_latin7(self):
        g = latin_square_graph(7, seed=0)
        auts = automorphisms(g)
        self.assertEqual(len(auts), 1)          # rigid: empty base
        self.assertEqual(min_base(g, auts), (0, ()))
        # but one individualised pin never makes refinement discrete
        self.assertFalse(any(refinement_discrete(g, (v,)) for v in range(49)))
        self.assertGreater(random_pin_success(g, 2, 100, seed=1,
                                              mode="refinement"), 0.8)

    def test_latin5_two_types(self):
        cyclic = latin_square_graph(5, seed=None)
        other = latin_square_graph(5, seed=0)
        self.assertEqual(srg_params(cyclic), srg_params(other))
        self.assertFalse(are_isomorphic(cyclic, other))
        self.assertEqual(len(automorphisms(cyclic)), 600)
        self.assertEqual(len(automorphisms(other)), 72)
        self.assertEqual(min_base(cyclic)[0], 3)
        self.assertEqual(min_base(other)[0], 2)

    def test_fixed_points_paley17(self):
        g = paley(17)
        auts = automorphisms(g)
        nonid = [a for a in auts if any(a[v] != v for v in range(17))]
        self.assertEqual(max(fixed_points(a) for a in nonid), 1)


class TestPinsAndRefinement(unittest.TestCase):
    def test_refinement_pins_equal_base(self):
        for name, g in catalog().items():
            if name == "T(7)":
                continue
            self.assertEqual(min_refinement_pins(g)[0], min_base(g)[0], name)

    def test_adjacency_pins_can_exceed_base(self):
        self.assertEqual(min_adjacency_pins(paley(13))[0], 4)
        self.assertEqual(min_adjacency_pins(paley(17))[0], 4)
        self.assertEqual(min_adjacency_pins(shrikhande())[0], 4)
        self.assertEqual(min_probe_pins(paley(17))[0], 3)
        self.assertEqual(min_probe_pins(shrikhande())[0], 3)

    def test_adjacency_lower_bound(self):
        for g in catalog().values():
            params = srg_params(g)
            self.assertGreaterEqual(min_adjacency_pins(g)[0] + 1e-9,
                                    adjacency_pin_lower_bound(params))

    def test_one_pin_probability_formula(self):
        # eq. (1.4) checked by counting distinguishing pins exactly
        for name in ("Petersen", "Shrikhande", "Paley17"):
            g = catalog()[name]
            params = srg_params(g)
            n = len(g)
            for u, v in itertools.combinations(range(n), 2):
                count = sum(1 for p in range(n)
                            if adjacency_signature(g, u, (p,))
                            != adjacency_signature(g, v, (p,)))
                # pins equal to u or v distinguish by the pin marker;
                # the formula counts adjacency distinction for p != u, v
                adj_count = sum(1 for p in range(n) if p not in (u, v)
                                and adjacent(g, u, p) != adjacent(g, v, p))
                expected = one_pin_distinguish_prob(params, adjacent(g, u, v)) * n
                if adjacent(g, u, v):
                    expected -= 2  # u and v themselves lie in the sym. diff.
                self.assertAlmostEqual(adj_count, expected, places=9)
                self.assertGreaterEqual(count, adj_count)

    def test_refinement_no_pins_uniform(self):
        for g in catalog().values():
            self.assertEqual(refinement_partition_sizes(g), [len(g)])


class TestWalksAndProbes(unittest.TestCase):
    def test_walk_coefficients_match_matrix_power(self):
        for name in ("Petersen", "Shrikhande", "Paley13"):
            g = catalog()[name]
            params = srg_params(g)
            for ell in range(0, 7):
                mat = adjacency_power(g, ell)
                for u in range(len(g)):
                    for v in range(len(g)):
                        relation = ("same" if u == v else
                                    "adjacent" if adjacent(g, u, v)
                                    else "nonadjacent")
                        self.assertEqual(mat[u][v],
                                         walk_count(params, ell, relation))

    def test_sigma_probe_varies(self):
        # restricted walks see more than adjacency: sigma(u;p,q) is not
        # determined by the relations of u to p and q
        g = shrikhande()
        values = {}
        for u in range(16):
            for p in range(16):
                for q in range(16):
                    if len({u, p, q}) < 3:
                        continue
                    key = (adjacent(g, u, p), adjacent(g, u, q), adjacent(g, p, q))
                    values.setdefault(key, set()).add(sigma_probe(g, u, p, q))
        self.assertTrue(any(len(v) > 1 for v in values.values()))

    def test_probe_distinguishes_more_pairs(self):
        g = paley(17)
        for pins in [(0, 1), (0, 1, 2)]:
            adj, total = pairs_distinguished(g, pins, adjacency_signature)
            probe, _ = pairs_distinguished(g, pins, probe_signature)
            self.assertGreaterEqual(probe, adj)


class TestWL(unittest.TestCase):
    def test_2wl_blind_same_params(self):
        self.assertFalse(wl_distinguishes(shrikhande(), rook(4), 1))
        self.assertFalse(wl_distinguishes(shrikhande(), rook(4), 2))
        self.assertEqual(wl_color_count(shrikhande(), 2), 3)

    def test_3wl_separates_shrikhande_rook(self):
        self.assertTrue(wl_distinguishes(shrikhande(), rook(4), 3))
        self.assertEqual(wl_color_count(shrikhande(), 3), 31)
        self.assertEqual(wl_color_count(rook(4), 3), 15)

    def test_2wl_blind_latin5_types(self):
        a = latin_square_graph(5, seed=None)
        b = latin_square_graph(5, seed=0)
        self.assertFalse(wl_distinguishes(a, b, 2))

    def test_wl_distinguishes_different_params(self):
        self.assertTrue(wl_distinguishes(petersen(), triangular(5), 1))


class TestSwitching(unittest.TestCase):
    def test_switching_rook_gives_shrikhande_type(self):
        found = switching_search(rook(4), 4000, seed=1)
        self.assertTrue(found)
        for subset, h in found:
            self.assertEqual(srg_params(h), (16, 6, 2, 2))
            self.assertFalse(are_isomorphic(h, rook(4)))
            self.assertTrue(are_isomorphic(h, shrikhande()))

    def test_switching_preserves_spectrum_params_only_rarely(self):
        # no random switching of T(6)/Paley17 in 4000 trials stays SRG
        self.assertEqual(switching_search(triangular(6), 4000, seed=1), [])
        self.assertEqual(switching_search(paley(17), 4000, seed=1), [])


if __name__ == "__main__":
    unittest.main()
