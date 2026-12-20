"""Benchmark tables for srg-lab: exact bases, pins, probes and WL on
small strongly regular graphs.  Run: python3 benchmarks/bench_srg.py"""
import itertools
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srg_lab.core import *  # noqa: E402


def table(title, header, rows):
    print(f"\n## {title}")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(str(x) for x in row))


def main():
    start = time.time()
    cat = catalog()

    # 1. catalog: parameters, group order, three kinds of pins
    rows = []
    for name, g in cat.items():
        auts = automorphisms(g)
        rows.append([name, srg_params(g), len(auts), min_base(g, auts)[0],
                     min_refinement_pins(g)[0], min_adjacency_pins(g)[0],
                     min_probe_pins(g)[0]])
    table("1. Catalog: |Aut|, base, refinement/adjacency/probe pins",
          ["graph", "(n,k,lam,mu)", "|Aut|", "base", "ref", "adj", "probe"], rows)

    # 2. graphic families versus symplectic: exact small, formulas large
    rows = []
    for m in range(3, 11):
        n = m * m
        rows.append([f"rook L2({m})", n, 2 * math.factorial(m) ** 2,
                     min_base(rook(m))[0] if m <= 4 else f">={m - 1}",
                     f"{math.log2(2 * math.factorial(m) ** 2):.1f}"])
    for m in range(5, 11):
        n = m * (m - 1) // 2
        rows.append([f"triangular T({m})", n, math.factorial(m),
                     min_base(triangular(m))[0] if m <= 7 else f">={(m - 1) // 2}",
                     f"{math.log2(math.factorial(m)):.1f}"])
    for m in range(2, 7):
        n = 2 ** (2 * m) - 1
        rows.append([f"symplectic m={m}", n, symplectic_aut_order(m),
                     2 * m, f"{math.log2(symplectic_aut_order(m)):.1f}"])
    table("2. Graphic (base ~sqrt(n)) vs symplectic (base = log2(n+1))",
          ["family", "n", "|Aut|", "base", "log2|Aut|"], rows)

    # 3. how far below the quasipolynomial ceiling the small graphs sit
    rows = []
    for name, g in cat.items():
        n = len(g)
        auts = automorphisms(g)
        b = min_base(g, auts)[0]
        rows.append([name, n, b, f"{b / math.log2(n):.2f}",
                     f"{math.log2(len(auts)):.1f}",
                     f"{math.log2(len(auts)) / math.log2(n) ** 2:.2f}",
                     f"{n ** b:.3g}"])
    table("3. base/log2(n), log2|Aut|/(log2 n)^2, candidates n^base",
          ["graph", "n", "base", "base/log2n", "log2|Aut|", "ratio", "n^base"], rows)

    # 4. adjacency-only pins versus the paper's lower bound (1.6)
    rows = []
    for name, g in cat.items():
        params = srg_params(g)
        rows.append([name, params[1], f"{adjacency_pin_lower_bound(params):.2f}",
                     min_adjacency_pins(g)[0], min_base(g)[0],
                     f"{babai_old_base_bound(params):.1f}"])
    table("4. Adjacency pins: lower bound (n-1)/(k+1), exact, base, old bound 2(n/k)ln n",
          ["graph", "k", "lower", "adj pins", "base", "old bound"], rows)

    # 5. one random pin distinguishing a pair: formula (1.4) vs exact count
    rows = []
    for name in ("Petersen", "Shrikhande", "rook4", "Paley17", "Clebsch"):
        g = cat[name]
        params = srg_params(g)
        n = len(g)
        for adj_pair in (True, False):
            pairs = [(u, v) for u, v in itertools.combinations(range(n), 2)
                     if adjacent(g, u, v) == adj_pair]
            # A_pp = 0 convention: endpoints u, v lie in N(u) sym-diff N(v)
            exact = sum(
                sum(1 for p in range(n)
                    if adjacent(g, u, p) != adjacent(g, v, p))
                for u, v in pairs) / (len(pairs) * n)
            rows.append([name, "adjacent" if adj_pair else "nonadjacent",
                         f"{one_pin_distinguish_prob(params, adj_pair):.3f}",
                         f"{exact:.3f}"])
    table("5. P(one pin distinguishes a pair by adjacency): eq. (1.4) vs exact",
          ["graph", "pair", "formula", "exact"], rows)

    # 6. random pin sets: success by mode and r
    rows = []
    for name in ("Shrikhande", "rook4", "Paley17"):
        g = cat[name]
        auts = automorphisms(g)
        for r in range(1, 6):
            rows.append([name, r,
                         f"{random_pin_success(g, r, 300, seed=3, mode='base', auts=auts):.3f}",
                         f"{random_pin_success(g, r, 300, seed=3, mode='refinement'):.3f}",
                         f"{random_pin_success(g, r, 300, seed=3, mode='adjacency'):.3f}",
                         f"{random_pin_success(g, r, 300, seed=3, mode='probe'):.3f}"])
    table("6. Random r pins succeed (300 trials): base/refinement/adjacency/probe",
          ["graph", "r", "base", "ref", "adj", "probe"], rows)

    # 7. walk counts: A^ell in span{I, A, J}
    rows = []
    for name in ("Petersen", "Shrikhande", "Paley17"):
        params = srg_params(cat[name])
        for ell in range(1, 9):
            rows.append([name, ell, walk_coefficients(params, ell),
                         walk_count(params, ell, "same"),
                         walk_count(params, ell, "adjacent"),
                         walk_count(params, ell, "nonadjacent")])
    table("7. Walk counts depend only on the relation (alpha,beta,gamma)",
          ["graph", "ell", "(a,b,c)", "same", "adjacent", "nonadjacent"], rows)

    # 8. restricted-walk probe sigma(u;p,q): distribution and pair power
    rows = []
    for name in ("Shrikhande", "rook4", "Paley17", "Clebsch"):
        g = cat[name]
        n = len(g)
        vals = Counter(sigma_probe(g, u, p, q)
                       for u in range(n) for p in range(n) for q in range(n)
                       if len({u, p, q}) == 3)
        for pins in [(0, 1), (0, 1, 2), (0, 1, 2, 3)]:
            adj, total = pairs_distinguished(g, pins, adjacency_signature)
            probe, _ = pairs_distinguished(g, pins, probe_signature)
            rows.append([name, dict(sorted(vals.items())) if pins == (0, 1) else "",
                         len(pins), f"{adj}/{total}", f"{probe}/{total}"])
    table("8. sigma(u;p,q) distribution; pairs distinguished adjacency vs probe",
          ["graph", "sigma dist", "pins", "adjacency", "probe"], rows)

    # 9. refinement partition growth under greedy pins
    rows = []
    for name in ("Petersen", "Shrikhande", "rook4", "Paley17"):
        g = cat[name]
        pins = []
        sizes = [refinement_partition_sizes(g)]
        while not refinement_discrete(g, tuple(pins)):
            best = min((v for v in range(len(g)) if v not in pins),
                       key=lambda v: max(refinement_partition_sizes(g, tuple(pins + [v]))))
            pins.append(best)
            sizes.append(refinement_partition_sizes(g, tuple(pins)))
        rows.append([name, " -> ".join(str(s) for s in sizes)])
    table("9. Colour-refinement partition sizes, greedy individualisation",
          ["graph", "partition sizes"], rows)

    # 10. WL dimension on same-parameter pairs
    latin_cyclic = latin_square_graph(5, seed=None)
    latin_other = latin_square_graph(5, seed=0)
    rigid_a = latin_square_graph(7, seed=0)
    rigid_b = latin_square_graph(7, seed=3)
    pairs = [("Shrikhande", shrikhande(), "rook4", rook(4)),
             ("T(6)", triangular(6), "symplectic2", symplectic(2)),
             ("Latin5 cyclic", latin_cyclic, "Latin5 other", latin_other),
             ("Latin7 rigid a", rigid_a, "Latin7 rigid b", rigid_b)]
    rows = []
    for na, g, nb, h in pairs:
        row = [f"{na} vs {nb}", srg_params(g), are_isomorphic(g, h)]
        for k in (1, 2):
            row.append(wl_distinguishes(g, h, k))
        if len(g) <= 16:
            row.append(wl_distinguishes(g, h, 3))
            row.append((wl_color_count(g, 3), wl_color_count(h, 3)))
        else:
            row.append("n/a (cost)")
            row.append("")
        rows.append(row)
    table("10. k-WL distinguishes? (same parameters => 1/2-WL blind)",
          ["pair", "params", "iso", "1-WL", "2-WL", "3-WL", "3-WL colours"], rows)

    # 11. Shrikhande versus rook: where the difference hides
    rows = []
    for name, g in (("Shrikhande", shrikhande()), ("rook4", rook(4))):
        auts = automorphisms(g)
        rows.append([name, len(auts), min_base(g, auts)[0], clique_number(g),
                     triangles(g), triangles(local_graph(g, 0)),
                     n_edges(local_graph(g, 0))])
    table("11. Same parameters, different graphs",
          ["graph", "|Aut|", "base", "clique", "triangles", "local tri", "local edges"],
          rows)

    # 12. Latin-square graphs: symmetry collapses with order
    rows = []
    for m in (5, 6, 7, 8):
        for seed in (None, 0, 1, 2):
            g = latin_square_graph(m, seed=seed)
            auts = automorphisms(g)
            rows.append([m, "cyclic" if seed is None else seed, srg_params(g),
                         len(auts), min_base(g, auts)[0]])
    table("12. Latin-square graphs L3(m): |Aut| and base by square",
          ["m", "square", "params", "|Aut|", "base"], rows)

    # 13. rigid SRGs: empty base, but refinement still needs pins
    rows = []
    for seed in range(4):
        g = latin_square_graph(7, seed=seed)
        auts = automorphisms(g)
        rows.append([seed, len(auts), min_base(g, auts)[0],
                     any(refinement_discrete(g, (v,)) for v in range(49)),
                     f"{random_pin_success(g, 2, 200, seed=1, mode='refinement'):.3f}",
                     f"{random_pin_success(g, 3, 200, seed=1, mode='refinement'):.3f}"])
    table("13. Latin7 (n=49): rigid yet 1 pin never discretises refinement",
          ["seed", "|Aut|", "base", "1 pin discrete?", "rand2", "rand3"], rows)

    # 14. Seidel switching: rook4 -> Shrikhande, and how rare SRG stays
    rows = []
    for name, g in (("rook4", rook(4)), ("Shrikhande", shrikhande()),
                    ("T(6)", triangular(6)), ("Paley17", paley(17)),
                    ("Clebsch", clebsch())):
        found = switching_search(g, 4000, seed=1)
        iso_self = sum(1 for _, h in found if are_isomorphic(g, h))
        rows.append([name, len(found), iso_self, len(found) - iso_self,
                     sorted({len(s) for s, _ in found})])
    table("14. Random Seidel switchings staying SRG (4000 trials)",
          ["graph", "stay SRG", "iso to self", "new type", "subset sizes"], rows)

    # 15. fixed points of nonidentity automorphisms
    rows = []
    for name, g in cat.items():
        if name == "T(7)":
            continue
        auts = automorphisms(g)
        nonid = [a for a in auts if any(a[v] != v for v in range(len(g)))]
        dist = Counter(fixed_points(a) for a in auts)
        rows.append([name, len(g), max(fixed_points(a) for a in nonid),
                     f"{sum(fixed_points(a) for a in auts) / len(auts):.2f}",
                     dict(sorted(dist.items()))])
    table("15. Fixed points: max over nonidentity, mean (= #orbits = 1)",
          ["graph", "n", "max fixed", "mean", "distribution"], rows)

    print(f"\nTotal: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
