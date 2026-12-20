"""Exact small-scale oracles for strongly regular graphs (SRGs).

Everything here is brute force / exact enumeration on bitmask adjacency:
automorphism groups are enumerated by backtracking, minimum bases and
minimum pin sets by searching subsets in increasing size, colour
refinement and k-dimensional Weisfeiler-Leman by exact hashing of
signatures.  Pure standard library.
"""
from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict

Graph = tuple  # tuple[int, ...] adjacency bitmasks, no self loops


# ---------------------------------------------------------------- basics
def make_graph(n, edges):
    adj = [0] * n
    for u, v in edges:
        if u == v:
            raise ValueError("self loop")
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return tuple(adj)


def n_vertices(g):
    return len(g)


def degree(g, v):
    return bin(g[v]).count("1")


def n_edges(g):
    return sum(degree(g, v) for v in range(len(g))) // 2


def adjacent(g, u, v):
    return bool(g[u] >> v & 1)


def complement(g):
    n = len(g)
    full = (1 << n) - 1
    return tuple(full ^ g[v] ^ (1 << v) for v in range(n))


def srg_params(g):
    """Return (n, k, lambda, mu) if g is strongly regular, else None.

    Trivial SRGs (disjoint unions of equal cliques and complements) also
    return their parameters; use is_trivial_srg to separate them.
    """
    n = len(g)
    if n < 2:
        return None
    degs = {degree(g, v) for v in range(n)}
    if len(degs) != 1:
        return None
    k = degs.pop()
    lam = mu = None
    for u in range(n):
        for v in range(u + 1, n):
            common = bin(g[u] & g[v]).count("1")
            if adjacent(g, u, v):
                if lam is None:
                    lam = common
                elif common != lam:
                    return None
            else:
                if mu is None:
                    mu = common
                elif common != mu:
                    return None
    if lam is None or mu is None:
        return None
    return (n, k, lam, mu)


def is_connected(g):
    n = len(g)
    seen = 1
    frontier = 1
    while frontier:
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            v = lsb.bit_length() - 1
            nxt |= g[v]
            f ^= lsb
        frontier = nxt & ~seen
        seen |= frontier
    return seen == (1 << n) - 1


def is_trivial_srg(g):
    """Disjoint union of equal cliques, or its complement (Babai's trivial)."""
    return (not is_connected(g)) or (not is_connected(complement(g)))


def triangles(g):
    n = len(g)
    t = 0
    for u in range(n):
        for v in range(u + 1, n):
            if adjacent(g, u, v):
                t += bin(g[u] & g[v] & (~((1 << (v + 1)) - 1))).count("1")
    return t


def clique_number(g):
    """Exact clique number by branch and bound (small graphs)."""
    n = len(g)
    best = [0]

    def expand(cand, size):
        while cand:
            if size + bin(cand).count("1") <= best[0]:
                return
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            expand(cand & g[v], size + 1)
            cand ^= lsb
        if size > best[0]:
            best[0] = size

    expand((1 << n) - 1, 0)
    return best[0]


def local_graph(g, v):
    """Induced subgraph on N(v), relabelled."""
    nbrs = [u for u in range(len(g)) if adjacent(g, v, u)]
    pos = {u: i for i, u in enumerate(nbrs)}
    edges = [(pos[u], pos[w]) for u in nbrs for w in nbrs
             if u < w and adjacent(g, u, w)]
    return make_graph(len(nbrs), edges)


# ------------------------------------------------------------ constructors
def petersen():
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, 5 + i) for i in range(5)]
    return make_graph(10, outer + inner + spokes)


def cycle_graph(n):
    return make_graph(n, [(i, (i + 1) % n) for i in range(n)])


def paley(q):
    """Paley graph of prime order q = 1 (mod 4)."""
    if q % 4 != 1:
        raise ValueError("q must be 1 mod 4")
    residues = {(x * x) % q for x in range(1, q)}
    edges = [(u, v) for u in range(q) for v in range(u + 1, q)
             if (u - v) % q in residues]
    return make_graph(q, edges)


def rook(m):
    """Square lattice graph L2(m): m x m grid, same row/column adjacent."""
    def idx(r, c):
        return r * m + c
    edges = []
    for r in range(m):
        for c in range(m):
            for c2 in range(c + 1, m):
                edges.append((idx(r, c), idx(r, c2)))
            for r2 in range(r + 1, m):
                edges.append((idx(r, c), idx(r2, c)))
    return make_graph(m * m, edges)


def shrikhande():
    """Shrikhande graph: Cayley graph of Z4 x Z4, same parameters as rook(4)."""
    gens = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    edges = []
    for a in range(4):
        for b in range(4):
            for da, db in gens:
                u, v = a * 4 + b, ((a + da) % 4) * 4 + ((b + db) % 4)
                if u < v:
                    edges.append((u, v))
    return make_graph(16, edges)


def triangular(m):
    """Triangular graph T(m): 2-subsets of an m-set, adjacent if intersecting."""
    pairs = list(itertools.combinations(range(m), 2))
    edges = [(i, j) for i in range(len(pairs)) for j in range(i + 1, len(pairs))
             if set(pairs[i]) & set(pairs[j])]
    return make_graph(len(pairs), edges)


def clebsch():
    """Clebsch graph (16,5,0,2): Cayley graph of F2^4, gens e_i and 1111."""
    gens = [1, 2, 4, 8, 15]
    edges = [(u, u ^ s) for u in range(16) for s in gens if u < (u ^ s)]
    return make_graph(16, edges)


def symplectic(m):
    """Symplectic graph over F2: nonzero vectors of F2^{2m}, adjacent iff
    the symplectic bilinear form B(x, y) = 1."""
    dim = 2 * m
    verts = list(range(1, 1 << dim))

    def form(x, y):
        s = 0
        for i in range(m):
            s ^= ((x >> i) & 1) & ((y >> (m + i)) & 1)
            s ^= ((x >> (m + i)) & 1) & ((y >> i) & 1)
        return s

    edges = [(i, j) for i, x in enumerate(verts) for j, y in enumerate(verts)
             if i < j and form(x, y)]
    return make_graph(len(verts), edges)


def symplectic_aut_order(m):
    """|Sp(2m, 2)| = 2^{m^2} prod_{i=1}^m (2^{2i} - 1)."""
    order = 1 << (m * m)
    for i in range(1, m + 1):
        order *= (1 << (2 * i)) - 1
    return order


def disjoint_cliques(clique_size, count):
    edges = []
    for c in range(count):
        base = c * clique_size
        edges += [(base + i, base + j) for i in range(clique_size)
                  for j in range(i + 1, clique_size)]
    return make_graph(clique_size * count, edges)


def paley25():
    """Paley graph of order 25 over GF(25) = F5[x]/(x^2+2)."""
    def mul(a, b):
        x, y = a
        u, v = b
        return ((x * u - 2 * y * v) % 5, (x * v + y * u) % 5)

    elems = [(a, b) for a in range(5) for b in range(5)]
    residues = {mul(e, e) for e in elems if e != (0, 0)}
    edges = [(i, j) for i, (a, b) in enumerate(elems)
             for j, (c, d) in enumerate(elems)
             if i < j and ((a - c) % 5, (b - d) % 5) in residues]
    return make_graph(25, edges)


def random_latin_square(m, seed=0):
    """Random Latin square by MRV backtracking with shuffled symbols."""
    rng = random.Random(seed)
    tab = [[-1] * m for _ in range(m)]
    rows = [set() for _ in range(m)]
    cols = [set() for _ in range(m)]
    cells = [(r, c) for r in range(m) for c in range(m)]

    def rec(done):
        if done == len(cells):
            return True
        best, best_opts = None, None
        for r, c in cells:
            if tab[r][c] < 0:
                opts = [s for s in range(m)
                        if s not in rows[r] and s not in cols[c]]
                if best_opts is None or len(opts) < len(best_opts):
                    best, best_opts = (r, c), opts
        r, c = best
        rng.shuffle(best_opts)
        for s in best_opts:
            tab[r][c] = s
            rows[r].add(s)
            cols[c].add(s)
            if rec(done + 1):
                return True
            tab[r][c] = -1
            rows[r].discard(s)
            cols[c].discard(s)
        return False

    rec(0)
    return tab


def latin_square_graph(m, table=None, seed=0):
    """Latin-square graph L3(m): cells adjacent iff same row, column or
    symbol.  Strongly regular with parameters
    (m^2, 3(m-1), m, 6) for the orders used here (verified in tests);
    table=None uses the cyclic square, seed gives a random square."""
    if table is None:
        if seed is None:
            table = [[(r + c) % m for c in range(m)] for r in range(m)]
        else:
            table = random_latin_square(m, seed)
    cells = [(r, c) for r in range(m) for c in range(m)]
    edges = []
    for i, (r, c) in enumerate(cells):
        for j, (r2, c2) in enumerate(cells):
            if i < j and (r == r2 or c == c2 or table[r][c] == table[r2][c2]):
                edges.append((i, j))
    return make_graph(m * m, edges)


def catalog():
    """name -> graph, the small SRGs used throughout."""
    return {
        "C5": cycle_graph(5),
        "Petersen": petersen(),
        "rook3": rook(3),
        "Paley13": paley(13),
        "Paley17": paley(17),
        "Shrikhande": shrikhande(),
        "rook4": rook(4),
        "Clebsch": clebsch(),
        "T(5)": triangular(5),
        "T(6)": triangular(6),
        "symplectic2": symplectic(2),
        "T(7)": triangular(7),
    }


# ------------------------------------------------------- automorphisms
def _refine_joint(g, h, pins_g, pins_h):
    """Colour refinement on both graphs with corresponding pins
    individualised; colour ids are shared, so equal ids mean equal
    refinement signatures.  Returns (colors_g, colors_h) or None if the
    colour multisets already differ."""
    n = len(g)
    colors = []
    for pins in (pins_g, pins_h):
        c = [0] * n
        for i, p in enumerate(pins):
            c[p] = i + 1
        colors.append(c)
    graphs = (g, h)
    while True:
        if Counter(colors[0]) != Counter(colors[1]):
            return None
        all_sigs = []
        for graph, col in zip(graphs, colors):
            class_masks = {}
            for v in range(n):
                class_masks[col[v]] = class_masks.get(col[v], 0) | (1 << v)
            classes = sorted(class_masks)
            sigs = []
            for v in range(n):
                sigs.append((col[v], tuple(
                    bin(graph[v] & class_masks[c]).count("1")
                    for c in classes)))
            all_sigs.append(sigs)
        uniq = {s: i for i, s in enumerate(
            sorted({s for sigs in all_sigs for s in sigs}, key=repr))}
        new = [[uniq[s] for s in sigs] for sigs in all_sigs]
        if len(set(new[0])) == len(set(colors[0])):
            if Counter(new[0]) != Counter(new[1]):
                return None
            return new[0], new[1]
        colors = new


def _backtrack_maps(g, h, limit=None):
    """All isomorphisms g -> h as tuples (image of each vertex), exact,
    by individualisation-refinement search."""
    n = len(g)
    if n != len(h):
        return []
    if sorted(degree(g, v) for v in range(n)) != \
            sorted(degree(h, v) for v in range(n)):
        return []
    results = []

    def rec(pins_g, pins_h):
        if limit is not None and len(results) >= limit:
            return
        refined = _refine_joint(g, h, pins_g, pins_h)
        if refined is None:
            return
        colors_g, colors_h = refined
        cells = defaultdict(list)
        for v, c in enumerate(colors_g):
            cells[c].append(v)
        big = [cell for cell in cells.values() if len(cell) > 1]
        if not big:
            pos_h = {c: v for v, c in enumerate(colors_h)}
            mapping = tuple(pos_h[colors_g[v]] for v in range(n))
            if all(adjacent(g, u, v) == adjacent(h, mapping[u], mapping[v])
                   for u in range(n) for v in range(n)):
                results.append(mapping)
            return
        cell = min(big, key=len)
        v = cell[0]
        targets = [w for w in range(n) if colors_h[w] == colors_g[v]]
        for w in targets:
            rec(pins_g + (v,), pins_h + (w,))
            if limit is not None and len(results) >= limit:
                return

    rec((), ())
    return results


_AUT_CACHE = {}


def automorphisms(g, limit=None):
    """All automorphisms, memoised (graphs are hashable bitmask tuples)."""
    if limit is None and g in _AUT_CACHE:
        return list(_AUT_CACHE[g])
    result = _backtrack_maps(g, g, limit=limit)
    if limit is None:
        _AUT_CACHE[g] = tuple(result)
    return result


def automorphisms_fixing(g, pins, limit=None):
    """Automorphisms fixing every pin pointwise (the stabilizer), exact.
    Individualises the pins first on both sides, so certifying a base of
    a large group does not enumerate the whole group."""
    pins = tuple(pins)
    results = []

    def rec(pins_g, pins_h):
        if limit is not None and len(results) >= limit:
            return
        refined = _refine_joint(g, g, pins_g, pins_h)
        if refined is None:
            return
        colors_g, colors_h = refined
        cells = defaultdict(list)
        for v, c in enumerate(colors_g):
            cells[c].append(v)
        big = [cell for cell in cells.values() if len(cell) > 1]
        if not big:
            pos_h = {c: v for v, c in enumerate(colors_h)}
            mapping = tuple(pos_h[colors_g[v]] for v in range(len(g)))
            if all(mapping[p] == p for p in pins) and all(
                    adjacent(g, u, v) == adjacent(g, mapping[u], mapping[v])
                    for u in range(len(g)) for v in range(len(g))):
                results.append(mapping)
            return
        cell = min(big, key=len)
        v = cell[0]
        for w in range(len(g)):
            if colors_h[w] == colors_g[v]:
                rec(pins_g + (v,), pins_h + (w,))
                if limit is not None and len(results) >= limit:
                    return

    rec(pins, pins)
    return results


def isomorphisms(g, h, limit=None):
    return _backtrack_maps(g, h, limit=limit)


def are_isomorphic(g, h):
    return len(_backtrack_maps(g, h, limit=1)) == 1


def orbits(auts, n):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in auts:
        for v in range(n):
            parent[find(v)] = find(a[v])
    groups = defaultdict(list)
    for v in range(n):
        groups[find(v)].append(v)
    return sorted(groups.values(), key=lambda grp: (-len(grp), grp))


def stabilizer_size(auts, pins):
    pins = tuple(pins)
    return sum(1 for a in auts if all(a[p] == p for p in pins))


def is_base(auts, pins):
    return stabilizer_size(auts, pins) == 1


def min_base(g, auts=None):
    """Exact minimum base size and one witness.

    A base is a hitting set for the moved-point sets of the nonidentity
    automorphisms; branch on the moved points of one uncovered element,
    searching by increasing size.
    """
    n = len(g)
    if auts is None:
        auts = automorphisms(g)
    moved = []
    seen = set()
    for a in auts:
        pts = frozenset(v for v in range(n) if a[v] != v)
        if pts and pts not in seen:
            seen.add(pts)
            moved.append(pts)
    if not moved:
        return 0, ()
    # keep only inclusion-minimal moved sets: hitting them hits all
    moved.sort(key=len)
    minimal = []
    for pts in moved:
        if not any(m <= pts for m in minimal):
            minimal.append(pts)

    def search(uncovered, budget, chosen):
        if not uncovered:
            return chosen
        if budget == 0:
            return None
        pts = min(uncovered, key=len)
        for v in sorted(pts):
            rest = [s for s in uncovered if v not in s]
            found = search(rest, budget - 1, chosen + (v,))
            if found is not None:
                return found
        return None

    for r in range(1, n + 1):
        found = search(minimal, r, ())
        if found is not None:
            return r, tuple(sorted(found))
    raise AssertionError("unreachable")


def greedy_base(g, auts):
    """Greedy base: repeatedly pin the vertex that most shrinks stabilizer."""
    pins = []
    current = list(auts)
    while len(current) > 1:
        best_v, best_sub = None, None
        for v in range(len(g)):
            if v in pins:
                continue
            sub = [a for a in current if a[v] == v]
            if best_sub is None or len(sub) < len(best_sub):
                best_v, best_sub = v, sub
        pins.append(best_v)
        current = best_sub
    return tuple(pins)


def fixed_points(aut):
    return sum(1 for v, w in enumerate(aut) if v == w)


# ------------------------------------------------- refinement and probes
def color_refinement(g, pins=()):
    """Stable colouring after individualising pins (each its own colour).

    Returns a list of colour ids; ids are assigned by sorted signature so
    the result is deterministic.
    """
    n = len(g)
    colors = [0] * n
    for i, p in enumerate(pins):
        colors[p] = i + 1
    while True:
        sigs = []
        for v in range(n):
            counts = Counter()
            m = g[v]
            while m:
                lsb = m & -m
                counts[colors[lsb.bit_length() - 1]] += 1
                m ^= lsb
            sigs.append((colors[v], tuple(sorted(counts.items()))))
        uniq = {s: i for i, s in enumerate(sorted(set(sigs), key=repr))}
        new = [uniq[s] for s in sigs]
        if len(set(new)) == len(set(colors)):
            return new
        colors = new


def refinement_partition_sizes(g, pins=()):
    return sorted(Counter(color_refinement(g, pins)).values(), reverse=True)


def refinement_discrete(g, pins=()):
    return len(set(color_refinement(g, pins))) == len(g)


def _min_pins(g, predicate, max_r=None):
    n = len(g)
    if predicate(()):
        return 0, ()
    top = n if max_r is None else max_r
    for r in range(1, top + 1):
        for pins in itertools.combinations(range(n), r):
            if predicate(pins):
                return r, pins
    return None, None


def min_refinement_pins(g):
    return _min_pins(g, lambda p: refinement_discrete(g, p))


def adjacency_signature(g, u, pins):
    if u in pins:
        return ("pin", pins.index(u))
    return tuple(1 if adjacent(g, u, p) else 0 for p in pins)


def adjacency_distinguishes(g, pins):
    sigs = [adjacency_signature(g, u, pins) for u in range(len(g))]
    return len(set(sigs)) == len(g)


def min_adjacency_pins(g):
    return _min_pins(g, lambda p: adjacency_distinguishes(g, p))


def probe_signature(g, u, pins):
    """Restricted-walk probe: for every subset T of pins, the number of
    common neighbours of u and all pins in T, plus adjacency to pins.
    The |T| = 2 entries are the paper's sigma(u; p, q) quantities."""
    if u in pins:
        return ("pin", pins.index(u))
    out = [tuple(1 if adjacent(g, u, p) else 0 for p in pins)]
    for r in range(1, len(pins) + 1):
        for subset in itertools.combinations(pins, r):
            mask = g[u]
            for p in subset:
                mask &= g[p]
            out.append(bin(mask).count("1"))
    return tuple(out)


def probe_distinguishes(g, pins):
    sigs = [probe_signature(g, u, pins) for u in range(len(g))]
    return len(set(sigs)) == len(g)


def min_probe_pins(g):
    return _min_pins(g, lambda p: probe_distinguishes(g, p))


def pairs_distinguished(g, pins, signature):
    n = len(g)
    sigs = [signature(g, u, pins) for u in range(n)]
    total = n * (n - 1) // 2
    same = sum(c * (c - 1) // 2 for c in Counter(sigs).values())
    return total - same, total


# ---------------------------------------------------------------- walks
def walk_coefficients(params, ell):
    """A^ell = alpha I + beta A + gamma J for an SRG, exact integers."""
    n, k, lam, mu = params
    a, b, c = 1, 0, 0
    for _ in range(ell):
        a, b, c = b * (k - mu), a + b * (lam - mu), b * mu + c * k
    return a, b, c


def walk_count(params, ell, relation):
    """Walks of length ell between vertices in the given relation:
    'same', 'adjacent' or 'nonadjacent'."""
    a, b, c = walk_coefficients(params, ell)
    if relation == "same":
        return a + c
    if relation == "adjacent":
        return b + c
    if relation == "nonadjacent":
        return c
    raise ValueError(relation)


def adjacency_power(g, ell):
    n = len(g)
    mat = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    adj = [[1 if adjacent(g, i, j) else 0 for j in range(n)] for i in range(n)]
    for _ in range(ell):
        mat = [[sum(mat[i][t] * adj[t][j] for t in range(n))
                for j in range(n)] for i in range(n)]
    return mat


def sigma_probe(g, u, p, q):
    """|N(u) cap N(p) cap N(q)|: length-2 walks u->p through N(q)."""
    return bin(g[u] & g[p] & g[q]).count("1")


# ------------------------------------------------------------------- WL
def _wl_joint(graphs, k):
    """k-WL colour multisets for several graphs, colours shared across
    graphs so multisets are comparable.  Returns list of Counters."""
    if k == 1:
        # ordinary colour refinement from the uniform colouring; run the
        # signature hashing jointly
        colorings = [[0] * len(g) for g in graphs]
        while True:
            all_sigs = []
            for g, colors in zip(graphs, colorings):
                sigs = []
                for v in range(len(g)):
                    counts = Counter()
                    m = g[v]
                    while m:
                        lsb = m & -m
                        counts[colors[lsb.bit_length() - 1]] += 1
                        m ^= lsb
                    sigs.append((colors[v], tuple(sorted(counts.items()))))
                all_sigs.append(sigs)
            uniq = {s: i for i, s in enumerate(
                sorted({s for sigs in all_sigs for s in sigs}, key=repr))}
            new = [[uniq[s] for s in sigs] for sigs in all_sigs]
            if [len(set(c)) for c in new] == [len(set(c)) for c in colorings]:
                return [Counter(c) for c in new]
            colorings = new

    tuple_sets = []
    colorings = []
    for g in graphs:
        n = len(g)
        tuples = list(itertools.product(range(n), repeat=k))
        tuple_sets.append(tuples)
        colorings.append([None] * len(tuples))

    def initial(g, t):
        return tuple(
            0 if t[i] == t[j] else (1 if adjacent(g, t[i], t[j]) else 2)
            for i in range(k) for j in range(k))

    all_init = [[initial(g, t) for t in tuples]
                for g, tuples in zip(graphs, tuple_sets)]
    uniq = {s: i for i, s in enumerate(
        sorted({s for sigs in all_init for s in sigs}, key=repr))}
    colorings = [[uniq[s] for s in sigs] for sigs in all_init]

    while True:
        all_sigs = []
        for g, tuples, colors in zip(graphs, tuple_sets, colorings):
            n = len(g)
            index = {t: i for i, t in enumerate(tuples)}
            sigs = []
            for t in tuples:
                bag = Counter()
                for x in range(n):
                    bag[tuple(colors[index[t[:i] + (x,) + t[i + 1:]]]
                              for i in range(k))] += 1
                sigs.append((colors[index[t]], tuple(sorted(bag.items()))))
            all_sigs.append(sigs)
        uniq = {s: i for i, s in enumerate(
            sorted({s for sigs in all_sigs for s in sigs}, key=repr))}
        new = [[uniq[s] for s in sigs] for sigs in all_sigs]
        if [len(set(c)) for c in new] == [len(set(c)) for c in colorings]:
            return [Counter(c) for c in new]
        colorings = new


def wl_distinguishes(g, h, k):
    a, b = _wl_joint([g, h], k)
    return a != b


def wl_color_count(g, k):
    return len(_wl_joint([g], k)[0])


# --------------------------------------------------------------- switching
def seidel_switch(g, subset):
    """Complement all edges across the cut (subset, complement)."""
    n = len(g)
    s = set(subset)
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            e = adjacent(g, u, v)
            if (u in s) != (v in s):
                e = not e
            if e:
                edges.append((u, v))
    return make_graph(n, edges)


def switching_search(g, trials, seed=0, subset_size=None):
    """Random Seidel switchings; keep those that stay SRG with the same
    parameters.  Returns list of (subset, switched graph)."""
    rng = random.Random(seed)
    n = len(g)
    params = srg_params(g)
    found = []
    seen = set()
    for _ in range(trials):
        size = subset_size if subset_size is not None else rng.randrange(1, n)
        subset = tuple(sorted(rng.sample(range(n), size)))
        if subset in seen:
            continue
        seen.add(subset)
        h = seidel_switch(g, subset)
        if srg_params(h) == params:
            found.append((subset, h))
    return found


# ------------------------------------------------------------------ misc
def one_pin_distinguish_prob(params, adjacent_pair):
    """Paper eq. (1.4): probability a uniform random pin distinguishes a
    given pair, by adjacency alone."""
    n, k, lam, mu = params
    return 2 * (k - (lam if adjacent_pair else mu)) / n


def adjacency_pin_lower_bound(params):
    """Paper eq. (1.6): r >= (n-1)/(k+1) for adjacency-only distinguishing."""
    n, k, lam, mu = params
    return (n - 1) / (k + 1)


def babai_old_base_bound(params):
    """Paper eq. (1.5): base of size at most 2 (n/k) ln n (adjacency)."""
    n, k, lam, mu = params
    return 2 * (n / k) * math.log(n)


def random_pin_success(g, r, trials, seed=0, mode="base", auts=None):
    """Fraction of random r-pin sets that form a base / make refinement
    discrete / distinguish by adjacency / by probes."""
    rng = random.Random(seed)
    n = len(g)
    if mode == "base" and auts is None:
        auts = automorphisms(g)
    ok = 0
    for _ in range(trials):
        pins = tuple(sorted(rng.sample(range(n), r))) if r else ()
        if mode == "base":
            good = is_base(auts, pins)
        elif mode == "refinement":
            good = refinement_discrete(g, pins)
        elif mode == "adjacency":
            good = adjacency_distinguishes(g, pins)
        elif mode == "probe":
            good = probe_distinguishes(g, pins)
        else:
            raise ValueError(mode)
        ok += good
    return ok / trials
