"""Script checks behind the verdicts on the 30 sampled rows of `outputs/sample_30.csv`, and behind the readings of
the four disagreeing rows whose attempts in the public rollouts were rewarded for Polaris's key.

Each problem was first solved without either key in view. Each function below recomputes that answer by
enumeration, simulation, exact arithmetic or sympy rather than restating a hand formula, asserts it, and returns
it. Where a statement admits two readings, the function computes both, and the answer lists them separated by
`; `. Functions are named by the problem's 0-based line in Polaris-53K's `polaris-data-53K.jsonl`.

Run it with any Python 3.12 that has numpy, sympy and mpmath (a Marin checkout's environment has all three):

    uv run --no-sync python /path/to/sample_checks.py
"""

import itertools
import random
from fractions import Fraction
from math import comb, gcd, isqrt

import mpmath
import numpy as np
import sympy as sp

SEED = 20261225
"""Seed of the random draws in the checks that sample (rows 24380, 29412 and 237); fixed when they were written."""


def polygon_area(poly):
    total = 0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def clip_halfplane(poly, a, b, c):
    """Keep the part of poly where a*x + b*y + c >= 0 (Sutherland-Hodgman, exact if inputs are exact)."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        vp = a * p[0] + b * p[1] + c
        vq = a * q[0] + b * q[1] + c
        if vp >= 0:
            out.append(p)
        if (vp > 0 and vq < 0) or (vp < 0 and vq > 0):
            s = vp / (vp - vq)
            out.append((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])))
    return out


def clip_convex(subject, clipper):
    """Intersect polygon subject with a counter-clockwise convex polygon clipper."""
    poly = list(subject)
    for i in range(len(clipper)):
        (x1, y1), (x2, y2) = clipper[i], clipper[(i + 1) % len(clipper)]
        # left side of the directed edge (x1, y1) -> (x2, y2)
        a, b = -(y2 - y1), (x2 - x1)
        c = -(a * x1 + b * y1)
        poly = clip_halfplane(poly, a, b, c)
        if not poly:
            return []
    return poly


def tilings(cells, placed):
    """Every tiling of the cell set by 1 x 3 and 3 x 1 tiles, each tile as (x, y, width, height)."""
    if not cells:
        yield list(placed)
        return
    cx, cy = min(cells)
    for dx, dy in ((3, 1), (1, 3)):
        block = {(cx + i, cy + j) for i in range(dx) for j in range(dy)}
        if block <= cells:
            yield from tilings(cells - block, [*placed, (cx, cy, dx, dy)])


def long_side_contact(t1, t2):
    """Two tiles share a whole long side."""
    x1, y1, a1, b1 = t1
    x2, y2, a2, b2 = t2
    if a1 == a2 and b1 == b2 == 3 and (x1 + a1 == x2 or x2 + a2 == x1):
        return min(y1 + b1, y2 + b2) - max(y1, y2) == 3
    if b1 == b2 and a1 == a2 == 3 and (y1 + b1 == y2 or y2 + b2 == y1):
        return min(x1 + a1, x2 + a2) - max(x1, x2) == 3
    return False


def row_237():
    """Area covered by two 12 x 12 squares when one is centred on a corner of the other, by exact clipping."""
    rng = random.Random(SEED)
    square = [
        (Fraction(0), Fraction(0)),
        (Fraction(12), Fraction(0)),
        (Fraction(12), Fraction(12)),
        (Fraction(0), Fraction(12)),
    ]
    center = (Fraction(12), Fraction(12))
    rotations = [
        (Fraction(1), Fraction(0)),
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(12, 13)),
        (Fraction(8, 17), Fraction(15, 17)),
        (Fraction(0), Fraction(1)),
        (Fraction(4, 5), Fraction(3, 5)),
    ]
    for cs, sn in rotations:
        corners = [(-6, -6), (6, -6), (6, 6), (-6, 6)]
        jklm = [(center[0] + cs * u - sn * v, center[1] + sn * u + cs * v) for u, v in corners]
        overlap = polygon_area(clip_convex(square, jklm))
        assert overlap == 36
        assert 144 + 144 - overlap == 252
    for _ in range(20):
        th = rng.uniform(0, 2 * np.pi)
        cs, sn = np.cos(th), np.sin(th)
        jklm = [(12 + cs * u - sn * v, 12 + sn * u + cs * v) for u, v in [(-6, -6), (6, -6), (6, 6), (-6, 6)]]
        fsq = [(float(px), float(py)) for px, py in square]
        assert abs(polygon_area(clip_convex(fsq, jklm)) - 36) < 1e-9
    return "252"


def row_1152():
    """Monotone lattice paths A -> B -> C (126), and 12-step paths of unit moves from A to C through B (0)."""

    def monotone(dx, dy):
        grid = [[0] * (dy + 1) for _ in range(dx + 1)]
        for i in range(dx + 1):
            for j in range(dy + 1):
                grid[i][j] = 1 if i == 0 or j == 0 else grid[i - 1][j] + grid[i][j - 1]
        return grid[dx][dy]

    through_b = monotone(5, 2) * monotone(2, 2)
    assert through_b == 126 and 7 + 4 == 11  # a shortest A -> C path has 11 steps, not 12
    a_pt, b_pt, c_pt = (0, 0), (5, 2), (7, 4)
    states = {(a_pt, False): 1}
    for _ in range(12):
        nxt = {}
        for (pt, seen), cnt in states.items():
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (pt[0] + dx, pt[1] + dy)
                if not (-3 <= q[0] <= 10 and -3 <= q[1] <= 7):
                    continue
                key = (q, seen or q == b_pt)
                nxt[key] = nxt.get(key, 0) + cnt
        states = nxt
    assert states.get((c_pt, True), 0) == 0
    return "126; 0"


def row_2161():
    """Least a >= 2012 with a - b prime and ab a perfect square: b = 0 allowed (2017), and b > 0 (2025)."""
    primes = set(sp.primerange(2, 3000))

    def is_square(v):
        return v >= 0 and isqrt(v) ** 2 == v

    def min_a(b_min):
        for a in range(2012, 3000):
            for b in range(b_min, a):
                if (a - b) in primes and is_square(a * b):
                    return a, b
        raise AssertionError

    # Literal: b may be 0 (0 = 0^2 is a perfect square); a negative b gives ab < 0.
    assert min_a(-100) == (2017, 0)
    assert min_a(1) == (2025, 1936)
    return "2017; 2025"


def row_3001():
    """Probability that a candidate of the rational root theorem is a root of the quintic."""
    x = sp.symbols("x")
    poly = -400 * x**5 + 2660 * x**4 - 3602 * x**3 + 1510 * x**2 + 18 * x - 90
    roots = sp.roots(poly, x)
    assert sum(roots.values()) == 5 and len(roots) == 5 and all(r.is_rational for r in roots)
    num = [d for d in range(1, 91) if 90 % d == 0]
    den = [d for d in range(1, 401) if 400 % d == 0]
    candidates = {s * Fraction(p, q) for p in num for q in den for s in (1, -1)}
    hits = sum(1 for c in candidates if poly.subs(x, sp.Rational(c.numerator, c.denominator)) == 0)
    assert hits == 5 and len(candidates) == 144
    assert Fraction(hits, len(candidates)) == Fraction(5, 144)
    return "5/144"


def row_3598():
    """100m + n for the other asymptote (slope -m/n) of the hyperbola through four points with one of slope 20/17."""
    x, y = sp.symbols("x y")
    a, b, c, d, e, f = sp.symbols("a b c d e f")
    conic = a * x**2 + b * x * y + c * y**2 + d * x + e * y + f
    eqs = [conic.subs({x: px, y: py}) for px, py in [(2, 5), (7, 3), (1, 1), (10, 10)]]
    s1 = sp.Rational(20, 17)
    eqs.append(a + b * s1 + c * s1**2)  # direction (1, s1) is asymptotic
    sol = sp.solve([*eqs, f - 1], [a, b, c, d, e, f], dict=True)
    assert len(sol) == 1
    sol = sol[0]
    s = sp.symbols("s")
    slopes = sp.solve(sol[a] + sol[b] * s + sol[c] * s**2, s)
    other = [v for v in slopes if v != s1]
    assert len(other) == 1
    other = other[0]
    assert sol[b] ** 2 - 4 * sol[a] * sol[c] > 0  # hyperbola
    mat = sp.Matrix(
        [[sol[a], sol[b] / 2, sol[d] / 2], [sol[b] / 2, sol[c], sol[e] / 2], [sol[d] / 2, sol[e] / 2, sol[f]]]
    )
    assert mat.det() != 0  # non-degenerate
    m, n = sp.fraction(-other)
    assert other == sp.Rational(-141, 127) and gcd(int(m), int(n)) == 1
    assert 100 * m + n == 14227
    return "14227"


def row_4491():
    """Ordered (720) and unordered (120) three-letter initials from A to J with no letter repeated."""
    letters = "ABCDEFGHIJ"
    ordered = sum(1 for _ in itertools.permutations(letters, 3))
    unordered = sum(1 for _ in itertools.combinations(letters, 3))
    assert ordered == 720 and unordered == 120
    return "720; 120"


def row_4510():
    """Integer lengths of the segments from B to the hypotenuse of the right triangle with legs 20 and 21."""
    t = sp.symbols("t", real=True)
    # B at the origin, A = (0, 20), C = (21, 0); P(t) runs along AC.
    dist2 = (21 * t) ** 2 + (20 * (1 - t)) ** 2
    count = 0
    for length in range(1, 40):
        sols = {s for s in sp.solve(sp.Eq(dist2, length**2), t) if s.is_real and 0 <= s <= 1}
        count += len(sols)
    assert count == 13
    return "13"


def row_13889():
    """Probability that a three-digit number with distinct digits is not divisible by 3."""
    nums = [n for n in range(100, 1000) if len(set(str(n))) == 3]
    assert len(nums) == 648
    assert Fraction(sum(1 for n in nums if n % 3 != 0), len(nums)) == Fraction(35, 54)
    # Alternative: the probability over the unordered digit set chosen.
    sets = list(itertools.combinations(range(10), 3))
    assert Fraction(sum(1 for s in sets if sum(s) % 3 != 0), len(sets)) == Fraction(13, 20)
    return "35/54"


def row_14456():
    """Share of the first-quadrant region under p that lies between p and q, by exact clipping."""
    tri = [(Fraction(0), Fraction(0)), (Fraction(4), Fraction(0)), (Fraction(0), Fraction(8))]  # under p: y = -2x + 8
    between = clip_halfplane(tri, Fraction(3), Fraction(1), Fraction(-9))  # above q: y >= -3x + 9
    area_below_p = polygon_area(tri)
    area_between = polygon_area(between)
    assert area_below_p == 16 and area_between == 3
    assert round(float(area_between / area_below_p), 2) == 0.19
    # The reading that subtracts the whole area under q, ignoring that the lines cross at x = 1.
    naive = (Fraction(16) - Fraction(27, 2)) / 16
    assert round(float(naive), 2) == 0.16
    return "0.19"


def row_14681():
    """Pairs of books of different subjects: every shelf holds all three subjects (2178), or one subject each (242)."""
    subjects = {"Chinese": 10, "math": 9, "English": 8}

    def count(books):
        return sum(1 for b1, b2 in itertools.combinations(books, 2) if b1[1] != b2[1])

    # Literal "each having": every shelf holds 10 + 9 + 8 distinct books.
    each = [(sh, s, k) for sh in range(3) for s, n in subjects.items() for k in range(n)]
    # The usual source wording: the three shelves hold 10 Chinese, 9 math and 8 English books respectively.
    resp = [(0, s, k) for s, n in subjects.items() for k in range(n)]
    assert count(each) == 2178 and count(resp) == 242
    return "2178; 242"


def row_14865():
    """Pies Masha eats when she and the bear eat equal amounts of raspberries, solved with sympy."""
    r, p, t1, t2 = sp.symbols("r p t1 t2", positive=True)
    # Phase 1 (t1): Masha eats raspberries at r, the bear pies at 3p. Phase 2 (t2): Masha pies at p, the bear
    # raspberries at 3r.
    sol = sp.solve([sp.Eq(r * t1, 3 * r * t2), sp.Eq(3 * p * t1 + p * t2, 40)], [t1, p], dict=True)
    assert len(sol) == 1
    assert sp.simplify(sol[0][p] * t2) == 4
    return "4"


def row_16590():
    """Fewest five-minute slots to fry both sides of three cutlets two at a time, by breadth-first search."""
    frontier = {(2, 2, 2)}  # sides left per cutlet
    slots = 0
    while (0, 0, 0) not in frontier:
        nxt = set()
        for st in frontier:
            avail = [i for i in range(3) if st[i] > 0]
            for k in (1, 2):
                for pick in itertools.combinations(avail, k):
                    new = list(st)
                    for i in pick:
                        new[i] -= 1
                    nxt.add(tuple(new))
        frontier = nxt
        slots += 1
    assert slots * 5 == 15
    return "Yes (15 minutes)"


def row_17022():
    """Fewest marked squares of an 8 x 8 board, pairwise not touching and touching every unmarked square."""
    cells = [(r, c) for r in range(8) for c in range(8)]

    def cheb(u, v):
        return max(abs(u[0] - v[0]), abs(u[1] - v[1]))

    marks = [(r, c) for r in (1, 4, 7) for c in (1, 4, 7)]
    assert all(cheb(u, v) >= 2 for u, v in itertools.combinations(marks, 2))  # condition (1)
    assert all(any(cheb(u, m) <= 1 for m in marks) for u in cells)  # condition (2)
    # Lower bound: 9 squares with pairwise disjoint closed neighbourhoods each need their own mark.
    packing = [(r, c) for r in (0, 3, 6) for c in (0, 3, 6)]
    hoods = [{u for u in cells if cheb(u, p) <= 1} for p in packing]
    assert all(not (h1 & h2) for h1, h2 in itertools.combinations(hoods, 2))
    assert len(marks) == len(packing) == 9
    return "9"


def row_17764():
    """Probability of a club, then a heart, then a king, by enumerating ordered deals of three cards."""
    deck = [(r, s) for r in range(13) for s in "CDHS"]  # rank 12 is the king
    good = total = 0
    for c1, c2, c3 in itertools.permutations(deck, 3):
        total += 1
        if c1[1] == "C" and c2[1] == "H" and c3[0] == 12:
            good += 1
    assert Fraction(good, total) == Fraction(1, 204)
    return "1/204"


def row_18220():
    """Alpha's plates minus Beta's plates (LLNNNNL against LLLNNNL); Alpha issues fewer."""

    def count(fmt):
        n = 1
        for ch in fmt:
            n *= len("ABCDEFGHIJKLMNOPQRSTUVWXYZ") if ch == "L" else len("0123456789")
        return n

    alpha, beta = count("LLNNNNL"), count("LLLNNNL")
    assert alpha == 175_760_000 and beta == 456_976_000
    assert alpha - beta == -281_216_000
    # Literal: Alpha - Beta = -281216000 (Alpha issues fewer); magnitude: Beta issues 281216000 more.
    return "-281216000; 281216000"


def row_20074():
    """Area of the rectangle tiled by three 7 x 21 rectangles in the contacts the text gives, by enumerating tilings."""
    found = set()
    for w, h in [(1, 9), (3, 3), (9, 1)]:  # in units of 7 feet; each tile is 1 x 3
        for tiling in tilings({(i, j) for i in range(w) for j in range(h)}, []):
            pairs = [(i, j) for i, j in itertools.combinations(range(3), 2) if long_side_contact(tiling[i], tiling[j])]
            linked = {i for pair in pairs for i in pair}
            if len(pairs) >= 2 and linked == {0, 1, 2}:
                found.add(w * h * 49)  # square feet: each unit cell is 7 x 7
                assert (w, h) == (3, 3)
    assert found == {441}
    return "441"


def row_20195():
    """Pages taken when whole consecutive sheets go (26), and the run lengths if any consecutive pages may go."""
    pages = list(range(1, 51))
    sheet_answers = set()  # sheet s holds pages 2s - 1 and 2s; remove sheets a..b, not all of them
    for a in range(1, 26):
        for b in range(a, 26):
            removed = set(range(2 * a - 1, 2 * b + 1))
            rest = [p for p in pages if p not in removed]
            if rest and Fraction(sum(rest), len(rest)) == 19:
                sheet_answers.add(len(removed))
    assert sheet_answers == {26}
    page_answers = set()
    for i in range(1, 51):
        for j in range(i, 51):
            rest = [p for p in pages if not i <= p <= j]
            if rest and Fraction(sum(rest), len(rest)) == 19:
                page_answers.add(j - i + 1)
    assert page_answers == {13, 25, 26}
    return "26"


def row_20371():
    """Largest heart + club with heart * club = 48 and heart even."""
    best = max(h + 48 // h for h in range(1, 49) if 48 % h == 0 and h % 2 == 0)
    assert best == 49
    return "49"


def row_23101():
    """Most segments on 10 points with no triangle and no quadrilateral: the Petersen graph and a counting bound."""
    edges = set()
    for i in range(5):
        edges.add(frozenset((i, (i + 1) % 5)))
        edges.add(frozenset((5 + i, 5 + (i + 2) % 5)))
        edges.add(frozenset((i, 5 + i)))
    adj = {v: set() for v in range(10)}
    for edge in edges:
        a, b = tuple(edge)
        adj[a].add(b)
        adj[b].add(a)
    assert len(edges) == 15
    for u, v in itertools.combinations(range(10), 2):
        common = len(adj[u] & adj[v])
        assert common == 0 if v in adj[u] else common <= 1  # no triangle, no 4-cycle
    # Upper bound: with no 3- or 4-cycle, the paths of length 2 (sum of C(d, 2)) number at most the non-adjacent
    # pairs (45 - e). For e >= 16 the least sum of C(d, 2) over 10 degrees summing to 2e already exceeds 45 - e.
    for e in range(16, 46):
        q, r = divmod(2 * e, 10)
        min_cherries = (10 - r) * comb(q, 2) + r * comb(q + 1, 2)
        assert min_cherries > 45 - e
    return "15"


def row_24380():
    """n in 1..500 with (sin t + i cos t)^n = sin(2nt) + i cos(2nt) for all t (none), and with sin(nt) (125)."""
    rng = random.Random(SEED)
    ts = [rng.uniform(-10, 10) for _ in range(5)]
    good = [
        n
        for n in range(1, 501)
        if all(abs((np.sin(t) + 1j * np.cos(t)) ** n - (np.sin(2 * n * t) + 1j * np.cos(2 * n * t))) < 1e-8 for t in ts)
    ]
    assert good == []
    # The familiar right-hand side sin(nt) + i cos(nt) holds for n = 1 mod 4: 125 values.
    classic = [
        n
        for n in range(1, 501)
        if all(abs((np.sin(t) + 1j * np.cos(t)) ** n - (np.sin(n * t) + 1j * np.cos(n * t))) < 1e-6 for t in ts)
    ]
    assert len(classic) == 125
    return "0"


def row_24591():
    """Candies left after Vasya's and Petya's eating rules, by simulation."""
    row = list(range(1, 1001))
    vasya = set(row[8::7])  # the 9th, then every 7th to the right
    row = [c for c in row if c not in vasya]
    petya = set(row[6::9])  # the 7th of the remaining, then every 9th
    row = [c for c in row if c not in petya]
    assert len(vasya) == 142 and len(petya) == 95
    assert len(row) == 763
    return "763"


def row_25529():
    """Most uncovered sections of a 100 m corridor under 20 strips totalling 1000 m: a construction and a bound."""
    big_len, small_len = Fraction(181, 2), Fraction(1, 2)
    strips = []
    gap = Fraction(5, 11)
    pos = Fraction(0)
    for _ in range(9):
        pos += gap
        strips.append((pos, pos + small_len))
        pos += small_len
    pos += gap
    strips += [(pos, pos + big_len)] * 11
    pos += big_len + gap
    assert pos == 100 and len(strips) == 20
    assert sum(b - a for a, b in strips) == 1000
    assert all(0 <= a < b <= 100 and b - a <= 100 for a, b in strips)
    merged = []
    for a, b in sorted(strips):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    edges = [Fraction(0)] + [v for ab in merged for v in ab] + [Fraction(100)]
    gaps = sum(1 for k in range(0, len(edges), 2) if edges[k + 1] > edges[k])
    assert gaps == 11
    # Upper bound: with c covered blocks and at least one gap, the total is below 100 times the largest number of
    # strips in a block; 1000 needs a block of at least 11 strips, so c <= 10 and gaps <= c + 1 = 11.
    best = 0
    for c in range(1, 21):
        if 100 * (20 - (c - 1)) > 1000:
            best = max(best, c + 1)
    assert best == 11
    return "11"


def row_26719():
    """Tower height with D 30 degrees north of east (the text) and on the bearing N30E, solved with sympy."""
    h = sp.symbols("h", positive=True)

    def height(theta_deg):
        th = sp.rad(theta_deg)  # direction of CD measured from east toward north
        ax, ay = -h, 0  # A due west of C at distance h (elevation 45 degrees)
        dx, dy = 30 * sp.cos(th), 30 * sp.sin(th)
        ad2 = (dx - ax) ** 2 + (dy - ay) ** 2
        sols = sp.solve(sp.Eq(ad2, (h / sp.tan(sp.rad(30))) ** 2), h)
        assert len(sols) == 1
        return sp.nsimplify(sp.simplify(sols[0]))

    assert sp.simplify(height(30) - 15 * (sp.sqrt(3) + sp.sqrt(11)) / 2) == 0
    assert sp.simplify(height(60) - 30) == 0
    return "15*(sqrt(3)+sqrt(11))/2; 30"


def row_26738():
    """Probability of at least one 2 in three tosses of an eight-sided die, given first + second = third."""
    cond = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9) if a + b == c]
    assert Fraction(sum(1 for t in cond if 2 in t), len(cond)) == Fraction(3, 7)
    return "3/7"


def row_27453():
    """Smallest c as written (sum over i <= j: c = 2) and in IMO 1999 (sum over i < j: c = 1/8)."""
    for n in (2, 3, 4):
        xs = sp.symbols(f"x1:{n + 1}", nonnegative=True)
        lhs_le = sum(xs[i] * xs[j] * (xs[i] ** 2 + xs[j] ** 2) for i in range(n) for j in range(i, n))
        diff = sp.Poly(sp.expand(2 * sum(xs) ** 4 - lhs_le), *xs)
        assert all(cf >= 0 for cf in diff.coeffs())  # 2 * (sum)^4 - LHS has nonnegative coefficients
        assert lhs_le.subs({xs[0]: 1, **{v: 0 for v in xs[1:]}}) == 2  # equality with one nonzero variable
    for n in (2, 3, 4, 5):
        rng = np.random.default_rng(n)
        pts = rng.dirichlet(np.full(n, 0.5), size=200_000)
        pts = np.vstack([pts, rng.dirichlet(np.ones(n), size=100_000)])
        lhs = np.zeros(len(pts))
        for i in range(n):
            for j in range(i + 1, n):
                lhs += pts[:, i] * pts[:, j] * (pts[:, i] ** 2 + pts[:, j] ** 2)
        assert lhs.max() <= 1 / 8 + 1e-12 and lhs.max() > 1 / 8 - 1e-3
    half = Fraction(1, 2)
    assert half * half * (half**2 + half**2) == Fraction(1, 8)
    return "2; 1/8"


def row_29412():
    """Probability that A wins the parity game, reading ab <= xy as two-digit numbers, by simulating the play."""
    rng = random.Random(SEED)
    wins = 0
    for xd in range(1, 7):
        for yd in range(1, 7):
            if xd % 2 == yd % 2:
                wins += 1
                continue
            numbers = [10 * a + b for a in range(1, 7) for b in range(1, 7) if 10 * a + b <= 10 * xd + yd]
            finals = set()
            for _ in range(30):
                cur = numbers[:]
                while len(cur) > 1:
                    i, j = rng.sample(range(len(cur)), 2)
                    v = abs(cur[i] - cur[j])
                    cur = [c for k, c in enumerate(cur) if k not in (i, j)] + [v]
                finals.add(cur[0] % 2)
            assert len(finals) == 1  # the outcome does not depend on the play
            if finals.pop() == xd % 2:
                wins += 1
    assert Fraction(wins, 36) == Fraction(5, 6)
    return "5/6"


def row_29704():
    """First hour at which both monsters rest, testing the midpoint of every unit interval."""

    def a_rests(t):
        return (t % 3) >= 2  # awake 2 h, rest 1 h

    def b_rests(t):
        return (t % 5) >= 3  # awake 3 h, rest 2 h

    first = next(k for k in range(100) if a_rests(Fraction(2 * k + 1, 2)) and b_rests(Fraction(2 * k + 1, 2)))
    assert first == 8
    return "8"


def row_30997():
    """Sum of f(k/2020) for k = 1..4040, at 60 digits with mpmath."""
    mpmath.mp.dps = 60

    def f(m, n):
        v = mpmath.power(3, mpmath.mpf(m) / n)
        return v / (v + 3)

    total = mpmath.fsum(f(k, 2020) for k in range(1, 4041))
    assert abs(total - mpmath.mpf(8081) / 4) < mpmath.mpf(10) ** -45
    return "8081/4"


def row_32984():
    """Last page read under the mathematician's reading rule, by simulation."""
    unread = list(range(2, 401))
    order = []
    while unread:
        m = max(unread)
        order += [p for p in unread if gcd(p, m) > 1]  # already in the usual (ascending) order
        unread = [p for p in unread if gcd(p, m) == 1]
    assert order[:3] == [2, 4, 5] and len(order) == 399
    assert order[-1] == 37
    return "37"


def row_49319():
    """Times when the true clock and the half-speed clock show equal angles, over the day (33) and the afternoon (17)."""

    def fold(u):
        u = u % 360
        return 360 - u if u > 180 else u

    def angle_true(t):  # t minutes after noon
        return fold(Fraction(11, 2) * t)

    def angle_slow(t):
        return fold(Fraction(11, 4) * t)

    def equal_times(lo, hi):
        # Breakpoints of both folded functions: 11/2 * t or 11/4 * t in 180 * Z.
        pts = {Fraction(lo), Fraction(hi)}
        for k in range(-200, 201):
            for rate in (Fraction(11, 2), Fraction(11, 4)):
                tk = 180 * k / rate
                if lo <= tk <= hi:
                    pts.add(tk)
        pts = sorted(pts)
        roots = set()
        for a, b in itertools.pairwise(pts):
            # On (a, b) both angles are linear; fit the piece from two interior points.
            q1, q2 = a + (b - a) / 4, a + 3 * (b - a) / 4
            f1 = angle_true(q1) - angle_slow(q1)
            f2 = angle_true(q2) - angle_slow(q2)
            slope = (f2 - f1) / (q2 - q1)
            assert slope != 0
            root = q1 - f1 / slope
            if a <= root <= b:
                roots.add(root)
            if angle_true(a) == angle_slow(a):
                roots.add(a)
            if angle_true(b) == angle_slow(b):
                roots.add(b)
        return roots

    whole_day = equal_times(-720, 720)  # midnight to midnight
    afternoon = equal_times(0, 720)  # noon to midnight
    assert all(angle_true(t) == angle_slow(t) for t in whole_day)
    assert len(whole_day) == 33 and len(afternoon) == 17
    return "33; 17"


def rollout_row_2726():
    """T(r) = 20 + 10r + 10r^2 + ... with T(b)T(-b) = 5040 gives 1048/3; 504 needs 20 + 20r + 20r^2 + ...."""
    r, b = sp.symbols("r b", real=True)
    as_written = 20 + 10 * r / (1 - r)
    roots = sp.solve(sp.Eq(as_written.subs(r, b) * as_written.subs(r, -b), 5040), b)
    sums = {sp.simplify(as_written.subs(r, root) + as_written.subs(r, -root)) for root in roots if abs(root) < 1}
    assert sums == {sp.Rational(1048, 3)}
    geometric = 20 / (1 - r)
    roots = sp.solve(sp.Eq(geometric.subs(r, b) * geometric.subs(r, -b), 5040), b)
    assert {sp.simplify(geometric.subs(r, root) + geometric.subs(r, -root)) for root in roots} == {504}
    return "1048/3"


def rollout_row_10162():
    """AB = 51 and the other edges 10, 20, 25, 34, 45: only CD = 20 passes the face inequalities and Cayley-Menger."""
    names = ("AC", "AD", "BC", "BD", "CD")
    faces = (("AB", "AC", "BC"), ("AB", "AD", "BD"), ("AC", "AD", "CD"), ("BC", "BD", "CD"))
    found = set()
    for lengths in itertools.permutations((10, 20, 25, 34, 45)):
        edge = dict(zip(names, lengths, strict=True), AB=51)
        if any(2 * max(edge[name] for name in face) >= sum(edge[name] for name in face) for face in faces):
            continue
        sq = {name: length * length for name, length in edge.items()}
        cayley_menger = sp.Matrix(
            [
                [0, 1, 1, 1, 1],
                [1, 0, sq["AB"], sq["AC"], sq["AD"]],
                [1, sq["AB"], 0, sq["BC"], sq["BD"]],
                [1, sq["AC"], sq["BC"], 0, sq["CD"]],
                [1, sq["AD"], sq["BD"], sq["CD"], 0],
            ]
        ).det()
        if cayley_menger > 0:  # 288 V^2 > 0: a nondegenerate tetrahedron
            found.add(edge["CD"])
    assert found == {20}
    return "20"


def rollout_row_21054():
    """The hyperbola y^2/16 - x^2/9 = 1 has asymptotes of slope 4/3 and -4/3."""
    m = sp.symbols("m")
    assert set(sp.solve(sp.Eq(m**2 / 16 - sp.Rational(1, 9), 0), m)) == {sp.Rational(4, 3), sp.Rational(-4, 3)}
    return "4/3; -4/3"


def rollout_row_28800():
    """15 dishes, one dish or two in order per person: 225 choices if the two differ, 240 if they may repeat."""
    pairs = list(itertools.product(range(15), repeat=2))
    different = 15 + sum(1 for first, second in pairs if first != second)
    repeated = 15 + len(pairs)
    assert (different**2, repeated**2) == (50625, 57600)
    return "50625 (two different dishes); 57600 (a dish may repeat)"


CHECKS = [
    row_237,
    row_1152,
    row_2161,
    row_3001,
    row_3598,
    row_4491,
    row_4510,
    row_13889,
    row_14456,
    row_14681,
    row_14865,
    row_16590,
    row_17022,
    row_17764,
    row_18220,
    row_20074,
    row_20195,
    row_20371,
    row_23101,
    row_24380,
    row_24591,
    row_25529,
    row_26719,
    row_26738,
    row_27453,
    row_29412,
    row_29704,
    row_30997,
    row_32984,
    row_49319,
]


ROLLOUT_CHECKS = [rollout_row_2726, rollout_row_10162, rollout_row_21054, rollout_row_28800]


def main():
    for check in CHECKS:
        print(f"row {check.__name__.removeprefix('row_')}: {check()}")
    print(f"all {len(CHECKS)} checks passed")
    for check in ROLLOUT_CHECKS:
        print(f"rollout row {check.__name__.removeprefix('rollout_row_')}: {check()}")
    print(f"all {len(ROLLOUT_CHECKS)} rollout-row checks passed")


if __name__ == "__main__":
    main()
