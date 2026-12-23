"""Reproduce the worked example and integer quadratic minorants in Appendix B.5.
No imports from the other verification programs. Only the 420 lengths are inputs.
"""
from fractions import Fraction as F
from math import comb, ceil, floor, isqrt
from pathlib import Path
import json

here = Path(__file__).resolve().parent

TERMINAL_ROWS = (
    (1, 1, '0.5937', '0.3219', '20.7374', '8.2816', '28.35'),
    (1, 2, '0.4571', '0.2684', '24.7171', '12.3689', '34.74'),
    (1, 3, '0.3501', '0.2201', '30.3941', '16.4654', '43.16'),
    (1, 4, '1.0476', '0.5394', '35.6339', '20.3171', '51.96'),
    (2, 0, '0.0868', '0.0863', '10.1926', '2.0207', '12.99'),
    (2, 1, '0.0331', '0.0320', '7.8256', '1.8218', '10'),
    (3, 0, '0.001321', '0.001314', '0.271410', '0.025567', '0.340'),
    (3, 1, '0.001150', '0.001143', '0.239544', '0.024478', '0.300'),
    (4, 0, '0.00001607', '0.00001594', '0.00308179', '0.00038209', '0.00387'),
    (4, 1, '0.00001569', '0.00001555', '0.00295850', '0.00038117', '0.00372'),
)

EXPECTED_EXAMPLE = [
    [0, 1, 1, 1, 1, 3],
    [1, 1, 1, 1, 1, 3],
    [0, 2, 5, 1976, 8, 1989],
    [1, 2, 2, 235, 4, 241],
    [2, 2, 1, 6, 1, 8],
    [0, 3, 2843, 528701, 5801, 537345],
    [1, 3, 1000, 882825, 11475, 895300],
    [2, 3, 124, 42384, 10033, 52541],
    [3, 3, 174, 1672, 2400, 4246],
    [0, 4, 2838, 526765, 5794, 535397],
    [1, 4, 718299, 33054587, 1860963, 35633849],
    [2, 4, 573193, 11877604, 6987153, 19437950],
    [3, 4, 49944, 1587327, 4214608, 5851879],
    [4, 4, 4032, 252583, 583438, 840053],
]

EXPECTED_SIGNS = [
    [1, 1, 4, 647908, -2803286, 3035863, 9427300620],
    [1, 2, 4, 954753, -4200552, 4645043, 94837852812],
    [1, 3, 4, 1444340, -6467985, 7261542, 117712328895],
    [1, 4, 4, 2156217, -9388559, 10223854, 34351104791],
    [2, 0, 4, 134240, -591617, 658411, 3529695871],
    [2, 1, 4, 78384, -346720, 393548, 3176707328],
    [3, 0, 6, 9292, -40099, 45338, 77192983],
    [3, 1, 6, 7074, -31272, 35370, 22891536],
    [4, 0, 10, 11760, -52100, 58824, 52670960],
    [4, 1, 10, 11026, -48090, 54276, 81140604],
]


def norm_ceiling(values, scale):
    z = sum(x * x for x in values) * scale**2
    n = isqrt(floor(z))
    if n * n < z:
        n += 1
    assert (n == 0 and z == 0) or (n - 1)**2 < z <= n**2
    return F(n, scale)


def run():
    entries = json.loads((here.parent / 'propagation' / 'bounds.json').read_text())
    assert len(TERMINAL_ROWS) == 10 and len(entries) == 10
    signs = []
    o = list(map(F, '0.0004 0.009 0.17 1'.split()))
    u = list(map(F, '0.0018 0.038 0.50 1'.split()))

    def avg_inv(z):
        return sum(F(comb(4, j) * 255**j, 2**32 - 1) / v for j, v in enumerate(z, 1)) - 1

    p, r = avg_inv(o), avg_inv(u)
    assert 0 < r < 1
    for x, y in zip(o, u):
        assert (1 / x - 1) * (1 - r) >= (3 + 9 * r) * (1 / y - 1)

    # Bound V+aT at 0,1,2 by the same formal polynomial. The point 2
    # serves only for interpolation of coefficients, never as a sign mean.
    def V(m):
        d = 3 * m / 4
        return (1 - m * m + 4 * (m - d)**2 + 4 * p * (1 + d)**2
                + (3 * r * (1 - m * m) + r * r * (57 + 3 * m * m + 36 * m) + 256 * r**3 * (1 + r)) / (1 - r))

    types = [(i, t) for i in range(5) for t in range(1, 5) if t >= i]
    order = sorted(types, key=lambda z: z[::-1])
    for w, n, *fields in TERMINAL_ROWS:
        R, H, B, Y, s = map(F, fields)
        rows = entries.pop(f'{w},{n}')
        assert len(rows) == 3 and all(len(v) == 14 for v in rows)
        x = {k: [F(row[z]) for row in rows] for z, k in enumerate(types)}
        assert min(min(a) for a in x.values()) >= 0
        v = {key: sum(z) for key, z in x.items()}

        def check(z):
            assert sum(norm_ceiling((z[i, t] for i in range(t + 1)), 10**24) for t in (1, 2, 3)) <= R
            assert sum(z[0, t] for t in (1, 2, 3)) <= H
            assert z[1, 4] <= B and sum(z[i, 4]**2 for i in (2, 3, 4)) <= Y**2

        check(v)
        if (w, n) == (1, 4):
            shown = {k: [ceil(a * 10**6) for a in x[k]] for k in order}
            vals = {k: sum(row) for k, row in shown.items()}
            example = [[i, t, *shown[i, t], vals[i, t]] for i, t in order]
            assert [sum(vals[i, t]**2 for i in range(t + 1)) for t in [1, 2, 3]] == [18, 4014266, 1093080324222]
            assert sum(vals[i, 4]**2 for i in (2, 3, 4)) == 412784077075950
            check({k: F(z, 10**6) for k, z in vals.items()})
        assert s > R + H
        e = {1: 4, 2: 4, 3: 6, 4: 10}[w]

        def poly(m):
            return 10**e * ((s - R - H * m)**2 - (B**2 + (1 - r) * Y**2) * V(m))

        a, b, c = [poly(F(i)) for i in range(3)]
        C = (c - 2 * b + a) / 2
        A, D, C = map(floor, (a, b - a - C, C))
        det = 4 * A * C - D**2
        assert C > 0 and det > 0
        signs.append([w, n, e, A, D, C, det])
        print(w, n, 'power', e, 'coefficients', A, D, C, '4AC-B^2', det)
    assert not entries
    assert example == EXPECTED_EXAMPLE
    assert signs == EXPECTED_SIGNS
    print('PASS all 420 lengths, 42 rounded entries, 10 rows and all integer inequalities.')
    return example, signs


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    run()
