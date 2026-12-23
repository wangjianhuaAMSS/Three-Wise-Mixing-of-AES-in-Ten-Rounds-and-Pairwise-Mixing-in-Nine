"""Independent short check of the paper's numerical comparisons.

The pair calculation starts from 420 lengths in code/P8/propagation/bounds.json.
Verify their derivation separately with code/P8/verify.py --full.
The triple comparison uses the ten-round endpoints in code/T12/ten/ten-verified.txt.
Run with assertions enabled.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import ceil, comb, isqrt
from pathlib import Path
import json

if not __debug__:
    raise RuntimeError("Run with assertions enabled, without -O or -OO")

DATA = Path(__file__).resolve().parent / "data"
Q, N = 2**32, 2**128


def root(x):
    """Strict upper bound on a square root, at grid size 10^-48."""
    x = F(x)
    scale = 10**48
    n = isqrt(x.numerator * scale**2 // x.denominator)
    r = F(n + 1, scale)
    assert 0 <= x < r**2
    return r


def signed_example():
    """Check the example on the three-bit space with XOR addition."""
    def zero_marginals(entries):
        totals = {}
        for (a, b), weight in entries.items():
            for key in enumerate((a, b, a ^ b)):
                totals[key] = totals.get(key, 0) + weight
        return not any(totals.values())

    for u, v, w in permutations(range(1, 8), 3):
        psi = {(u, v): 1, (v, w): 1, (w, u): 1,
               (v, u): -1, (w, v): -1, (u, w): -1}
        assert zero_marginals(psi)
    print("PASS vanishing marginals of the introduction example for 210 choices of three-bit values")


def mixcolumns_minors():
    """Check the 69 nonempty square minors directly in the AES field."""
    def multiply(a, b):
        v = 0
        for _ in range(8):
            if b & 1:
                v ^= a
            b >>= 1
            a = (a << 1) ^ (0x11b if a & 0x80 else 0)
        return v

    row = (2, 3, 1, 1)
    count = 0
    for k in range(1, 5):
        for rows in combinations(range(4), k):
            for columns in combinations(range(4), k):
                det = 0
                for perm in permutations(columns):
                    term = 1
                    for i, j in zip(rows, perm):
                        term = multiply(term, row[(j-i) % 4])
                    det ^= term  # In characteristic two, signs coincide.
                assert det
                count += 1
    assert count == 69
    print("PASS all 69 nonempty MixColumns minors over the AES field")


def pair_rows():
    """Check the displayed table from the path lengths in units of delta."""
    paper = DATA.parents[1]
    p8_dir = paper / "P8"
    if not p8_dir.is_dir():
        p8_dir = paper / "code" / "P8"
    cells = json.loads((p8_dir / "propagation" / "bounds.json").read_text())
    labels = [(i,t) for i,t in product(range(5),range(1,5)) if i <= t]
    lines = (DATA / "pair_inputs.txt").read_text(encoding="ascii").splitlines()
    assert lines[0].split() == "w n R0 H0 B1 Y s".split()
    out = {}
    for line in lines[1:]:
        w, n, *values = line.split()
        rows = cells.pop(w+","+n)
        assert len(rows) == 3 and all(len(row) == 14 for row in rows)
        assert all(F(x) >= 0 for row in rows for x in row)
        x = {key:sum(map(F,col)) for key,col in zip(labels, zip(*rows))}
        R = sum(root(sum(x[i,t]**2 for i in range(t+1))) for t in (1,2,3))
        H = sum(x[0,t] for t in (1,2,3))
        B = x[1,4]
        Y = root(sum(x[i,4]**2 for i in (2,3,4)))
        grid = 10**(4 if int(w) <= 2 else 2*int(w))
        display = [F(ceil(y*grid),grid) for y in (R,H,B,Y)]
        assert len(values) == 5 and list(map(F, values[:4])) == display
        key = int(w),int(n)
        assert key not in out
        out[key] = tuple(map(F, values))
    assert not cells and set(out) == ({(1,n) for n in range(1,5)} |
                         {(w,n) for w in (2,3,4) for n in (0,1)})
    return out


def pair():
    """Independently test the terminal quadratics and average the P8 rows."""
    general = list(map(F, "52 21 .58 .008".split()))
    thin = list(map(F, "52 18 .52 .008".split()))
    probs = [F(comb(4,j)*255**j,Q-1) for j in range(1,5)]
    assert sum(probs) == 1
    beta = [1/F(z)-1 for z in ".0004 .009 .17 1".split()]
    theta = [1/F(z)-1 for z in ".0018 .038 .50 1".split()]
    p, r = (sum(a*b for a,b in zip(probs,v)) for v in (beta,theta))
    assert 0 < r < 1
    alpha = 1/(1-r)
    assert all(y >= alpha*(3+9*r)*z >= 0 for y,z in zip(beta,theta))

    # Use the uncollected form of the reciprocal-weight estimate.
    def test_norm(m):
        d = 3*m/4
        v = (1-m*m) + 4*(m-d)**2 + 4*p*(1+d)**2
        higher = 3*r*(1-m*m) + r*r*(57+3*m*m+36*m) + 256*r**3*(1+r)
        return v + alpha*higher

    for (w,n),(R,H,B,Y,s) in pair_rows().items():
        assert s > R+H and 0 < s < general[w-1]
        if n == 1:
            assert s < thin[w-1]
        def margin(m):
            return (s-R-H*m)**2 - (B*B+Y*Y/alpha)*test_norm(m)
        # On each interval the Bernstein coefficients are p(0),
        # 2 p(1/2)-(p(0)+p(1))/2 and p(1) in local coordinates.
        grid = 256
        y = [margin(F(i,2*grid)) for i in range(2*grid+1)]
        assert min(y) > 0
        assert all(4*y[i+1] > y[i]+y[i+2] for i in range(0,2*grid,2))
        a0,a1,a2 = y[0],4*y[grid]-y[-1]-3*y[0],2*(y[-1]+y[0]-2*y[grid])
        m = min(F(1),max(F(0),-a1/(2*a2))) if a2 > 0 else F(0)
        assert min(margin(m), y[0], y[-1]) > (F(".08407") if (w,n)==(1,4) else 0)
    print("PASS 420 lengths, ten terminal rows and 256 intervals per quadratic")

    def envelope(u, m):
        a, b, c, d = u
        first = c - d
        second = b - 2*c + d
        assert first >= 0 and second >= 0
        for z in range(4):
            assert u[3-z] <= d + first*z + second*comb(z, 2)
        b1 = F(130, 128**2)
        b2 = F(134, 128**3)
        return d + first * 4 * b1**m + second * 6 * b2**m

    assert envelope(general, 1) > F(1, 32)
    one = envelope(thin, 1)
    many = max(envelope(general, m) for m in (2, 3, 4))
    assert one == F(2015569, 65536000) < F(".031")
    assert many == F(111937605743, 13743895347200) < F(".009")
    assert max(F(".031"), F(".009")) < F(1, 32)
    print("PASS one active column", one, "< 0.031")
    print("PASS two or more active columns", many, "< 0.009")
    print("PASS epsilon_2(9) < 2^-133")
    return F(1, 32)


def triple_rows():
    """Compare the supplied record with the eight printed upper-endpoint rows."""
    paper = DATA.parents[1]
    record = (paper / "T12/ten/ten-verified.txt").read_text().splitlines()
    rows = {}
    for line in record:
        if not line.startswith("sum "):
            continue
        group, *values = line.split()[1:]
        assert group not in rows and len(values) == 5
        d, e, t, total, _ = map(lambda x: F(int(x), 10**15), values)
        assert total <= d + e + t <= total + F(2, 10**15)
        rows[group] = tuple(F(ceil(x*10**8), 10**8) for x in (d,e,t,total))
    expected = "0a 0b 0c 1a 1b 1c 2 3".split()
    assert list(rows) == expected
    lines = (DATA / "triple_inputs.txt").read_text().splitlines()
    assert lines[0].split() == "group d e t total".split()
    assert len(lines) == 9
    for line, group in zip(lines[1:], expected):
        key, *values = line.split()
        assert key == group and tuple(map(F, values)) == rows[group]
    return rows


def triple(pair_coefficient):
    """Check the final numerical implication, conditional on the supplied bounds."""
    rows = triple_rows()
    print("PASS all eight supplied ten-round rows and their upward-rounded endpoints")
    factor = F(3*(N-2), N-4)
    marginal = factor * pair_coefficient
    assert marginal > F(3,32) and marginal < F(".0937501")
    maximum = max(row[3] for row in rows.values())
    assert maximum == F(".79008761") < F(".790088")
    assert maximum + marginal < F(".883838") < 1
    # Separately rounded component sums still meet the manuscript threshold.
    assert all(sum(row[:3]) + marginal < F(".883838") for row in rows.values())
    assert F(".883838")**1000 * 2**178 < 1
    print("PASS exact marginal coefficient and final addition for the proposed ten-round result")
    print("PASS supplied estimates imply epsilon_3(10) < 0.883838 x 2^-128 < 2^-128.178")
    print("SCOPE these checks do not certify the ten-round analytic propagation reductions")


if __name__ == "__main__":
    signed_example()
    mixcolumns_minors()
    triple(pair())
