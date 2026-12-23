"""Independent finite checks for the ten-round partial cuts and dual-MDS minors."""
from collections import Counter
from itertools import combinations, permutations, product


def mul(a, b):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a = (a << 1) ^ (0x11b if a >= 128 else 0)
    return out


M = [[mul(i, j) for j in range(256)] for i in range(256)]
inv = [0] + [row.index(1) for row in M[1:]]


def rank(rows):
    basis = {}
    for raw in rows:
        x = list(raw)
        for j in range(len(x)):
            if not x[j]:
                continue
            if j not in basis:
                basis[j] = [M[inv[x[j]]][a] for a in x]
                break
            x = [a ^ M[x[j]][b] for a, b in zip(x, basis[j])]
    return len(basis)


def check_patterns():
    patterns = Counter()
    count = 0
    for f in product(range(5), repeat=4):
        z = f.count(4)
        l = 4 - z - f.count(0)
        if z + max(f.count(j) for j in (1, 2, 3)) > 2 or 2 * z + l < 4:
            continue
        patterns[z, l] += 1
        if (z, l) == (1, 3):
            assert set(f) == {1, 2, 3, 4}

        # Recover any TWO input columns in a chosen half by imposing
        # the linear conditions on the outputs. Use the same half on
        # all four lanes. This is an independent version of the rank test.
        def good(half, lane):
            rows = []
            for i, d in enumerate(f):
                a = [(2, 3, 1, 1)[(i + j - 2 * lane) % 4] for j in half]
                h = [0, 0]
                if d in (1, 4):
                    rows.append(a + h)
                if d in (2, 4):
                    rows.append(h + a)
                if d == 3:
                    rows.append(a + a)
            return rank(rows) == 4

        assert any(all(good(half, lane) and
                       good([j for j in range(4) if j not in half], lane)
                       for lane in range(4)) for half in combinations(range(4), 2))
        count += 1
    assert patterns == {(0, 4): 54, (1, 2): 72, (1, 3): 24, (2, 0): 6}
    print('PASS exact rare patterns and injective partitions', count, sorted(patterns.items()))
    a = (2, 3, 1, 1)
    b = (14, 11, 13, 9)
    # Circulant MC and its inverse. All row/column permutations are
    # immaterial for the all-minors test.
    for i in range(4):
        val = 0
        for j in range(4):
            val ^= M[a[j]][b[(i - j) % 4]]
        assert val == int(i == 0)
    for I, J in product(combinations(range(4), 3), repeat=2):
        assert rank([[inv[b[(j - i) % 4]] for j in J] for i in I]) == 3
    print('PASS 16 nonsingular 3x3 minors of the entrywise reciprocal of inverse MC')


def check_middle():
    # Check the MDS property and the assertions with 2 fixed zeros.
    n = m = 0
    for a in ((2, 3, 1, 1), (14, 11, 13, 9)):
        rows = [[int(i == j) for j in range(4)] for i in range(4)]
        rows += [[a[(j - i) % 4] for j in range(4)] for i in range(4)]
        for I in combinations(range(8), 4):
            assert rank([rows[i] for i in I]) == 4

        def axis(i, d):
            x = rows[i]
            y = [0] * 4
            return [None, x + y, y + x, x + x][d]

        def both(i):
            return [axis(i, 1), axis(i, 2)]

        for known in combinations(range(8), 2):
            fixed = both(known[0]) + both(known[1])
            rem = [i for i in range(8) if i not in known]
            for i, j in combinations(rem, 2):
                for b, c in permutations((1, 2, 3), 2):
                    r = fixed + [axis(i, b), axis(j, c)]
                    assert rank(r) == 6
                    for k in rem:
                        if k in (i, j):
                            continue
                        assert rank(r + both(k)) == 8
                        n += 1
                    # Three zeros in one direction, one further index
                    # in it determines this direction everywhere.
                    t = fixed + [axis(i, b), axis(j, b)]
                    assert rank(t) == 6 and rank(t + [axis(k, b) for k in rem]) == 6
        for known in range(8):
            rem = [k for k in range(8) if k != known]
            for i, j in combinations(rem, 2):
                for k, l in combinations([x for x in rem if x not in (i, j)], 2):
                    for b, c in permutations((1, 2, 3), 2):
                        assert rank(both(known) + both(i) + both(j) +
                                    [axis(k, b), axis(l, c)]) == 8
                        m += 1
    degrees = Counter()
    for word in product((1, 2, 3), repeat=4):
        if max(word.count(i) for i in (1, 2, 3)) > 2:
            continue
        d = sum(a != b for a, b in combinations(word, 2))
        degrees[d] += 1
    assert degrees == {4: 18, 5: 36}
    print('PASS distinct-axis recovery, two zeros and one zero', n, m)
    print('PASS admissible pairs for four axis positions', sorted(degrees.items()))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    check_patterns()
    check_middle()
