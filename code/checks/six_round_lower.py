"""Self-contained verification of the six-round pairwise lower bound (Theorem 3).

Builds the AES field GF(2^8), MixColumns matrix, and FIPS 197 S-box from scratch,
and verifies in exact rational arithmetic that epsilon_3(6) >= epsilon_2(6) > 2^-83.
Run with assertions enabled: python3 -B -I code/checks/six_round_lower.py
"""
from fractions import Fraction as F
from itertools import combinations
from math import log2
import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled, without -O or -OO.")

Q = 2**32


def build_aes_tables():
    """Construct GF(2^8) multiplication, inversion, trace, and FIPS 197 S-box."""
    mt = np.zeros((256, 256), dtype=np.int64)
    for a in range(256):
        for b in range(256):
            x, y, res = a, b, 0
            for _ in range(8):
                if y & 1:
                    res ^= x
                y >>= 1
                x = (x << 1) ^ (0x11B if x & 0x80 else 0)
            mt[a, b] = res

    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if mt[a, b] == 1:
                inv[a] = b
                break

    def rot(a, n):
        return ((a << n) & 255) | (a >> (8 - n))

    sbox = [
        inv[x] ^ rot(inv[x], 1) ^ rot(inv[x], 2) ^ rot(inv[x], 3) ^ rot(inv[x], 4) ^ 0x63
        for x in range(256)
    ]
    assert sbox[0] == 0x63 and sbox[0x53] == 0xED and len(set(sbox)) == 256

    # Trace table Tr: GF(2^8) -> {0, 1} and Walsh matrix W_{b,v} = (-1)^{Tr(bv)}.
    t = np.zeros(256, dtype=np.int64)
    cur = np.arange(256, dtype=np.int64)
    for _ in range(8):
        t ^= cur
        cur = mt[cur, cur]
    assert set(t.tolist()) == {0, 1}
    W = 1 - 2 * t[mt]
    assert np.array_equal(W @ W, 256 * np.eye(256, dtype=np.int64))

    # Difference count table C[a, b] = #{z : s(z) + s(z + a) = b} (rows = input a).
    C = np.zeros((256, 256), dtype=np.int64)
    for a in range(256):
        for z in range(256):
            C[a, sbox[z] ^ sbox[z ^ a]] += 1
    assert C[0, 0] == 256 and (C.sum(axis=0) == 256).all() and (C.sum(axis=1) == 256).all()
    assert C[1:].max() == 4 and C.min() == 0 and not (C % 2).any()

    V = C @ W
    assert abs(V[1:, 1:]).max() <= 32 and not (V % 8).any()
    return mt, inv, C, V


def verify_inverse_gram(mt, inv):
    """Certify ((S_2^{-1})^T S_2^{-1})_{a,a} < 256 and |((S_2^{-1})^T S_2^{-1})_{a,b}| < 6."""
    C_inv = [[0] * 255 for _ in range(255)]
    for a in range(1, 256):
        for z in range(256):
            b = inv[z] ^ inv[z ^ a]
            if b:
                C_inv[a - 1][b - 1] += 1
    assert all(
        C_inv[i - 1][j - 1] == C_inv[0][int(mt[i, j]) - 1]
        for i in range(1, 256)
        for j in range(1, 256)
    )

    def apply_mat(vec):
        return [sum(a * b for a, b in zip(row, vec)) for row in C_inv]

    v = [254] + [-1] * 254
    y = [F(1, 255)] * 255
    for j in range(9):
        assert sum(v) == 0
        y = [a + F(256 * b, 255 * 256**j) for a, b in zip(y, v)]
        if j < 8:
            v = [256 * a - b for a, b in zip(v, apply_mat(apply_mat(v)))]

    eta = F(68, 256)
    rem = 256 * eta**9 / (1 - eta)
    assert abs(y[0]) + rem < 256
    assert max(map(abs, y[1:])) + rem < 6
    print("PASS inverse byte Gram bounds: diagonal < 256 and off-diagonal < 6")
    B_sq = 255**3 * (256**4 + 254 * 6**4)
    assert B_sq == 71221921671060000 < 2**56
    return B_sq


def verify_six_round_gap(mt, inv, C, V, w=1):
    """Evaluate exact weight-1 and weight-2 Walsh sums and bound weight >= 3."""
    M = [[(2, 3, 1, 1)[(j - i) % 4] for j in range(4)] for i in range(4)]
    U = [[(14, 11, 13, 9)[(j - i) % 4] for j in range(4)] for i in range(4)]
    for i in range(4):
        for j in range(4):
            val = 0
            for k in range(4):
                val ^= int(mt[M[i][k], U[k][j]])
            assert val == int(i == j)
            assert U[i][j] > 0 and M[i][j] > 0

    def branch(i, k):
        j = (-i - k - w) % 4
        return M[j][i], M[k][j]

    T = [C[mt[M[i][0]][1:], 1:] // 2 for i in range(4)]
    G = [
        [V[np.ix_(mt[a][1:], mt[b][1:])] // 8 for k in range(4) for a, b in [branch(i, k)]]
        for i in range(4)
    ]
    assert all((r.sum(axis=1) == 128).all() for r in T)

    # Verify E_t[V_{at, v}^2] <= 350 for all nonzero s_0, a, v.
    for i in range(4):
        assert all((T[i] @ (a * a)).max() <= 700 for a in G[i])
        assert (G[i][0] ** 2).max() <= 16

    # Verify single-branch nontrivial Walsh energy Q * Pr[Z = Z'] - 1 < 2/15.
    assert (C[1:] ** 2).sum(axis=1).max() <= 520
    H = (C[1:] @ C[1:].T) // 2
    B_mat = np.prod([H[np.ix_(mt[k][1:] - 1, mt[k][1:] - 1)] for k in M[0]], axis=0)
    E_vec = ((C[1:, 1:] // 2 @ B_mat) * (C[1:, 1:] // 2)).sum(axis=1)
    energy = F(int(E_vec.max()), 2**42) - 1
    assert energy == F(17596928191, 2**37) < F(2, 15)
    print("PASS branch nontrivial Walsh energy =", energy, "< 2/15")

    # Exact sum over the 4 * 255 = 1,020 masks of byte weight 1.
    s1 = 0
    for k in range(4):
        P = np.prod([T[i] @ G[i][k] for i in range(4)], axis=0)
        s1 += int(P.sum())
    u1 = F(s1, 255 * 2**48)
    assert u1 == F(1235403361, 4486007441326080)
    print("PASS exact weight-1 Walsh sum u_1 =", u1)

    # Exact sum over the 6 * 255^2 = 390,150 masks of byte weight 2.
    s2 = 0
    for k, l in combinations(range(4), 2):
        y_kl = 0
        for a in range(255):
            z = np.prod([G[i][k].T @ (T[i][a, :, None] * G[i][l]) for i in range(4)], axis=0)
            y_kl += int(z.sum())
        s2 += y_kl
    u2 = F(s2, 255 * 2**68)
    assert u2 == F(-5798160341, 7526271582073497059328)
    print("PASS exact weight-2 Walsh sum u_2 =", u2)

    tail = F(2, 15) * F(350, 65536 * 8) ** 2
    assert tail == F(6125, 103079215104)
    gap = (u1 + u2 - tail) / Q
    g = F(9, 10 * 2**54)
    assert gap > g
    print("PASS zero-column probability excess > 0.9 x 2^-54 (scaled:", float(gap * 2**54), ")")
    return gap, g


def main():
    mt, inv, C, V = build_aes_tables()
    B_sq = verify_inverse_gram(mt, inv)
    gap, g = verify_six_round_gap(mt, inv, C, V, w=1)
    assert g**2 * 2**166 > B_sq
    assert gap**2 * 2**166 > B_sq
    print("PASS six-round lower bound: epsilon_3(6) >= epsilon_2(6) > g / B > 2^-83",
          f"(display exponent: {log2(float(gap**2 / B_sq)) / 2:.4f})")


if __name__ == "__main__":
    main()
