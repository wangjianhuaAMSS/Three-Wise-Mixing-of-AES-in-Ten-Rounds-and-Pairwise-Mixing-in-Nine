"""Check the final arithmetic for the proposed ten-round three-point result.

Run from this directory:

    python3 -B -I verify_combined.py

All verification uses exact rational/integer arithmetic; the floating-point
output is approximate display only.  The input is the last 646-line record
ten-verified.txt, whose `sum` rows are upper endpoints in units 10^-15 * 2^-128.
"""
from fractions import Fraction as F
from pathlib import Path

N = 2**128
rec = Path(__file__).with_name("ten-verified.txt").read_text().splitlines()

pure_rows = {}
seen_final = False
for line in rec:
    if line.startswith("sum "):
        tag = line.split()[1]
        rows = [int(x) for x in line.split()[2:]]
        # units 10^-15 * delta: [d, e, t, pure, pure+pairs]
        pure_rows[tag] = F(rows[3], 10**15)
    if line.startswith("PASS eta3(10) < 0.790088"):
        seen_final = True
assert seen_final and set(pure_rows) == set("0a 0b 0c 1a 1b 1c 2 3".split())

eta = max(pure_rows.values())
assert eta == F(790087606693298, 10**15)

# Corollary 1 of the T12 manuscript: the three marginals together cost at
# most lambda_N * eps_2(10).  Monotonicity for pairs gives
# eps_2(10) <= eps_2(9) < 2^-133.  Hence
#   lambda_N * eps_2(10) < 3*(N-2)/(N-4) * 2^-133.
# The coefficient lambda_N is slightly greater than 3.
lam = F(3 * (N - 2), N - 4)
# Work in units of delta: 2^128 * (lam * 2^-133) = lam / 32.
marginal_delta = lam * F(1, 32)
total = eta + marginal_delta
assert total < 1
# total < 0.883838 < 2^-0.178
assert total < F("0.883838") and total > F("0.883837")
assert marginal_delta < F("0.0937501")
# Strict exponent comparison: 0.883838^1000 * 2^178 < 1.
assert F("0.883838") ** 1000 * 2**178 < 1

print("max pure endpoint (approximate display)", float(eta), "x delta")
print("marginal endpoint (approximate display)", float(marginal_delta), "x delta")
print("combined (approximate display)", float(total), "x delta")
print("PASS exact rational checks: supplied pure estimates imply eps_3(10) < 0.883838 x 2^-128 < 2^-128.178")
print("PASS marginals use only eps_2(9) < 2^-133 from T12")
