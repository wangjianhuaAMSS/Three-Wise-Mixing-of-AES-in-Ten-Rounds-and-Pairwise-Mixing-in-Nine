"""Compare the manuscript's printed numbers directly to the Python verifiers.

Run python3 -B -I code/checks/transcription.py with NumPy and assertions enabled.
This supplements verify.py and reuses the integer tables for the Gram sums.
"""
import io
import re
import sys
from contextlib import redirect_stdout
from fractions import Fraction as F
from math import ceil, isqrt
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
here = Path(__file__).resolve().parent
paper = here.parent
if not (paper / "sections").is_dir():
    paper = paper.parent
P = paper / "code" / "P8"
if not P.is_dir():
    P = paper / "P8"
sys.path[:0] = list(map(str, (here, P / "four", P / "terminal")))
import verify as manuscript
import hand, one, conv
assert Path(manuscript.__file__).resolve() == here / "verify.py"
appendix = (paper / "sections/propagation.tex").read_text()
pairs = (paper / "sections/pairs.tex").read_text()


def digits(text):
    return re.findall(r"[0-9]+(?:\.[0-9]+)?", text)


def signed_ints(text):
    return [int(x) for x in re.findall(r"-?[0-9]+", text.replace("$", ""))]


def upwards(value, printed):
    """Verify the decimal bound by strict rational comparison."""
    unit = 10**len(printed.partition('.')[2])
    assert value < F(printed) == F(ceil(unit * value), unit)


def front():
    with redirect_stdout(io.StringIO()):
        single, double = one.verify(), conv.verify()
    for j in (3, 4):
        cut = appendix.split("W_{" + str(j) + ",n}&<(")[1].split(")_n", 1)[0]
        bounds = digits(cut)
        assert len(bounds) == 4
        for n, shown in enumerate(bounds, 1):
            assert F(shown) <= F(one.goals[n - 1][j - 3])
            upwards(single[n, j], shown)
    for n in (0, 1):
        token = r"D(a,c)<"
        def formula(s):
            return re.findall(r"([0-9]+\.[0-9]+)\\cdot10\^\{([0-9]+)\}", s)
        shown, exponent = formula(appendix.split(token)[n + 1])[0]
        upwards(double[n] / 10**int(exponent), shown)
    print("PASS eight single-source and two double-source inequalities in Appendix B.2")


def terminal():
    lines = appendix.split(r"\label{tab:p8terminal}")[1].split(r"\bottomrule")[0].splitlines()
    raw = [digits(s) for s in lines if re.match(r"^[1-4]&[0-4]&", s)]
    ref = manuscript.pair_rows()
    assert len(raw) == len(ref) == 10
    for row, (key, numbers) in zip(raw, ref.items()):
        assert list(map(F, row)) == [*key, *numbers]
    with redirect_stdout(io.StringIO()):
        example, signs = hand.run()
    entries = {(i, t): values for i, t, *values in example}

    def upwards_norm(t):
        x = sum(entries[i, t][-1]**2 for i in range(t + 1))
        return isqrt(x - 1) + 1

    def printed(label, vals):
        text = appendix.split(label, 1)[1].splitlines()[0]
        assert list(map(int, digits(text))) == vals

    printed(r"10^6 B_1\le", entries[1, 4])
    low = [upwards_norm(t) for t in range(1, 4)]
    printed(r"10^6 R_0&\le", low + [sum(low)])
    mass = [entries[0, t][-1] for t in range(1, 4)]
    printed(r"10^6 H_0&\le", mass + [sum(mass)])
    high = [entries[i, 4][-1] for i in range(2, 5)]
    y = ref[1, 4][3] * 10**6
    assert y.denominator == 1 and sum(h * h for h in high) < y * y
    printed(r"10^{12}Y^2&\le", [v for x in [*high, int(y)] for v in (x, 2)])

    quad_lines = appendix.split(r"\label{tab:p8quad}")[1].split(r"\bottomrule")[0].splitlines()
    quad_raw = [signed_ints(s.split(r"\\")[0]) for s in quad_lines if re.match(r"^[1-4]&[0-4]&", s)]
    assert quad_raw == signs
    w, n, p, a, b, c, det = signs[3]
    assert (w, n, p) == (1, 4, 4) and det > 0
    assert f"{a}{b:+d}m+{c}m^2" in appendix
    assert f"4\\cdot{a}\\cdot{c}-{abs(b)}^2\n={det}>0" in appendix
    print("PASS terminal table, worked example, and all ten integer quadratic minorants in Appendix B.5")


def ninth():
    lines = [line for line in pairs.splitlines() if re.match(r"^(General|Thin) .*&", line)]
    general, thin = [list(map(F, digits(line.split("&", 1)[1]))) for line in lines]
    b1, b2 = (F(126 + 2**j, 128**j) for j in (2, 3))

    def moment(u, exponent):
        a, b, c, d = u
        assert 3 * b - 3 * c + d >= a and b - 2 * c + d >= 0 and c >= d
        return d + (c - d) * 4 * b1**exponent + (b - 2 * c + d) * 6 * b2**exponent

    x, y = moment(thin, 1), moment(general, 2)
    assert y < x < F(1, 32) < moment(general, 1)
    assert str(x) + "<0.031" in pairs and x < F('.031') and y < F('.009')
    print("PASS both support rows, the thin-input comparison and the ninth-round fraction", x)


def triples():
    text = (paper / "sections/triples.tex").read_text()
    cut = text.split(r"\label{tab:totals}", 1)[1].split(r"\bottomrule", 1)[0]
    shown = {}
    for line in cut.splitlines():
        if "&" not in line:
            continue
        key, rest = line.strip().split("&", 1)
        key = re.sub(r"\\mathrm\s*", "", key).replace("$", "").replace(" ", "")
        if key in "0a 0b 0c 1a 1b 1c 2 3".split():
            assert key not in shown
            shown[key] = tuple(map(F, digits(rest)))
    assert shown == manuscript.triple_rows(), shown
    print("PASS the manuscript's eight ten-round rows match the supplied record")


if __name__ == "__main__":
    front()
    terminal()
    ninth()
    triples()
