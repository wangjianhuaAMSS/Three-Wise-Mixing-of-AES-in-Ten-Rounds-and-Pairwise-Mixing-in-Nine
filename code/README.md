# Code for "Three-Wise Mixing of AES in Ten Rounds and Pairwise Mixing in Nine"

This folder collects all programs and numerical certificates referenced in the
manuscript. Paths in the paper are relative to the directory containing
`main.tex`: for example `code/T12/ten/axis_join.py` corresponds to
`T12/ten/axis_join.py` inside this folder.

## Layout

| Path | Contents |
|---|---|
| `checks/` | Short exact-arithmetic checks (`verify.py`), LaTeX transcription verifier (`transcription.py`), and self-contained six-round lower-bound verifier (`six_round_lower.py`). |
| `T12/ten/` | Ten-round three-wise computation: 55 Python modules, five C++17 enumeration sources in `enumerations/`, and the 646-line replay record `ten-verified.txt`. |
| `T12/code/` | Supporting column and four-round pure contraction modules (`pure_upper.py`, `line_gram.py`, `sector_gram.py`, etc.). |
| `P8/` | Eight-round pairwise (`P8`) 66-stage computation package (`verify.py`). |

## Complete Index of Files Referenced in the Manuscript

Every `\file{code/...}` path cited in the manuscript is listed below by paper section:

| Paper location | File(s) in `code/` | Role |
|---|---|---|
| Section 1.2 | `T12/ten/`, `P8/`, `checks/` | Top-level package directories |
| Section 3.3, Appendix A.2, A.4 | `T12/ten/marked_column.py`, `T12/ten/cross_prefix.py` | Single-difference peak $P=3392/256^5$, distinct-triple peak $P_T=271/256^5$, $H(z)$ cap, and four-star pair-non-pure energy $B_2$ |
| Section 3.5 | `checks/verify.py`, `T12/ten/verify_combined.py`, `T12/ten/ten-verified.txt` | Exact rational recombination for $\varepsilon_3(10)<0.883838\cdot 2^{-128}$ and 646-line replay record |
| Section 4.1, Appendix B | `P8/`, `P8/verify.py` | 66-stage computer-assisted verification of Lemma 3 (`P8`) |
| Section 4.4 | `checks/six_round_lower.py` | Self-contained verification of Theorem 3 ($\varepsilon_3(6)\ge\varepsilon_2(6)>2^{-83}$) |
| Appendix A.1 | `T12/ten/line_gram.py`, `T12/ten/sector_gram.py` | Certify local column spectral norms $\|E\|\le A=0.0001462$ and $\|EK_Q\|\le A_K=0.000046$ |
| Appendix A.2 | `T12/ten/enumerations/`, `T12/ten/enumerations/adjacent_bytes.cpp`, `T12/ten/enumerations/affine_line.cpp`, `T12/ten/enumerations/marked_support.cpp`, `T12/ten/enumerations/opposite_bytes.cpp`, `T12/ten/enumerations/scaled_gram.cpp` | Five C++17 finite-enumeration sources for byte/mark symmetries and inactive-byte tails |
| Appendix A.2 | `T12/ten/repeated_atoms.py`, `T12/ten/fiber_atoms.py`, `T12/ten/plane_bound.py`, `T12/ten/six_sites.py`, `T12/ten/axis_profile.py`, `T12/ten/mask_support.py` | Column collision/higher moments ($T,V,H$), three-plane $384$-determinant bound, and Walsh moments ($H_4,C_8$) |
| Appendix A.2 | `T12/ten/profile_average.py`, `T12/ten/marked_weights.py`, `T12/ten/adjacent_prefix.py`, `T12/ten/target_ten.py` | Four-round retained branch norms $(x_s,y_s)$, rescaling from $A_0$ to $A$, and full ten-round replay driver |
| Appendix A.3 | `T12/ten/pivot_atoms.py`, `T12/ten/power_slices.py`, `T12/ten/split_ten.py`, `T12/ten/pivot_bridge.py`, `T12/ten/linked_bridge.py` | Atom/slice caps, outer Cauchy–Schwarz pairings, baseline envelope $\mathcal{C}_u(x,y)$, central star swap $\mathcal{L}_b$, and coarse-site sharing |
| Appendix A.3 | `T12/ten/axis_join.py`, `T12/ten/local_ten.py`, `T12/code/pure_upper.py`, `T12/ten/edge_leak.py`, `T12/ten/joined_ten.py` | Dual-MDS index recovery (including `mid=b`), local pure residual $z$, four-round pure contraction $\rho$, higher-order remainder $o$, and common test function combination |
| Appendix A.4 | `T12/ten/audit_split.py` | $16$ nonsingular $3\times 3$ minors of elementwise reciprocal inverse MixColumns and sparse-event pattern counts |
| Appendix B.2 | `P8/prefix/local.py`, `P8/prefix/column.py`, `P8/prefix/prefix_profile.py`, `P8/prefix/target.json`, `P8/prefix/three_sources.py` | Single-column four-channel constants, source fourth moments, shortened-code bounds, and $w=3$ six-reciprocal Markov chain |
| Appendix B.2 | `P8/dense/check.py`, `P8/dense/sharp_gram_events.cpp`, `P8/dense/new_local_events.cpp`, `P8/dense/sharp_gram_third.cpp`, `P8/dense/shared.py`, `P8/dense/next_source_means.cpp`, `P8/dense/twomarked.py` | Byte-weight column energies $d_s$ and $w=1$ support-stratified bounds for $(1,4)$ and $(2,4)$ |
| Appendix B.2 | `P8/double/check.py`, `P8/double/two.py` | Two-source $w=2$ bounds for $(2,3)$ and $(3,3)$ |
| Appendix B.2 | `P8/four/one_high.py`, `P8/four/pair_gram.cpp`, `P8/four/cross.cpp`, `P8/four/one.py`, `P8/four/spectrum.cpp`, `P8/four/conv.py` | Single-source high-mark bounds $W_{3,n}, W_{4,n}$ and two-column rearrangement convolution $D(a,c)$ |
| Appendix B.2–B.3 | `P8/post/byte.py`, `P8/post/general_read.py`, `P8/post/double_read.py`, `P8/post/two_read.py`, `P8/post/narrow_read.py`, `P8/post/profile8.py` | Fourth-power row energy $<31$ and character-conjugated restricted subcode lengths |
| Appendix B.3 | `P8/propagation/derive.py`, `P8/propagation/low.py`, `P8/propagation/high.py`, `P8/propagation/basic.py`, `P8/propagation/caps8.py`, `P8/propagation/start.py`, `P8/propagation/first.py`, `P8/propagation/bounds.json` | Three-path operator estimates ($g_1,g_2,g_3$) and the $3\times 10\times 14 = 420$ certified output lengths |
| Appendix B.5 | `P8/terminal/hand.py`, `P8/terminal/verify.py` | Ten integer quadratic minorant certificates (Table 5) and exact rational positivity verification |

The remaining modules in `T12/` and `P8/` are imported helper modules, cached local enumeration tables, and supporting verification stages invoked by `T12/verify.py`, `T12/ten/target_ten.py`, and `P8/verify.py`.

## Reproducing All Checks

Run from the repository root (the directory containing `code/`) with Python 3.10+, NumPy, `clang++` with C++17 support, and assertions enabled:

```sh
python3 -B -I -S code/checks/verify.py
python3 -B -I code/checks/six_round_lower.py
python3 -B -I code/T12/ten/verify_combined.py
python3 -B code/T12/verify.py
python3 -B -u code/T12/ten/target_ten.py --full > /tmp/ten-replay.txt && cmp /tmp/ten-replay.txt code/T12/ten/ten-verified.txt
python3 -B code/P8/verify.py
```
