# Three-Wise Mixing of AES in Ten Rounds and Pairwise Mixing in Nine

Compiled PDF of the manuscript (`AES-Three-Wise-and-Pairwise-Mixing.pdf`) and the verification source code (`code/`). The LaTeX sources are not included in this repository.

## Contents

| Path | Description |
|---|---|
| `AES-Three-Wise-and-Pairwise-Mixing.pdf` | Compiled 37-page manuscript |
| `code/` | All Python and C++17 verification programs and numerical data tables cited in the paper (indexed in `code/README.md`) |
| `SHA256SUMS.txt` | SHA-256 manifest for all files in this repository |

## Running the Verification Programs

From this directory (requires Python 3.10+, NumPy, `clang++` with C++17 support, and Python assertions enabled):

```sh
python3 -B -I -S code/checks/verify.py
python3 -B -I code/checks/six_round_lower.py
python3 -B -I code/T12/ten/verify_combined.py
python3 -B -I code/T12/ten/audit_split.py
python3 -B code/T12/verify.py
python3 -B -u code/T12/ten/target_ten.py --full > /tmp/ten-replay.txt && cmp /tmp/ten-replay.txt code/T12/ten/ten-verified.txt
python3 -B code/P8/verify.py
```

The transcription check `code/checks/transcription.py` compares the manuscript's
printed numbers with the verifier output and requires the LaTeX sources
(`main.tex`, `sections/*.tex`), which are not included in this repository.
