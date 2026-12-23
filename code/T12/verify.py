"""Replay the finite calculations cited in Appendix A in their dependency order."""
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run this check with Python assertions enabled.")

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

import pure_upper
import ten_contraction
import axis_blocks
import axis_ten
import column_overlap


def main():
    print("Column estimates")
    pure_upper.bound(True)
    print("Six-round estimate for the exceptional event")
    ten_contraction.combine()
    print("Four-round contraction")
    axis_blocks.certify(True)
    print("Contribution from the exceptional event")
    axis_ten.check()
    print("Weighted column overlap and equality patterns")
    column_overlap.check()
    print("PASS finite comparisons in T12")


if __name__ == "__main__":
    main()
