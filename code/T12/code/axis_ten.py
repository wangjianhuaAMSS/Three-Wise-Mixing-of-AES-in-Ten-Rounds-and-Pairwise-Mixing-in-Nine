"""Projected norm used on the exceptional event."""
from fractions import Fraction as F
import axis_blocks as a

def check():
    six=F('.00009342')
    m=F('1.641e-25')
    direct=six*a.RHO
    rest=m*six
    pure=direct+rest
    assert pure*2**90<F('.799')
    print('PASS pure, times 2^90 < 0.799 (display)',float(pure*2**90))
