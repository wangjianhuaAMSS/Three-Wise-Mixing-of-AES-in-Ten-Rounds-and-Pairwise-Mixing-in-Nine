"""Weighted column overlap and projected contribution at twelve rounds."""
from fractions import Fraction as F
from itertools import product
from math import comb
import numpy as np
import certificate as c
import density as d
import sources as s
import axis_blocks as axis
from density import A,B,T0,P,PT,N,M,D,L,H4,sqrt
from refine import BYTE
p2=F(520,65536)
t2=F(268,65536)
m3=s.moment(3)
m4=s.moment(4)
onezero=t2+4*p2**2
beta=F('.024')
Q=2**32

def gram():
    # S is the byte triple transition. For inversion S^* = S.
    # Each row of 256^2 S^* S counts two successive base points.
    x=np.arange(256,dtype=np.int64)
    I=np.array(c.inv)
    top=row=four=diag=0
    u=I[x^1]^I
    first=I[x[None,:]]^I[x[None,:]^u[:,None]]
    for b in range(2,256):
        v=I[x^b]^I
        second=I[x[None,:]]^I[x[None,:]^v[:,None]]
        rel=first+256*second
        count=np.bincount(rel.ravel(),minlength=65536)
        diag=max(diag,int(count[1+256*b]))
        assert count.sum()==65536 and count.max()<=268 and count[1+256*b]>=256
        four=max(four,int((count**4).sum()))
        row=max(row,int((count**2).sum()))
        count[1+256*b]=0
        top=max(top,int(count.max()))
    assert (top,diag,row,four)==(5,268,141604,5158826164)
    print('PASS byte Gram off-diagonal, diagonal, row second and fourth moments',
          top,diag,row,four,flush=True)
    # Distinct columns of MixColumns are proportional in at most one row
    # for any pair of nonzero inputs. The product is at most top^2
    # times the mean square, since a diagonal entry is at least 256.
    return F(four+3*top**2*row,256**8)

def profiles(extra=None):
    return s.conditioned(BYTE,p2,t2,F(1,64),Q=256,peak=F(1,64),
                         fiber_energy=F(760,256**4),output_weight=extra)

def weighted(T,W,g,j):
    assert j in (2,3)
    # Only the h>=2 portion. Keep each exact output profile in the
    # conditioned table instead of maximizing over the output of D1.
    upper=profiles({a:v**j if len(a)>1 else F(0) for a,v in T.items()})
    def pw(v):return v if j==2 else sqrt(v**3)
    # One fixed column in Z, not a union over all four.
    mean=(pw(T[0,0,0,0])+12*(p2+p2**2)*pw(W[4])+
          4*onezero*pw(W[3])+6*m3*pw(W[2]))
    def score(low,high):
        # Orthogonality for the mean of the h >= 2 part is already
        # contained in the second square root.
        a=g*low*T0**j
        b=mean**2/D+A**2*high
        return (sqrt(a)+sqrt(b))**2
    multi=score(4*m4**2/(255*254)+BYTE**2*H4/L,H4/L*W[2]**j)
    single=score(4*F(508,256**4)**2*(F(1,255*254)+BYTE**2*t2),max(upper.values()))
    print('weighted marginal power',j,'multiple and single active x 2^'+str(40*j+80),
          *(float(v*2**(40*j+80)) for v in (multi,single)),flush=True)
    val=max(multi,single)
    assert val<1/F(2**(158 if j==2 else 203))
    return val

def small_support():
    # Any 3 or 2 specified single-difference bytes. Interpolation from
    # mass 1 and the (j+1)st power sum suffices for every active count.
    assert m3==F(1072,256**3) and m4==F(2272,256**4)
    assert F(1,64**2)<t2<onezero
    assert B**2<H4/L
    # A mixed-slope constraint on a triple word, using the enumerated
    # maximum multiplicity 10 in density.two_line_mass.
    peak=d.two_line_mass(with_three=True)
    slope=F(peak+4,256)**4
    two=max(T0,P**2,P*slope)
    three=max(P**2,PT*slope)
    assert two==T0 and three<=T0
    print('PASS two and three different lines x 2^40',
          *(float(v*2**40) for v in (two,three)),flush=True)
    return two,three

def twelve(F3,W,two,three):
    # Equality patterns at the entry of D2 are orthogonal even at
    # the exit of D2. Leave c <= 2 until the final ten rounds.
    J=P*m4
    squared=[F3,12*B**3*T0**3,
             4*(T0*sqrt(W[2]**3)+12*J*sqrt(T0**3))**2,
             36*two**2*B**2*T0**2,24*three**2*T0*B**3]
    bad=12*B*P**2+18*B*P
    v=sum(squared)
    assert v<F('.0852')/2**200
    main=sqrt(F(M,4)*v)*axis.RHO**2
    leftover=bad*F('.799')/2**90
    val=main+leftover
    print('PASS four-round squared norm of retained subdistribution x 2^200',
          float(v*2**200))
    assert val*2**128<F('.606')
    print('PASS projected contribution at twelve rounds < 0.606 x 2^-128')
def check():
    g=gram()
    T={a:min(v,T0) for a,v in profiles().items()}
    W={h:max(v for a,v in T.items() if len(a)>=h) for h in range(1,5)}
    assert W[1]==T0
    two,three=small_support()
    F3=weighted(T,W,g,3)
    twelve(F3,W,two,three)
