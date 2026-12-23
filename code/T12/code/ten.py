"""Point masses and the sparse part of the six-round estimate."""
from array import array
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb
import certificate as c
import optimize as base
import refine as r
import sources as s

N=2**128
M=(N-1)*(N-2)
Q=2**32
q0=Q*Q
D=(Q-1)*(Q-2)
A=r.A
B=s.bp
T=s.bt
P=s.peak
PT=F(1,2**29)

def peak(PT=PT):
    inv=c.inv
    # Maximum joint atom for a full triple through the two-round word map.
    for t in range(2,256):
        cnt=Counter((inv[u]^inv[u^1],inv[u]^inv[u^t]) for u in range(256))
        assert Counter(cnt.values()) in ({1:256},{1:252,4:1})
    def triple_moment(k):
        return 252*F(1,256)**k+F(1,64)**k
    for l in range(5,9):
        k=F(l,l-4)
        full=max(3,15-2*l)
        if l==7:
            # Interpolate between the second and third power sums.
            def bound(m):return m(2)**2*m(3)
            assert bound(triple_moment)**full*bound(s.moment)**(l-full)<PT**7
        else:
            assert k.denominator==1
            j=int(k)
            assert triple_moment(j)**full*s.moment(j)**(l-full)<PT**j
    assert all(F(1,64)**(l-2)<PT for l in (7,8))
    print('PASS full triple word atom <',PT)

def free(t):
    # Squared norm of a marginal on t entire word pairs in the absence
    # of additional constraints, via two separate character estimates.
    assert 1<=t<=3
    beta=F(1,4)+F(3,4)*F(3,64)
    gamma=F(1,16)+F(15,16)*F(3,64)
    first=F(1,q0**t)+beta**(2*(4-t))*sum(
        comb(4,k)*T**(t-k)/q0**k for k in range(t))
    second=T**t*gamma**(2*(4-t))+(4-t)*(1+4*(2**16-1))*T**(t-1)/q0
    return min(first,second)

def mixed_slope():
    # A mixed projection has nonzero coefficients and nonzero sum
    # in every lane. Its byte collision probability is bounded by Parseval.
    u=F(1,256)+F(255,256)*F(1,4)**2
    return (s.upper_sqrt(u)+F(1,64))**8

def cap(f,H,A=A,B=B,T=T,PT=PT):
    # Exact non-star column types. Star is 5. The mass of all retained
    # observations can only increase upon relaxing the non-star labels.
    z=f.count(4)
    t=f.count(5)
    n=f.count(0)
    lines=4-t-z-n
    g=tuple(z+f.count(i) for i in (1,2,3))
    a=max(g)
    codim=2*z+lines
    if codim>=4 or a>=3:return F(0)
    w=D**n*(Q-1)**lines
    if t==4 or (t==3 and n==0):
        return F(0)  # estimated for all these labels together
    if n==4:
        return F(1,D**4)-F(1,M)  # subtract the global mean once
    if codim==0:
        return free(t)*A**(2*t)/w
    joint=P**(2*z)*T**t
    pair=P**(2*a)*B**min(t,4-a)
    mass=B*P**(a-1)
    v=min(joint,pair,mass**2)
    for l in range(1,5):
        if s.collision(l,f):v=min(v,T**l)
    if codim==3:
        # A linear system in three word coordinates, induced by the
        # three constraints on non-star positions.
        mass=min(mass,T*(B if a==2 else H))
        v=min(v,mass**2)
        if a==2:
            if t==1:v=min(v,mass*T**2)
            if t==2:
                assert z==1 and lines==1
                v=min(v,mass*P*PT**3)
    return A**(2*t)*v/w

def rare_mass():
    n=0
    for f in product(range(5),repeat=4):
        z=f.count(4)
        g=tuple(z+f.count(i) for i in (1,2,3))
        if max(g)>=3:continue
        if 4+z-f.count(0)>=4:
            n+=1
            # Once two independent input columns are left free, these
            # equations determine both a and b in those two columns.
            assert s.collision(4,f)
    return 12*B*P**2+n*T**2
