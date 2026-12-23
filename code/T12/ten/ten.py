"""Ten-round distance in the independent-round-key model.
Python 3.9+ standard library. Run python3 -B ten.py --full to recompute
the underlying operator certificates. Every comparison uses integers
or rational numbers. Floats in print statements are display only.
"""
from array import array
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb
import sys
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

def byte_spectrum():
    # 65536 signed Walsh coefficients in biased 16-bit lanes.
    # The true intermediate sums are in [-256,256]. A bias of 512
    # keeps each separate subtraction nonnegative and each sum < 2^16.
    n=65536
    ones=((1<<(16*n))-1)//65535
    steps=[]
    for k in range(16):
        size=16*(1<<k)
        lo=((1<<(16*n))-1)//((1<<size)+1)
        steps.append((size,lo,(512*ones)&lo))
    inv=c.inv
    high=0
    for t in range(2,256):
        data=bytearray(2*n)
        for x in range(256):
            j=(inv[x]^inv[x^1])+256*(inv[x]^inv[x^t])
            data[2*j]+=1
        v=int.from_bytes(data,'little')+512*ones
        for k,mask,bias in steps:
            a=v&mask
            b=(v>>k)&mask
            v=(a+b-bias)|((a+bias-b)<<k)
        z=array('H')
        z.frombytes(v.to_bytes(2*n,'little'))
        if sys.byteorder!='little': z.byteswap()
        assert z[0]==768
        z[0]=512
        high=max(high,max(z)-512,512-min(z))
    assert high==64
    print('PASS 254 complete byte Walsh spectra, max nonconstant',high,'/256',flush=True)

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

def main_mass(table):
    H=mixed_slope()
    terms=[F(0)]*5
    for f in product(range(6),repeat=4):
        terms[f.count(5)]+=cap(f,H)
    # Four stars and three stars with the fourth column not fully
    # distinct: use the actual four-round norm before the third superbox.
    fourth=max(table.values())
    many=max(v for inp,v in table.items() if len(inp)>1)
    one=12*P**2*T**2*(F(1,D)+A**2*T)
    terms[3]+=A**6*max(one,3*many)
    terms[4]+=A**8*fourth
    for j,x in enumerate(terms):
        print('main term',j,'times 2^258 (display only)',float(x*2**258))
    return s.upper_sqrt(sum(terms))

def exceptional(table):
    # At least one pair is inactive in at least one word before superbox 2.
    err=F(0)
    for j in range(1,4):
        v=max(x for f,x in table.items() if len(f)-max(f.count(i) for i in (1,2,3))==j)
        err+=3*comb(4,j)*B*P**(3-j)*s.upper_sqrt(v)
    return err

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


def upper():
    byte_spectrum()
    peak()
    R=c.make_matrix()
    base.mds(R)
    assert base.pair_source(256,r.BYTE,F(1,64),F(520,256**2))<B
    assert base.triples(256,r.BYTE,F(1,64),F(520,256**2),F(268,256**2))<T
    assert P==s.moment(5) and P>=s.moment(2)**4
    table=s.conditioned()
    main=main_mass(table)
    exc=exceptional(table)
    rare=rare_mass()
    # Marginals use the independent 2+4+4 decomposition.
    pair=s.upper_sqrt(F(M*3,4*(N-4))*B)*r.SIGMA**2
    direct=s.upper_sqrt(F(M,4))*r.RHO*(main+exc)
    rest=(1+F(3*(N-2),N-4))*rare
    total=pair+direct+rest
    print('main, exceptional, rare times 2^129,2^132,2^70 (display only)',
          float(main*2**129),float(exc*2**132),float(rare*2**70))
    print('TV terms: pair, main+exceptional, rare, total times 2^64 (display only)',
          *(float(x*2**64) for x in (pair,direct,rest,total)))
    assert main*2**129<F(95,100)
    assert exc*2**132<F(68,100)
    assert rare*2**70<F(47,100)
    assert pair*2**64<F(49,1000)
    assert direct*2**64<F(77,100)
    assert rest*2**64<F(3,100)
    return total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    if '--full' in sys.argv:
        R=c.make_matrix()
        c.certify(1,R,r.BYTE,F('.00058'))
        c.certify(4,R,F('.00058'),F('1.4e-13'))
        r.local(R)
        r.global_ops(c.ranklist(R,4))
    tv=upper()
    assert tv<F(1,2**64)
    print('PASS ten rounds, TV < 2^-64')

