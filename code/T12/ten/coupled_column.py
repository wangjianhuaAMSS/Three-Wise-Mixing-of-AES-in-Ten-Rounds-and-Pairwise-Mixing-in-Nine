"""Column inputs linked by one or two recoverable pairs of equations."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from itertools import product
import cross_prefix as cp
import affine_cover as ac
from cross_prefix import q,sqrt,v,P,PEAK,fa,ap,st

joint4=F(8891,2048)
triple=sqrt(joint4*v.t2/q**2)

def recoverable(z,g,n):
    if n==1:return z>=1 or sum(x>0 for x in g)>=2
    assert n==2
    if z>=2:return True
    if z==1:return sum(x>1 for x in g)>=2
    return sum(min(x,2) for x in g)>=4

@lru_cache(None)
def count(a,z,g,p):
    """a counts 0/1/2/3. A nonzero affine RHS is allowed."""
    h=sum(a)
    n=a[0]
    cap=ac.affine(a,z,g,p)
    if n<3:return cap
    if h==4 and recoverable(z,g,1) and p==1:
        cap=min(cap,joint4/q**2 if n==4 else triple)
    if not recoverable(z,g,h-2):return cap
    # The first three (joint) inputs satisfy an affine relation with
    # invertible coefficients. Their joint weighted count is <= M.
    M=triple*q**3
    if h==3:
        if p==1:return min(cap,triple)
        return min(cap,(M+45*q+3*15**2+15**3)/q**6)
    b=1 if n==4 else 2
    if p==1:
        # With the fourth input fixed to its mark, every one of the
        # first three variables determines both others.
        return min(cap,(b*M+(4-b)*316)/q**4)
    # Expand the exceptional value of each squared multiplicity.
    # Fixing one mark leaves <=q possibilities, two marks leave <=1.
    u=b**2
    one=u*45+(16-u)
    many=16**4-u-one
    val=(u*M+one*q+many)/q**8
    return min(cap,val)


@lru_cache(None)
def square(a,z,g):
    # Replace each squared multiplicity by a multiple of its first
    # power, plus an extra point mass at the exceptional value.
    ans=F(0)
    for d in product(*(range(i+1) for i in a)):
        b=tuple(i-j for i,j in zip(a,d))
        c=12**d[0]*8**sum(d[1:])*2**sum(b[1:])
        for i,j in zip(a,d):c*=comb(i,j)
        ans+=c*q**sum(b)*count(b,z,g,1)
    return min(count(a,z,g,2),ans/q**(2*sum(a)))

@lru_cache(None)
def correlations():
    from audit_split import inv
    from collections import Counter
    # Each normalized joint input (1,t). Within a first-difference
    # fiber count ordered pairs with a nonzero second displacement.
    vals=[0]*5
    for t in range(2,q):
        C=Counter((inv[x]^inv[x^1],inv[x]^inv[x^t]) for x in range(q))
        D=Counter()
        for (a,b),w in C.items():
            for (u,vv),r in C.items():
                if a==u and b!=vv:
                    assert w==r==1
                    D[b^vv]+=w*r
        vals[0]=max(vals[0],max(D.values(),default=0))
        for j in range(1,5):vals[j]=max(vals[j],sum(n**j for n in D.values()))
    assert vals==[8,264,1136,5088,24128]
    print('PASS nonzero axis autocorrelations',vals,flush=True)
    return vals

@lru_cache(None)
def observe(inp,z,g,t,raw,V):
    a=tuple(inp.count(i) for i in range(4))
    loc=ac.dimensions()
    y=tuple(x+i for x,i in zip(g,raw))
    if loc[a,ac.out(z+t,y)]==0:return square(a,z,g)
    mass=count(a,z,g,1)
    if z==2 and sum(g)==8 and max(g)==3 and len(inp)==4 and a[0]>=3:
        mass=min(mass,F(50 if a[0]==4 else 320,q**4))
    bound=mass*count(a,z+t,y,1)
    if len(inp)==4 and z+t==3 and max(y)==4:
        # Only one free output, on a line. All four inputs move in
        # the same direction. Recover z of them from the z full zeros.
        j=y.index(4)+1
        assert sum(y)==10
        if a[0]+a[j]<4:return min(bound,square(a,z,g))
        if a[j]<=z:
            off=correlations()[4-z]*8**a[j]
            bound=min(bound,square(a,z,g)+F(off,q**8))
    return bound

def data(old):
    # Use the same transfer and every earlier bound.
    table,T,H,W,R=cp.tighten(old)
    extra=st.s.conditioned(v.BYTE,v.p2,v.t2,F(1,64),Q=q,peak=F(1,64),
            fiber_energy=F(760,q**4),affine=True,observation=observe,by_profile=True)
    for f,row in table.items():
        for b,x in row.items():
            row[b]=min(x,extra[f][b])
    T={a:min(T[a],sum(row.values())) for a,row in table.items()}
    for a,row in table.items():
        h=len(a)
        w=sum(x*cp.peak(a,b) for b,x in row.items() if len(b)+h>5)
        short=F(0)
        if (0,)*(5-h) in row:
            short=min(fa.short(h)[2],P*cp.peak(a,(0,)*(5-h))*row[(0,)*(5-h)])
        H[a]=min(H[a],P*PEAK*T[a],(sqrt(short)+sqrt(P*w))**2)
    def env(t):
        return {h:max(x for a,x in t.items() if len(a)>=h) for h in W}
    W,R=env(T),env(H)
    for h in W:
        print('linked h, T x 2^40, H x 2^100',h,float(W[h]*2**40),float(R[h]*2**100))
    return table,T,H,W,R


def energy2():
    """All four inputs joint, two fixed output sites, centered energy."""
    D=(q-1)*(q-2)
    # One site fixed to a line, or to zero.
    pair4=F(132173,512*q)
    line=pair4/q
    zero=joint4/q**2
    both_lines=max(v.p2**2,zero)
    # Three scalar equations, two in the same direction.
    line_zero=v.p2*v.t2
    both_zero=count((4,0,0,0),2,(2,2,2),1)
    coarse=(F(1,D**2)+6*line**2/(D*(q-1))+2*zero**2/D+
            9*both_lines**2/(q-1)**2+6*line_zero**2/(q-1)+both_zero**2)*q**4-1
    fine=v.BYTE**2*joint4**2
    assert coarse>0 and v.BYTE==F(19,q)
    print('linked two-site energy: coarse, fine and sum',
          *(float(x) for x in (coarse,fine,coarse+fine)))
    return coarse+fine

