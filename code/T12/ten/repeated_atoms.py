"""Joint Walsh word indices with >=2 active bytes, in both directions.
All numerical comparisons are rational. Run with assertions enabled.
"""
from fractions import Fraction as F
from itertools import permutations,combinations,product
from collections import Counter
from functools import lru_cache
from axis_atoms import c,alpha2,d2,p2,m4,coeff,sparse
from fourth import root,A
P=c.P
MULTI=F('.03550')/2**40
J=F(1,255*254)
DM=F('.00390')
OFF=alpha2+2*J-DM
ROW2=J+alpha2*d2
ROW4=d2**4+OFF**2*(ROW2-DM**2)
AXIS=F('.393')

@lru_cache(None)
def heavy():
    from ten_pair import rot
    def linear(x):
        return x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4)
    I=c.inv
    hits=set()
    for t in range(2,256):
        count=Counter((I[x]^I[x^1],I[x]^I[x^t]) for x in range(256))
        assert set(count.values())<={1,4} and list(count.values()).count(4)<=1
        for (u,v),n in count.items():
            if n==4:
                for a in range(1,256):
                    hits.add((linear(c.mt[a][u]),linear(c.mt[a][v])))
    row=(14,11,13,9)
    for j in range(4):
        x=0
        for k in range(4):
            x^=c.mt[(2,3,1,1)[k]][row[(j-k)%4]]
        assert x==int(j==0)
    assert c.mt[9][I[14]]==140
    mult=Counter(sum((c.mt[a][u],c.mt[a][v]) in hits for a in row)
                 for u in range(1,256) for v in range(1,256) if u!=v)
    assert len(hits)==510 and max(mult)==2
    assert all(2*4**i<=2+15*i for i in mult)
    print('PASS coincident multiplicities',sorted(mult.items()))
    return F(36+30,256**4)

def single_axis():
    import numpy as np
    from axis_atoms import had
    h=had(np.eye(256,dtype=np.int64))
    W=(h[:,c.inv]@h)[1:,1:]
    assert abs(W).max()==32
    bound=F('6.313e-8')
    for Z in (W**2,(W.T)**2):
        H=Z.T@Z
        assert 255*32**4<2**63
        largest=max(sum(int(x)**4 for x in row) for row in H)
        assert F(largest,256**16)<=bound
    # Mean on a fixed active byte, and its orthogonal complement.
    cost=bound-F(255,256**4-1)+alpha2*bound
    assert max(ROW4,cost)<(A*AXIS)**2
    print('PASS fixed active byte, all nonzero types, relative norm <',float(AXIS))

def projection(R,f,g,tight=None):
    # g encodes supports in the Walsh basis. 5 is unprojected.
    t=g.count(5)
    D=2*g.count(0)+sum(g.count(i) for i in (1,2,3))
    z=sum(x*P[i] for i,x in enumerate(f+g) if x!=5)
    if any(R[z+j*P[i]]==R[z] for i,x in enumerate(f) if x!=4
            for j in (range(1,4) if x==0 else [4-x])):return F(0)
    support=[i for i,x in enumerate(f) if x!=4]
    h=len(support)
    n=f.count(0)
    # Point representation of the same contraction. The support of
    # each projected flag is the annihilator of its Walsh support.
    k=t+g.count(4)
    mass=F(1,256**D)*d2**min(k,n)*p2**min(h-n,max(k-n,0))
    if not k and D<8:mass*=p2

    # Walsh energy, with the projection multiplicity for fixed raw data.
    mask=z+sum(4*P[i+4] for i,x in enumerate(g) if x==5)
    cost=F(1,256**max(0,D+R[mask]-8))
    for order in permutations(support):
        w=z
        code=[]
        for i in order:
            end=w+(4-f[i])*P[i]
            code.append((f[i]==0,R[end]-R[w]))
            w=end
        if tight is None:
            mass=min(mass,coeff(tuple(sorted(code)))*cost)
        else:
            mass=min(mass,tight(tuple(sorted(code)))*cost)

    # Two inputs on one side vs two inputs AND all raw outputs on the
    # other side. Only one of these row/column counts fixes raw values.
    total=d2**n*p2**(h-n)
    for pair in combinations(range(4),2):
        a=sum((4-f[i])*P[i] for i in pair)
        b=sum((4-f[i])*P[i] for i in range(4) if i not in pair)
        mass=min(mass,total*F(256)**(16-R[z+a]-R[mask+b]-D))

    # Drop all except one projection, or two in the same adapted basis.
    if t<4:mass=min(mass,m4*d2**(n-2)*p2**(h-n))
    if n==4 and any(g.count(i)>=2 for i in range(5)):
        mass=min(mass,m4**2)
    return mass*alpha2**t/F('.84')**(4-t)

def check(R):
    worst=sparse(R,False,True,multi=True)
    # Two nonzero axes in different directions. Either input parameter
    # is visible in every output pair, and every output is joint.
    edge=ROW4*p2**2
    print('different axes x 2^40',float(edge*2**40))
    worst=max(worst,edge)
    # Circulant matrices allow rotating the exceptional position.
    # The three axes are permuted transitively by relabelling the points.
    for v in (0,1,4):
        f=(0,0,0,v)
        val=sum(projection(R,f,g) for g in product(range(6),repeat=4))
        print('dense',f,'x 2^40',float(val*2**40),flush=True)
        worst=max(worst,val)
    assert worst<MULTI
    print('PASS joint Walsh >=2 active bytes x 2^40 <',float(MULTI*2**40))

@lru_cache(None)
def short(k):
    # On indices with exactly one active byte (all four placements).
    assert 1<=k<=4
    if k==1:return root(4*ROW4)
    return root(4*ROW4**k*d2**(k-2)*ROW2)

@lru_cache(None)
def long(k):
    return A*root(MULTI)**(k-1)

@lru_cache(None)
def combined(k):
    return min(A**k,root(short(k)**2+long(k)**2))

def certify():
    single_axis()
    R=c.make_matrix()
    for T in (R,[R[z//625+625*(z%625)] for z in range(625**2)]):
        check(T)
    for k in range(1,5):
        print('k, short/A^k, long/A^k, combined/A^k',k,
              *(float(f(k)/A**k) for f in (short,long,combined)))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    certify()
