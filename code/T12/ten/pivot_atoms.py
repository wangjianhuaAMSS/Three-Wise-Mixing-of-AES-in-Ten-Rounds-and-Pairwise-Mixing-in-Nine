"""Sharper Walsh atoms and common-index contractions. Run with assertions."""
from fractions import Fraction as F
from functools import lru_cache
from collections import Counter
from itertools import product
import axis_atoms as a
import repeated_atoms as ra
from axis_atoms import c,np,had,fourth,alpha2,p2
from fourth import root,A
from bridge_ops import G,Q,root_down
from mask_support import nonzero_moment

q=256
d=F(1102732853248,2**48)
L4=F(2386401456,2**60)
FS=F(142969676288,2**60)
slice1=F(20602421248,2**48)
H2=F(576308107018240,2**64)
OFF=F(115712,2**32)
H4=d**4+OFF**2*H2
J=F(1,255*254)
STAR=H2-J
MULTI=F('.01631')/2**40
DENSE=F('.01138')/2**40
ONE=F('1.015')/2**40
MIX=F('.041')/2**40
PT2=F('.00016')/2**40


def measure():
    x=np.arange(256)
    H=had(np.eye(256,dtype=int))
    I=np.array(c.inv)
    W=H[:,I]@H
    y=x[None,:]^x[:,None]
    images=I[y]^I[:,None]
    stats=Counter()
    for v in range(2,256):
        z=W[1,:,None]*W[v,None,:]*W[1^v][y]
        stats['peak']=max(stats['peak'],int(abs(z).max()))
        stats['sq']=max(stats['sq'],int((z*z).sum()))
        stats['four']=max(stats['four'],fourth(z,24))
        for M in (z,z.T,z[x[None,:],y]):
            h=(M*M).sum(axis=1)
            stats['slice']=max(stats['slice'],int(h.max()))
            stats['fs']=max(stats['fs'],int((((h+2**18-1)>>18)**2).sum()))
        p=had(had(z).T).T
        assert not (p%65536).any()
        p=p//65536
        assert abs(p).max()==256
        vals=np.zeros_like(p)
        for row in images:
            vals+=p[row[:,None],row[None,:]]
        h=had(had(vals).T).T
        assert h[1,v]*65536==int((z*z).sum()) and not h[0,:].any() and not h[:,0].any() and not h.diagonal().any()
        assert abs(h).max()==h[1,v]
        stats['gram2']=max(stats['gram2'],int((h*h).sum()))
        h[1,v]=0
        stats['off']=max(stats['off'],int(abs(h).max()))
    assert stats==dict(peak=32768,sq=1102732853248,four=2386401456,
                       fs=142969676288,slice=20602421248,
                       gram2=576308107018240,off=115712)
    assert d<a.d2 and slice1<=p2/64<F(1,4096) and H4<ra.ROW4
    print('PASS Walsh byte Gram and cross sections',stats,flush=True)
    return stats

@lru_cache(None)
def tight(code):
    value=F(1)
    for joint,t in code:
        value*=((F(1,2**18),p2/64,d) if joint else (F(1,4096),p2))[t]
    return value


class Refined:
    @staticmethod
    def mass(f,g,old):
        h=4-f.count(4)
        n=f.count(0)
        if h!=2:return old
        axes=h-n
        v=d**n*p2**axes
        if g.count(4):
            assert n==2 and g.count(4)==1
            return min(old,L4)
        l=4-g.count(0)
        if l>=1:
            assert n>=1 and all(g.count(i)<=1 for i in (1,2,3))
            v=min(v,FS if n==2 else root(FS*p2/4096**2))
        if l>=2:
            v=min(v,L4 if n==2 else p2/2**18)
        return min(old,v)

    @staticmethod
    def weight(f,g,raw,old):
        if f.count(4)!=2 or raw<4:return old
        # All four factors are raw. On the all-star part one may
        # replace alpha^2 I by the actual centered byte Gram.
        n=g.count(0)
        return min(old,root(STAR**n*(alpha2*p2)**(4-n)))


class MixedTwo:
    @staticmethod
    def mass(f,g,old):
        if f.count(0)>=3:return F(0)
        if g.count(0)+min(g.count(1),g.count(2))>2:return F(0)
        return old

    @staticmethod
    def weight(f,g,raw,old):return old


@lru_cache(None)
def short(k):
    # Distinct starting lanes coincide in at most one output byte.
    # In each word subtract no mean, and use the row moments for
    # the off-block. Upper bound the Gram of the last k substitutions.
    assert 1<=k<=4
    first=[None,F(1),H2,d**3+OFF*H2,H4][k]
    cross=OFF**2*H2
    return root((H4**k+3*cross**k)*first)


def verify():
    R=c.make_matrix()
    for T in (R,[R[i//625+625*(i%625)] for i in range(625**2)]):
        by={}
        a.sparse(T,False,True,True,by,Refined)
        by[2]=max(by[2],H4*p2**2)
        for v in (0,1,4):
            f=(0,0,0,v)
            h=4-f.count(4)
            sub=sum(ra.projection(T,f,g,tight) for g in product(range(6),repeat=4))
            by[h]=max(by[h],sub)
            print('dense',f,float(sub*2**40))
        print('Walsh atoms 2..4',*[float(by[h]*2**40) for h in (2,3,4)])
        assert max(by.values())<MULTI and max(by[3],by[4])<DENSE
    by={}
    a.sparse(R,True,True,False,by,MixedTwo)
    # At least three nondegenerate and four active. For any two
    # required Walsh zeros use Holder on two pairs of squared weights.
    # Mixed degenerate changes to the Walsh basis have fourth sum <= p2.
    dense=6*root(a.m4**3/q)
    print('Mixed projection 2..4, dense',*[float(x*2**40) for x in [*by.values(),dense]])
    assert p2**2<1/F(q)
    assert (root(max(dense,*by.values()))+root(F(2,(Q-1)*(Q-2))))**2<MIX
    assert (root(F(6*400,Q**2))+root(F(1,(Q-1)*(Q-2))))**2<PT2
    assert d*H4<ONE and OFF<d
    print('Short',*[float(short(k)/A**k) for k in range(1,5)])

