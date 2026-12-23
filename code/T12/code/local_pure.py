"""Two-round operator on a column with all three local marginals removed.
This does not replace the norm on the full zero-mean-per-type space.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import certificate as c
import refine as r
import optimize as b
from fourth import root

q=256
Q=q**4
LO=F('.84')
HI=F('1.17')
PURE=F('.000069')

def info(i):
    tag=tuple(i//5**j%5 for j in range(4))
    h=sum((0,1,1,1,2)[j] for j in tag)
    a=tuple(tag.count(j) for j in range(4))
    size=q**(8-h)-1-sum(q**(a[0]+a[j])-1 for j in (1,2,3))
    assert size>=0
    return h,size,a,r.redundant(tag)

@lru_cache(None)
def correction(x,y):
    def terms(a,i):
        yield sum(a)-a[i],q**(a[0]+a[i])
        for j in (1,2,3):
            if j!=i:yield a[0]+a[j],-1
    def cross(i,j):
        return sum(u*v*(q**max(0,s+t-4)-1)
                   for s,u in terms(x,i) for t,v in terms(y,j))
    return sum((1+(Q-4)*(i==j))*cross(i,j)
               for i,j in product((1,2,3),repeat=2))

def centered(x,y,rank):
    h,size,a,drop=x
    k,n,b0,skip=y
    L=(Q-4)*(Q-1)
    overlap=q**(8-rank)-1-sum(q**max(0,a[0]+a[i]+b0[0]+b0[i]-4)-1
                               for i in (1,2,3))
    v=(Q-2)*(L*overlap-correction(a,b0))+2*(Q-1)*size*n
    if drop or skip:assert v==0
    return v*16**(h+k)

def zero(R):
    flags=list(map(info,range(625)))
    edges=[]
    for i,x in enumerate(flags):
        for j,y in enumerate(flags):
            z=centered(x,y,R[i+625*j])
            if z:edges.append((i,j,abs(z)))
    den=(Q-2)*(Q-4)*(Q-1)*q**8
    cap=F('.00000049')
    b.schur(edges,(den*cap*LO**4)**2)
    print('PASS locally centered overlap',len(edges),cap,flush=True)
    return cap

def frames():
    mat=[[F(1) if i==j else F(1,16) if ((i in (0,4))!=(j in (0,4)))
          else F(1,256) for j in range(5)] for i in range(5)]
    for sign,f in [(1,LO),(-1,HI)]:
        b.positive([[sign*(x-(f if i==j else 0)) for j,x in enumerate(row)]
                    for i,row in enumerate(mat)])
    print('PASS inclusive flags',LO,HI,flush=True)

def mixed(R,s,t,normal,leading):
    edges=[[],[]]
    for x,y,e,_,raw,z in r.entries(R,1,s,t):
        use=int(e==5-s-t)
        assert 5-s-t<=e<=16
        if use:
            assert r.redundant([j for j in x+y if j!=5])
            assert R[sum(c.P[i] for i in raw)]==s+t
        edges[use].append((x,y,16**(16-e)))
    for a,cap in zip(edges,[normal,leading]):
        b.schur(a,(cap*16**16)**2)
    def error(k):
        return root(1/LO**k)-1/root(HI**k)
    v=normal*root(1/LO**(8-s-t))+leading*error(4-s)*error(4-t)
    print('PASS local split',s,t,*map(len,edges),float(v),flush=True)
    return v

def certify():
    R=c.make_matrix()
    frames()
    table={(0,0):zero(R),(0,1):F('.00001'),(0,2):F('.0042'),(0,3):F('.111')}
    for rev in (False,True):
        for t in (1,2,3):r.gram_caps(R,t,rev,table[0,t])
    for s,t,ordinary,lead in [(1,1,'.000765','.002930'),(1,2,'.02489','.09089'),
                              (1,3,'.3452','1.5001'),(2,2,'.1940','1.186')]:
        table[s,t]=max(mixed(R,i,j,F(ordinary),F(lead))
                       for i,j in sorted({(s,t),(t,s)}))
    b.comparison(table,F(19,256),PURE)
    print('PASS column on local pure space < 0.000069')
    return table

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    certify()
