"""Affine restrictions for a byte column, with cyclic Holder on like inputs."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product,permutations
import certificate as c

@lru_cache(None)
def dimensions():
    # A nonzero affine right hand side leaves the same dimension,
    # or gives an empty set. Check all placements of each type multiset.
    R=c.make_matrix()
    opts=[(tuple(x.count(j) for j in range(4)),sum(a*b for a,b in zip(x,c.P)))
          for x in product(range(5),repeat=4)]
    D={}
    for a,x in opts:
        for b,y in opts:
            D.setdefault((a,b),set()).add(8-R[x+625*y])
    assert len(D)==4900 and sum(len(v)>1 for v in D.values())==20
    print('PASS affine dimensions, 625 x 625 placements, 20 ambiguous pairs',flush=True)
    assert all(v=={0,1} for v in D.values() if len(v)>1)
    return {k:next(iter(v)) if len(v)==1 else None for k,v in D.items()}

@lru_cache(None)
def block(free,r,p):
    # Cost of summing r inputs of the same type. The positive powers
    # are assigned among the branching positions, with sum r*p.
    if not free:return F(1,64)**(r*p)
    def score(i,n):
        if i==0:return 1 if n==0 else 10**50
        def value(a,j):
            # -1: line input. 0: ordinary pair fiber of a full input.
            # 9: arbitrary affine line. 252: both coordinates free.
            return (126*2**j if a==-1 else a)+4**j
        return min(value(free[i-1],j)*score(i-1,n-j)
                   for j in range(1,n-i+2))
    return F(score(len(free),r*p),256**(r*p))

def out(z,g):
    return (4+2*z-sum(g),*(x-z for x in g))

@lru_cache(None)
def affine(a,z,g,p):
    table=dimensions()
    b=out(z,g)
    best=F(1)
    for order in permutations(i for i,n in enumerate(a) if n):
        left=list(a)
        c=F(1)
        for i in order:
            free=[]
            for _ in range(a[i]):
                d=table[tuple(left),b]
                pair=any(u>=sum(left)-left[j] for j,u in enumerate(g,1))
                left[i]-=1
                e=table[tuple(left),b]
                inc=min(1 if i else 2,(1 if d is None else d)-(e or 0))
                assert inc>=0
                if inc:
                    free.append(-1 if i else 252 if inc==2 else 0 if pair else 9)
            c*=block(tuple(free),a[i],p)
        best=min(best,c)
    return best

@lru_cache(None)
def cover(inp,z,g,t,raw):
    a=tuple(inp.count(i) for i in range(4))
    table=dimensions()
    n=table[a,out(z,g)]
    if n==0:return F(0)
    y=tuple(i+j for i,j in zip(g,raw))
    cap=F(1)
    if n in (None,1):
        # A nonempty homogeneous line with every input active is
        # parametrized by each individual input. When t>0 an active
        # output also determines the parameter.
        k=len(inp)*(2 if t else 1)
        mass=F(126*2**k+4**k,256**k)
        cap=mass if t else mass**2
    if table[a,out(z+t,y)]==0:return min(cap,affine(a,z,g,2))
    return min(cap,affine(a,z,g,1)*affine(a,z+t,y,1))
