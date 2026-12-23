"""Exact intersections and dual frame on a local pure AES column."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import defaultdict
from math import lcm,prod
import numpy as np
import certificate as c
import refine as r
import optimize as b
import local_pure as lp
from fourth import root

LO=lp.LO
labels=range(5)
W=[[F(1) if i==j else F(1,16) if ((i in (0,4))!=(j in (0,4)))
    else F(1,256) for j in labels] for i in labels]

def inverse(M):
    n=len(M)
    rows=[row+[F(int(i==j)) for j in range(n)] for i,row in enumerate(M)]
    for i in range(n):
        k=rows[i][i]
        assert k>0
        rows[i]=[x/k for x in rows[i]]
        for j in range(n):
            if i!=j:rows[j]=[x-rows[j][i]*y for x,y in zip(rows[j],rows[i])]
    assert all(row[j]==int(i==j) for i,row in enumerate(rows) for j in range(n))
    return [row[n:] for row in rows]

H=inverse(W)
den=lcm(*(x.denominator for row in H for x in row))
U=np.array([[int(den*x) for x in row] for row in H],dtype=object)

def weights():
    e=[0,F('.090'),F('.129'),F('.161')]
    for x,y in product((0,4),(1,2,3)):
        g=(x,y)
        S=inverse([[W[i][j] for j in g] for i in g])
        for n in (1,2,3):
            ids=list(product(range(2),repeat=n))
            def term(u,v):
                return (e[n]**2*(u==v)-prod(H[g[i]][g[j]] for i,j in zip(u,v))
                       +prod(S[i][j] for i,j in zip(u,v)))
            b.positive([[term(u,v) for v in ids] for u in ids])
    return {i:e[4-i]*root(1+F(2,16**i)) for i in (1,2,3)}

def mixed(R,s,t,regular,leading,err):
    # The six leading families can be bounded separately.
    small=[]
    groups=defaultdict(list)
    for x,y,e,_,raw,z in r.entries(R,1,s,t):
        assert 5-s-t<=e<=16
        item=(x,y,16**(16-e))
        if e==5-s-t:
            f=set(x+y)-{5}
            eligible=[(i,j) for i in (0,4) for j in (1,2,3) if f<={i,j}]
            assert eligible and R[sum(c.P[i] for i in raw)]==s+t
            groups[eligible[0]].append(item)
        else:small.append(item)
    b.schur(small,(regular*16**16)**2)
    for g in groups.values():b.schur(g,(leading*16**16)**2)
    v=regular*root(1/LO**(8-s-t))+leading*err[s]*err[t]
    print('PASS restricted dual correction',s,t,len(small),sum(map(len,groups.values())),float(v),flush=True)
    return v

@lru_cache(None)
def basis(x):
    return tuple(v[i:]+bytes(8-len(x)+i) if v else None for i,v in enumerate(x))
@lru_cache(None)
def rows(x):
    return tuple(int.from_bytes(v,'little') for v in x if v)
def distance(x,y):
    B=basis(x)
    for v in rows(y):B=c.add(B,v)
    return x.count(None)+y.count(None)-2*B.count(None)

def gram(R,t,rev):
    groups=defaultdict(list)
    for x,y,e,n,raw,z in r.entries(R,1,t if rev else 0,0 if rev else t):
        if rev:x,y=y,x
        k=r.space_id(raw,z)
        assert k.count(None)==n and 2<=e<=4
        groups[y].append((x,e,k))
    X=sorted({x for g in groups.values() for x,e,k in g})
    idx={x:i for i,x in enumerate(X)}
    M=np.zeros((len(X),len(X)),dtype=np.int64)
    assert len(groups)*16**8<2**63 and len(X)==536
    for g in groups.values():
        a=[idx[x] for x,e,k in g]
        assert len(set(a))==len(a)
        e=np.array([e for x,e,k in g],dtype=np.int64)
        d={k:i for i,k in enumerate(dict.fromkeys(k for _,_,k in g))}
        ii=[d[k] for x,e,k in g]
        dist=np.zeros((len(d),len(d)),dtype=np.int64)
        for x,i in d.items():
            for y,j in d.items():
                if i==j:break
                dist[i,j]=dist[j,i]=distance(x,y)
        assert 0<=dist.min() and dist.max()<=2*t
        power=12-e-e[:,None]-dist[np.ix_(ii,ii)]
        assert 0<=power.min()<=power.max()<=8
        M[np.ix_(a,a)]+=16**power
    return X,M

def test_gram(X,M,t,cap):
    # Apply the four integer factors of the inverse Gram. All
    # products here use arbitrary precision Python integers.
    indices=[sum(j*5**i for i,j in enumerate(x)) for x in X]
    z=np.zeros((625,len(X)),dtype=object)
    z[indices]=M.astype(object)
    z=z.reshape((5,5,5,5,len(X)))
    for axis in range(4):
        z=np.moveaxis(np.tensordot(U,z,axes=(1,axis)),0,axis)
    mat=np.abs(z.reshape((625,len(X)))[indices])
    limit=cap**2*LO**(4-t)*16**12*den**4
    v=np.ones(len(X),dtype=object)
    for i in range(256):
        a=mat@v
        if all(x*limit.denominator<y*limit.numerator for x,y in zip(a,v)):return i
        v=1+(a*10**16)//max(a)
    raise ArithmeticError('No positive witness')

def certify():
    lp.frames()
    R=c.make_matrix()
    table={(0,0):lp.zero(R),(0,1):F('.0000053'),(0,2):F('.00313'),(0,3):F('.0376')}
    for rev in (False,True):
        r.gram_caps(R,1,rev,table[0,1])
        for t in (3,2):
            X,M=gram(R,t,rev)
            n=test_gram(X,M,t,table[0,t])
            print('PASS exact intersections t,reverse,max,step,cap',t,rev,int(M.max()),n,float(table[0,t]),flush=True)
    err=weights()
    for s,t,u,v in [(1,1,'.000765','.002930'),(1,2,'.02489','.09089'),
                    (1,3,'.3452','1.5001'),(2,2,'.1940','1.186')]:
        table[s,t]=max(mixed(R,i,j,F(u),F(v),err) for i,j in sorted({(s,t),(t,s)}))
    b.comparison(table,F(19,256),F('.000046'))
    print('PASS local pure < 0.000046')
    return table

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    certify()
