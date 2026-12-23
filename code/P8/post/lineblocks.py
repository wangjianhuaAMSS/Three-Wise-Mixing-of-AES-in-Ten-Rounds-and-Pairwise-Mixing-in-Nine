"""A common table of second and fourth powers for the two dual orientations."""
from linecost import *
import backone,backpair,hyperslice as hs,hyperfour as hf,lineener,opposite,quad
from collections import namedtuple
types=(1,2,2,3,4)
dims=(4*k,6*k*(k-4),24*k,4*k**3,k**4)
low=(0,)
two=(1,2)
heavy=(3,4)
K=range(4)
Cell=namedtuple('Cell','col col4 row row4')
def size(i):return comb(4,i)*k**i
def exact(i):return F(size(i)*q,Q**2)
@lru_cache(None)
def grades():
    H,_=triples.grades()
    return np.stack([sum(x for (u,j),x in H.items() if u==i) for i in range(1,5)])
@lru_cache(None)
def D3():
    v=grades()
    return [F(int(x.max()),triples.D) for x in [*v,sum(v)]]
@lru_cache(None)
def D4():
    H=quad.grades4()
    return [sum(x for (u,j),x in H.items() if u==i) for i in range(1,5)]
@lru_cache(None)
def first():
    _,X=backpair.data2()
    r=backpair.classify()>0
    total=sum(X)
    z=hs.masses()[0].sum(1)
    m=np.stack([hg.tags(i)>0 for i in range(6)])
    J=hs.full()
    return [[F(int(max(t[sel].flat)),d) for t,sel,d in
             [(total,r==a0,2**44),(z,m==a0,hs.A),(J,m==a0,hs.A)]] for a0 in (False,True)]
@lru_cache(None)
def front():
    H=D3()
    R=D4()
    E=first()
    d=F('.1283')
    X=[[exact(1),exact(2),exact(3),d]]
    X+=[[exact(1),exact(2),v[1],v[2]] for v in E]
    X+=[H[:4],R]
    return X,[d,E[0][0],E[1][0],H[4],sum(R)]
@lru_cache(None)
def back():
    t2,t23,t24=lineener.get()
    Z=event_bounds(1,0)
    Y,e=hf.limits()
    peak=list(map(int,(here/'hyperpeaks.txt').read_text().split()))
    assert len(peak)==3 and max(peak)<2**20
    H=F('.1283')
    P=[F(z,q) for z in peak]
    R=[[exact(1),exact(2),exact(3),H],
       [exact(1),exact(2),t23,t24],
       list(Z),list(Y)]
    # Split the second group in two, preserving its total bound separately.
    for i,x in enumerate(R):
        z=min(x.pop(1),P[0] if i==2 else F(1))
        x.insert(1,z)
        x.insert(2,min(z,[F(24*k*q,Q**2),F(24*k*q,Q**2),P[1],e][i]))
    return R,[H,t2,sum(Z),sum(Y)]
@lru_cache(None)
def table():
    X,D=front()
    Y,E=back()
    assert all(sum(x)>=v for x,v in zip(X,D))
    assert len(Y)==4 and len(X)==5
    A={(0,3):backone.fourth(),(1,2):cost(1,2,0),(2,2):cost(1,2,1),(3,1):cost(1,3)}
    B0={(4,0):opposite.cap(),(3,1):cost(0,2),(1,2):cost(0,3),(2,2):cost(0,3)}
    C=peaks()
    def item(i,y):
        p=C[types[i]+y+1]**2
        u=min(X[i][y],D[i],F(size(y+1),q)*p)
        v=min(Y[y][i],E[y],F(dims[i],q)*p)
        c=min(A.get((i,y),u*p),u*p)
        d=min(B0.get((i,y),v*p),v*p)
        return Cell(u,c,v,d)
    return [[item(i,y) for y in K] for i in range(5)]
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    print('total columns',*map(float,front()[1]),flush=True)
    print('total rows',*map(float,back()[1]),flush=True)
    for i,R in enumerate(table()):
        print('group',i,'column 2,4, row 2,4')
        for line in R:print(*map(float,line))
    print('PASS dual support blocks')

