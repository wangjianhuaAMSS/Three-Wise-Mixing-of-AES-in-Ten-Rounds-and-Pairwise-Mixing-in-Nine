"""Cube majorant on two-byte labels, elementary moment bound on three bytes."""
from cube import *
import gram23 as g,phys_joint as pj
import endone
from quad import d0,e0
from math import isqrt

D=64*q
@lru_cache(None)
def columns():
    # D3 energies, one marginal, two marginals, and all three coordinates.
    C,_=g.slice_data()
    assert C.shape==(4,2,k,k)
    X=C.astype(object)+1
    V=g.marginal().astype(object)
    H=pj.load('margin2').reshape(2,k,k,4).transpose(3,0,1,2).astype(object)
    h=np.load(here/'three_mask.npz')['arr_0'].reshape(2,k,k,4,3).transpose(4,3,0,1,2)[0]
    assert h.min()>=0 and h.max()<=130
    P=[ceil(max(linefour.cost(2,j,j+t) for t,(_,_,m) in linefour.hit(2).items() if m<=j)*F(D**2,q)) for j in range(131)]
    assert max(P)<2**62
    U=np.array(P,dtype=np.int64)[h].astype(object)
    A=[X**2,V,np.minimum(H,V),np.minimum(np.minimum(H,V),U)]
    assert all(0<z.min() and z.shape==(4,2,k,k) for z in A)
    return A

@lru_cache(None)
def top():
    # D4 marginals.
    alpha=F(18,256)
    high=int(pj.load('margin4').max())
    U=up(up(high))+up(k)*abs(F(128**4*k*k,Q)-4064)
    C=maxval(physical()[2])
    def solve(v,d,b):return (v+up(v*v+4*d*C*128**b/q))*q/(2*128**b)
    beta=3*alpha**4/k+alpha**6
    mean=beta*F(130**3,k)
    err=beta*20*up(142*130**2-F(130**4,k))
    x=solve(3*U*U*up(k)/(128**2*k**2)+err,mean,6)
    p=128**2-4*130
    S=F(128**4+16**2*(256*130-128**2),256)-F(p*p,k)
    Z=F(6144*(128**2-6144),k)+142*3*130
    V=((up(S)+up(S+4*Z))/2)**2
    norm=F(130**8,k*k)+F(2*130**2*20**2,k)*142*130**2+20**4*142**2
    y=solve(U*U/k**2+alpha**4*up(norm),2*alpha**2*V/k,8)
    return C,x,min(y,pj.full4()),up(F(k,q)*C)*cap(2,4),up(C/q)*cap(2,4)
def easy(h):
    return [up(F(k**(2*h-j),q*q))*s**2 for j in range(h+1)]
def average(n,A,S):
    assert A.shape==(2,k,k) and A.min()>=0
    u,x,y=pw.params(n)
    T=A.astype(object)
    z=max(int(a.sum()) for a in T)
    v=max(F(pw.squares(a))-F(int(a.sum())**2,k*k) for a in T)
    w=max(F(pw.squares(a.sum(1))+pw.squares(a.sum(0)),k)-F(2*int(a.sum())**2,k*k) for a in T)
    assert 0<=w<=v
    return (pairmass(n)*F(z,k*k)+min(up(6*v*(x+y)),up(6*w*x)+up(6*v*y)))/S
grid=2**50
@lru_cache(None)
def table():
    rows=[]
    norms=(2**17,2**21,2**24,2**25)
    for X,r in zip(columns(),norms):
        t=X.max(0)
        rows.append(np.fromiter((isqrt((int(v)*r**2)//D**2)+1 for v in t.flat),np.int64))
    U,ids=np.unique(np.stack(rows,axis=-1),axis=0,return_inverse=True)
    print('D3 price classes',len(U),flush=True)
    def amount(row):
        T={1:easy(1),2:easy(2),3:[F(int(x),r) for x,r in zip(row,norms)],4:top()}
        return ceil(grid*bound(2,T))
    V=np.array([amount(row) for row in U],dtype=np.int64)
    assert V.min()>0
    return V[ids.ravel()].reshape(2,k,k)
@lru_cache(None)
def pair(n):
    z=average(n,table(),grid)
    return min(z,pairmom(n,2))
@lru_cache(None)
def thirdstats():
    a=F(18,256)
    def price(m,t):
        v=(m-F(128**3*k*k,Q))**2/k**2+2*a*a*t/k+d0*d0*t+e0*e0*m*m
        return F(q,128**6)*v
    u=[(price(m,t),n) for (m,t),n in linefour.distribution(3).items()]
    assert sum(n for v,n in u)==4*k**3*6
    G0=sum(G[3][i] for i in [1,3,4])
    H=sum(block(3,i)[2] for i in (1,3,4))
    def val(j):
        root=up if j==2 else lambda x:up(up(x))
        return (root(G0**(j-1)*H)+root(6**(j-1)*sum(v**j*n for v,n in u)))**j
    return val(2),val(4)
def third(n):
    v,w=thirdstats()
    return min(moments(n,3,0)[1],s*v+up(q*G[n][3]*w))
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    print('D4 upper',*map(float,top()),flush=True)
    print('third',*map(float,thirdstats()),*map(float,map(third,[2,3,4])),flush=True)
    for n in (4,3):print('pair',n,float(pair(n)),flush=True)

