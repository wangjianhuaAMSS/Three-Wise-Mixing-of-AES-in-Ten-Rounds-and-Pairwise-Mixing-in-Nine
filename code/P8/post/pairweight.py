"""Conditional density on two-byte sources, applied to a weighted cover."""
from frow import *
from quad import d0,e0
from itertools import combinations_with_replacement as multisets
from math import factorial
@lru_cache(None)
def params(n):
    if n==3:
        u=F(2048**2*25352,k**4)
        x=F(2048**2*75372*2,k*k)*a*a
        y=2048**2*(d0**2*394+e0**2*25352)
        assert x+y<75305
    else:
        assert n==4
        u=F(6*16**2*4346**2,k**4)
        s=6*4346
        assert F(2*s,6*k)<101
        x=F(2*q**2,k*2**56)*a*a*(101*s-F(s*s,6*k))
        y=6*q**2*a**4*(F(4**4+126*2**4,256**4)**2-F(3770**2,k*k*2**56))
    assert min(x,y)>0
    return u,x,y
def squares(X):
    return int((X.astype(object)**2).sum())
def stats(A):
    z=max(int(t.sum()) for t in A)
    v=max(F(squares(t))-F(int(t.sum())**2,k*k) for t in A)
    w=max(F(squares(t.sum(1))+squares(t.sum(0)),k)-F(2*int(t.sum())**2,k*k) for t in A)
    assert 0<=w<=v
    h=max(int(t.max()) for t in A)
    l={}
    def line(x,t):
        y=np.maximum(x-t,0)
        return int(y.sum(1).max())+int(y.sum(0).max())
    for t in [0,z//(k*k),h//2,h//5,h//10,h//20,h//50,h//100]:
        l[t]=F(max(line(x,t) for x in A),k)
    return z,v,w,h,l
def weight(n,desc):
    u,x,y=params(n)
    E=x+y
    z,v,w,h,l=desc
    a=min(up(v*u*E),up(w*u*x)+up(v*u*y))
    b=min(h*E,min(t*E+(up(x*r)+up(y*(h-t)))**2 for t,r in l.items()))
    return u*z+2*a+b
def transformed_energy():
    D=frequencies()
    for u,v in combinations(range(4),2):
        blocks=[]
        for i in range(4):
            r,s=(i-u)%4,(i-v)%4
            c,h=mt[M[r,u],1:]-1,mt[M[s,v],1:]-1
            def block(t):
                z=(s-r)%4
                V=[None,t[0],t[1],t[0].T][z]
                return V[np.ix_(c,h)]
            blocks.append([None]+[block(t) for t in D])
        yield blocks
grid=2**55
def upper(x,p):
    return (x+(1<<p)-1)>>p
@lru_cache(None)
def costs(j):
    keys=list(multisets(supp,j-1))
    chosen=list(combinations(range(4),j))
    chunks=list(transformed_energy())
    peak=max(int(t.max()) for t in frequencies())
    assert peak**2+(1<<12)<2**63 and upper(peak**2,12)*peak+2**29<2**63
    assert factorial(j)*k*k*ceil(F(peak,q)**(j-1)*grid+2)<2**63
    out={3:{},4:{}}
    for key in keys:
        A={c:[] for c in chosen}
        for T in chunks:
            D={}
            for cols0 in combinations(range(4),j-1):
                value=0
                for perm in set(permutations(key)):
                    a0,b0,*extra=[T[i][r] for i,r in zip(cols0,perm)]
                    v=upper(a0*b0,9) if j==3 else upper(upper(a0*b0,12)*extra[0],29)
                    value=value+v
                D[cols0]=value
            for c in chosen:
                A[c].append(sum(D[d] for d in combinations(c,j-1)))
        pieces=[stats(x) for x in A.values()]
        for n in [3,4]:out[n][key]=max(weight(n,d) for d in pieces)/grid
    return out

rate=[0,F('.05084'),F('.001535'),F('.000333'),F('.000007983')]
def simple(C,R,W):
    j=len(next(iter(C)))+1
    shapes=[v for v in multisets(supp,j) if sum(v) in W]
    # Cost for deleting only the final coordinate.
    d={t:F(0) for t in C}
    for v in shapes:
        b=v[-1]
        d[v[:-1]]=max(d[v[:-1]],R[b]*W[sum(v)]/v.count(b))
    return up(sum(d[t]*C[t] for t in C))
