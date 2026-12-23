"""Full joint, weights three/four. Weighted Gram certificate."""
import dual_joint as dj,one_high as oh,gradebounds as gb
from physical import F,up,q,k,Q,stats,comb
from fullprice import claim
from functools import lru_cache
from itertools import product
b=k+1
sig=F(q,Q)
@lru_cache(None)
def cross(t,h,g,j):
    x=F(1+k*t,b);y=F(k+t,b);z=up(k)*(1-t)/b
    m=4-j
    def cost(u,v):
        return sum(comb(u,a)*comb(m-u,v-a)*x**a*y**(m-u-v+a)*z**(u+v-2*a)
                   for a in range(max(0,u+v-m),min(u,v)+1))
    return up(cost(h-j,g-j)*cost(g-j,h-j))
@lru_cache(None)
def entry(A,h,i,j):return gb.entry(A,h,i,j)
@lru_cache(None)
def decomp(A):
    return gb.energy3() if A==3 else gb.energy4()
def norm_parts(A,t):
    den=comb(4,A)*k**A
    E=decomp(A)
    def at(j):
        H=range(max(j,1),5)
        X={(h,g):cross(t,h,g,j) for h,g in product(H,repeat=2)}
        def cost(z,u):return sum(x*z[h]*u[g] for (h,g),x in X.items())
        def norm(z):return up(cost(z,z))
        c={h:up(E[h-1][j]) for h in H}
        o=[{h:entry(A,h,i,j)[0] for h in H} for i in range(A+1)]
        f=[{h:entry(A,h,i,j)[1] for h in H} for i in range(A+1)]
        oc=list(map(norm,o));fc=list(map(norm,f))
        def block(i,l):
            return min(oc[i]*fc[l],oc[l]*fc[i],
                sum(x*min(o[i][h]*f[l][g],f[i][h]*o[l][g]) for (h,g),x in X.items()))
        V={(i,l):block(i,l) for i in range(A+1) for l in range(i,A+1) if i+l>=2}
        return fc[0]**2,oc[0]**2,cost(c,c),V,[min(norm(c)*oc[i],cost(c,o[i])) for i in range(A+1)]
    data=list(map(at,range(5)))
    C,R,d=[sum(z[i] for z in data) for i in range(3)]
    V=sum((1+(i!=l))*sum(z[3][i,l] for z in data)**2 for i,l in data[0][3])
    U,W=[sum(sum(z[4][i] for z in data)**2 for i in I) for I in ([0],range(1,A+1))]
    e=dj.masks(A)
    d=min(d,sum(e[h]*t**(4-h) for h in range(1,5)),e[0]*t+e[4]*(1-t))
    R=min(R,C)
    return d,C/den,C,V,min(U,R*d),min(W,d*oh.N),R
@lru_cache(None)
def sr(A,t):return norm_parts(A,t)

def endpoints(n,A):
    z=[(sig,stats(n,A)[0])]
    if A==3 and n==2:z.append((up(F('1.984')),q*F('.002466')))
    if A==3 and n==3:
        e=decomp(3)[2]
        z.append((sig+up(F(q,4*k**3)*e[0]),q*sum(e[1:])))
    return z
@lru_cache(None)
def term(n,A,l,t):
    d,m,C,V,U,W,R=sr(A,t)
    def rem(a):return sum((i+1)*a**i*d**(l-2-i) for i in range(l-1))
    S=C*R*m**(l-2)+rem(m)*V
    y=up(d*m)
    H=min(U*y**(l-2)+rem(y)*W,oh.N*d**(l-1))
    return min(u*up(S)+up(e*H) for u,e in endpoints(n,A))
def price(n,A,l,c,d):
    S=claim(l,c)
    assert all(isinstance(x,int) and 0<=x<=64 and isinstance(y,int) and y>0 for x,y in d.items())
    T=[(F(t,64),F(v,sum(d.values()))/term(n,A,l,F(t,64))**2) for t,v in d.items()]
    return up(1/min(s*sum(y*t**i for t,y in T) for i,s in enumerate(S)))
if __name__=='__main__':
    for A in (3,4):
        for j in (0,2,4,8,16,32,64):
            t=F(j,64)
            print(A,j,'d,m,C,V,U,W,R and value',*['%.6g'%x for x in [*sr(A,t),*(term(n,A,4,t) for n in range(5-A,5))]],flush=True)

@lru_cache(None)
def bound(n,l):
    import json
    from pathlib import Path
    p=json.loads((Path(__file__).parent/'high.json').read_text())
    def get(A):
        c,v=p[f'{n}{A}{l}']
        assert all(type(x) is int for x in c)
        return price(n,A,l,c,{int(t):y for t,y in v.items()})
    return sum(get(A) for A in range(max(3,5-n),5))
