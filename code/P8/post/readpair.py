"""Exact support/label geometry and one-dimensional rank-one tests for the full middle product."""
import wordrows as rows
import endcaps as end
from wordrows import *
from itertools import product
from collections import Counter
from math import prod
import json
def ceil_grid(z,g=2**90):return F(ceil(z*g),g)
def root(z,r,g=2**90):
    assert z>=0
    if not z:return F(0)
    if r==1:return ceil_grid(z,g)
    if r==2:return ceil_grid(up(z),g)
    if r==4:return ceil_grid(up(up(z)),g)
    assert r==3
    n=ceil(float(z)**(1/3)*g)
    while F(n,g)**3<z:n+=max(1,n>>45)
    return F(n,g)
def geometries(i,l):
    assert (i,l) in [(1,3),(1,4),(2,3)]
    if l==4:return [(4,0)]
    return list(product(range(4),range(i-1,4)))

def positions(d,e):
    # Output column 0, and possibly an auxiliary column e.
    # The primal intermediate word d is missing if d < 4.
    assert d<4 or e==0
    out=[]
    for j in range(4):
        if j==d:continue
        row=[]
        for r in range(4):
            u=(j-r)%4
            t=int(M[r,u])
            if e:
                f=(r-e)%4
                h=(d-r)%4
                lam=int(mt[M[r,h],inv[M[f,h]]])
                assert (int(M[r,h])^int(mt[lam,M[f,h]]))==0
                t^=int(mt[lam,M[f,u]])
            assert t
            row.append((u,t))
        assert sorted(i for i,x in row)==list(range(4))
        out.append(row)
    return out
@lru_cache(None)
def histograms(d,e):
    labels=tables()[1]
    cols=positions(d,e)
    steps=[];hist=[];counts=[]
    for ix,(a,b) in enumerate(pairs):
        key=np.zeros((k,k),dtype=np.int64)
        supports=[]
        for col in cols:
            i,r=col[a];j,t=col[b]
            h=pairs.index(tuple(sorted((i,j))))
            supports.append(h)
            u=mt[r,1:]-1;v=mt[t,1:]-1
            T=labels[h] if i<j else labels[h].T
            key=5*key+T[np.ix_(u,v)]+1
        steps.append(tuple(supports))
        val=np.bincount(key.ravel())
        H={tuple(int(u)//5**i%5 for i in reversed(range(len(cols)))):int(val[u]) for u in np.flatnonzero(val)}
        assert sum(H.values())==N
        for i in range(len(cols)):
            assert all(sum(z for row,z in H.items() if row[i]==j)==k for j in (1,2,3,4))
        c=Counter()
        for tag,n in H.items():
            for mask in subs(tag,True):
                if mask:c[mask]+=n
        assert max(c.values())==k
        hist.append(H);counts.append(c)
    return steps,hist,counts
@lru_cache(None)
def subs(tag,extend):
    idx=[i for i,j in enumerate(tag) if j] if extend else []
    return tuple(tuple((j,tag[j]) for j in S) for h in range(len(idx)+1) for S in combinations(idx,h))
@lru_cache(None)
def term(v,units,p,c):
    if not p:return F(c)
    return root(prod(rows.power(v,i,j,r,p,c) for i,j,r in units),p)
def items(v,d,e):
    steps,hist,counts=histograms(d,e)
    for i,H in enumerate(hist):
        R=Counter()
        for tag,n in H.items():
            x=F()
            for j,G in enumerate(counts):
                for mask in subs(tag,v==0):
                    c=G[mask] if mask else N
                    if not c:continue
                    A=[t for t,u in mask]
                    us=tuple(sorted((*rows.orbit(steps[i][t],steps[j][t]),int(b1!=0)) for t,b1 in enumerate(tag) if t not in A))
                    x+=gamma**len(mask)*term(v,us,len(us),c)
            R[ceil_grid(x)]+=n
        assert sum(R.values())==N and min(R)>0
        yield tuple(sorted(R.items()))
@lru_cache(None)
def groups(i,l,v):
    return tuple(sorted(set(row for d,e in geometries(i,l) for row in items(v,d,e))))
@lru_cache(None)
def reduced(i,l,v):
    G=groups(i,l,v)
    H=max(row[-1][0] for row in G)
    m=max(sum(x*n for x,n in row)/N for row in G)
    # retain all rows unless stochastic dominance permits removing one
    def dominates(U,V):
        a=j=0
        for x,n in reversed(V):
            while j<len(U) and U[-j-1][0]>=x:
                a+=U[-j-1][1]
                j+=1
            a-=n
            if a<0:return False
        return True
    R=[]
    for u in sorted(G,reverse=True):
        if not any(dominates(h,u) for h in R):
            R=[h for h in R if not dominates(u,h)]
            R.append(u)
    assert all(any(dominates(h,u) for h in R) for u in G)
    return H,m,tuple(R)
def coeff(j,i,t,point=None):
    U,Z,K=end.pair(j)
    a=U+K*t
    c=Z+K/t
    assert min(a,c)>0
    if a<=c:a=c
    if i==1:return a-c,c
    assert i==2
    if point is None:point=F('.01125')
    return (a-c)**2/N,c*(point+(a-c)/N)
def proposed(rows,a,b):
    p,q=float(a),float(b)
    def value(row):
        y=[(float(z),n) for z,n in row]
        l=q*y[-1][0]
        h=(p+q)*y[-1][0]
        for _ in range(44):
            m=(l+h)/2
            if m>q*y[-1][0] and p*sum(n*z/(m-q*z) for z,n in y)<N:h=m
            else:l=m
        return h
    return max(value(row) for row in rows)
def valid(group,d,a,b):
    assert min(a,b)>=0
    return all(d>b*row[-1][0] and a*sum(m*z/(d-b*z) for z,m in row)<N for row in group)
def spectral(group,i,j,point=None):
    Ts=[F(u,16) for u in range(1,145)]+[F(u,2) for u in range(19,65)]
    def guess(t):
        return proposed(group,*coeff(j,i,t,point))
    v,t=min((guess(t),t) for t in Ts)
    a,b=coeff(j,i,t,point)
    d=ceil_grid(F(v)*F(1000000001,1000000000))
    while not valid(group,d,a,b):
        d=ceil_grid(d*F(1000001,1000000))
    return d,t
@lru_cache(None)
def read(i,l,v,j):
    H,m,R=reduced(i,l,v)
    d,t=spectral(R,i,j)
    return (root(d,2),root(H,2),root(m,2)),t
def build():
    out={}
    for i,l,v in [(1,3,0),(1,4,0),(2,3,0),(1,4,56)]:
        H,m,R=reduced(i,l,v)
        print('shape, rows and reduced',i,l,v,len(groups(i,l,v)),len(R),'norm and mean',float(up(H)),float(up(m)),flush=True)
        for j in [i-1,2+i-1,4+i-1,6+i-1,8]:
            val,t=read(i,l,v,j)
            print(j,*map(float,val),'t',float(t),flush=True)
            out[f'{i},{l},{v},{j}']=[str(x) for x in (*val,t)]
    return out
def check():
    profiles=json.loads((here/'readpair.json').read_text())
    assert len(profiles)==20
    for i,l,v in [(1,3,0),(1,4,0),(2,3,0),(1,4,56)]:
        H,m,R=reduced(i,l,v)
        for j in [i-1,2+i-1,4+i-1,6+i-1,8]:
            a,x,y,t=map(F,profiles[f'{i},{l},{v},{j}'])
            assert min(a,x,y,t)>0 and x*x>=H and y*y>=m
            assert valid(R,a*a,*coeff(j,i,t))
if __name__=='__main__':
    check()
    print('PASS exact pair-label histograms and 20 rank-one estimates')

