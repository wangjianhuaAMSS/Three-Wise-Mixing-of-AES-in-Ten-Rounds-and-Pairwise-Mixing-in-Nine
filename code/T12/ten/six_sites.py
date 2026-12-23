"""Collision bounds when precisely six byte sites are active."""
from itertools import combinations
from math import comb
from fractions import Fraction as F
from functools import lru_cache
from collections import Counter
from marked_column import q,inv,rot,st,v,cc,fa,placement

def mul(a,b):return st.o.c.mt[a][b]
def mix(i,j):return (2,3,1,1)[(j-i)%4]
def det(a,b):return mul(a[0],b[1])^mul(a[1],b[0])

def generator(J,K):
    Z=[i for i in range(4) if i not in K]
    def minor(u):
        if not Z:return 1
        if len(Z)==1:return mix(Z[0],u[0])
        return det(*[tuple(mix(i,j) for j in u) for i in Z])
    vectors=[]
    for k in (0,1):
        free=J[k:1+k]+J[2:]
        a=[0]*4
        for i in free:a[i]=minor([j for j in free if j!=i])
        b=[0]*4
        for i in range(4):
            for t in J:b[i]^=mul(mix(i,t),a[t])
        assert all(b[i]==0 for i in Z)
        vectors.append(tuple(a[i] for i in J)+tuple(b[i] for i in K))
    R=list(zip(*vectors))
    assert all(det(x,y) for x,y in combinations(R,2))
    return R

@lru_cache(None)
def overlap():
    def lin(u):return u^rot(u,1)^rot(u,2)^rot(u,3)^rot(u,4)
    hit=set()
    for t in range(2,q):
        z=Counter((inv[x]^inv[x^1],inv[x]^inv[x^t]) for x in range(q))
        for (a,b),w in z.items():
            if w==4:
                for r in range(1,q):hit.add((lin(mul(a,r)),lin(mul(b,r))))
    assert len(hit)==510
    for h,m,top in ((3,3,1),(4,2,2)):
        count=0
        for J in combinations(range(4),h):
            for K in combinations(range(4),6-h):
                R=generator(J,K)
                s,t=h,h+1
                a=[det(r,R[s]) for r in R]
                b=[det(r,R[t]) for r in R]
                freq=Counter()
                for i in range(h):
                    for x,y in hit:
                        u,v=mul(x,inv[a[i]]),mul(y,inv[b[i]])
                        if m==2 or mul(a[-1],u)==mul(b[-1],v):
                            freq[u,v]+=1
                assert max(freq.values(),default=0)<=top
                count+=1
        print('PASS simultaneous marks h, lines, placements, maximum',h,m,count,top)

def weights(h,m,p,full):
    a=4**p-1
    if m==0:
        if h==2:return (256 if p==1 else 268)**2
        over=cc.count((h,0,0,0),h-2,(h-2,)*3,p)*q**(p*h)
        if full:return over
        # No path can have all h marks. A fixed pair determines the
        # path, so when h=4 at most one triple can occur.
        val=cc.triple*q**3
        if h==3:return min(over,val+3*a*q+3*a*a)
        return min(over,val+4*a*316+6*a*a+a**3)
    if m==1:
        high=(1+a)**h-1-h*a if full else (0 if h==2 else comb(h,2)*a*a+(a**3 if h==4 else 0))
        return 520+4*h*a+high
    if h==3 and m==3:return 13+3*a
    # For h=4,m=2 there are <=20 unweighted paths by adjacent_bytes.
    if h==4 and m==2:return 20+4*a+2*a*a
    if not full:return (q if m==2 else 13)+h*a+(a*a if h==3 else 0)
    if m==2:return q-4+4**(p*h)
    assert m==3 and h==2
    return 9+4**(p*h)

def single(h,b,full):
    k=len(b)
    assert h+k==6
    j=b.count(0)
    m=k-j
    mass,sq=[weights(h,m,p,full) for p in (1,2)]
    d,e=v.t2,fa.off
    diag=d**j*sq
    off=e**j*mass**2
    if m<=1 and j:
        # Two distinct paths agree on at most one joint position.
        # The collision term there uses a conditional mass or count.
        cap=(q-4+4**h) if not m else 4**h
        num=q if not m else 4
        off+=j*d*e**(j-1)*min(num*sq,cap*mass)
    return v.p2**m*(diag+off)/q**(2*h)

def gram(h,b):
    # Specifying all h marks determines the output type AND placement.
    a=single(h,b,True)
    u=min(a,single(h,b,False))
    return a+(placement(b)-1)*u

def update(data):
    overlap()
    orig,T,H,W,R=data
    table={a:row.copy() for a,row in orig.items()}
    for h in (2,3,4):
        row=table[(0,)*h]
        for b,x in row.items():
            if len(b)+h==6:row[b]=min(x,gram(h,b))
    T={a:min(t,sum(table[a].values())) for a,t in T.items()}
    old=W
    W={h:max(x for a,x in T.items() if len(a)>=h) for h in W}
    for h in W:
        print('marked h, T x 2^64, ratio',h,float(W[h]*2**64),float(W[h]/old[h]))
    return table,T,H,W,R
