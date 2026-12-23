"""Spectral restrictions of the mixed line on its exact physical supports."""
from backone import *
from math import prod,isqrt
from collections import Counter
def root3(x):
    if not x:return F(0)
    v=(x.numerator<<300)//x.denominator
    y=1<<((v.bit_length()+2)//3)
    while 1:
        z=(2*y+v//(y*y))//3
        if z>=y:break
        y=z
    assert y**3<=v<(y+1)**3
    return F(y+1,2**100)
@lru_cache(None)
def pieces(f=1,adj=1):
    P,L=at(f,adj)
    H=P.T@P
    assert (H%1024==0).all()
    G=H//1024-64
    assert abs(G).max()<=66 and 66**4*B**2<2**63
    t={}
    for j in range(4):
        U=[G[np.ix_(mt[r[0],1:]-1,mt[r[j],1:]-1)] for r in L]
        for h in range(1,5):
            den=B**2*64**h
            shift=F(2*(-1)**h*Q+k**h,Q**2)
            for S in combinations(range(4),h):
                A=P.T@np.prod([U[r] for r in S],axis=0)@P
                # Upward rounding of the absolute value on a 2^-23 grid.
                g=den//2**23
                assert g*2**23==den and abs(shift)<F(1,2**23)
                Y=(abs(A)+g-1)//g+1
                t[j,S]=Y
    return t
@lru_cache(None)
def read(l,f=1,adj=1):
    H=pieces(f,adj)
    d={}
    R=up if l==2 else root3 if l==3 else lambda x:up(up(x))
    for j in range(4):
        for h in range(1,5):
            V=[]
            for S in combinations(range(4),h):
                Y=H[j,S]
                z=(Y**l).sum(1) if int(Y.max())**l*k<2**63 else (Y.astype(object)**l).sum(1)
                V.append(z.astype(object))
            val=F(int(sum(V).max()),len(V)*2**(23*l))
            d[bool(j),h]=max(d.get((bool(j),h),F(0)),R(val))
    return d
@lru_cache(None)
def spectrum(l,f=1,adj=1):
    d=read(l,f,adj)
    counts=Counter()
    for masks in product(range(1,16),repeat=l):
        h=tuple(sorted(t.bit_count() for t in masks))
        r=tuple(sorted(l-sum((m>>a)&1 for m in masks) for a in range(4)))
        counts[r,h]+=1
    D=Counter()
    for (r,h),n in counts.items():
        D[r]+=n*sum(c*prod(d[e,i] for i in h) for e,c in enumerate((1,3)))
    return D
def elem(r):
    return [sum(prod(t) for t in combinations(r,h)) for h in range(5)]+[r.count(2)]
if __name__=='__main__':
    z=spectrum(3)
    print('sum',float(sum(z.values())))
    for g,v in z.most_common():print(g,float(v),elem(g))

