"""Additional rank and overlap checks for separate starting profiles."""
from itertools import combinations,permutations
from fractions import Fraction as F
from functools import lru_cache
from marked_column import inv,rot,st,v,q,P,sqrt
from certificate import mt
from sources import coeff
from axis_atoms import np
from cross_prefix import T0,B

@lru_cache(None)
def planes():
    checks=0
    for i,j,k in permutations(range(4),3):
        for w in range(4):
            for I in combinations(range(4),3):
                det=0
                for a,b,c in permutations(I):
                    x=inv[coeff(w,i,a)]
                    y=inv[coeff(w,j,b)]
                    z=inv[coeff(w,k,c)]
                    det^=mt[mt[x][y]][z]
                assert det!=0
                checks+=1
    assert checks==384
    print('plane reciprocal minors',checks)
    return max(P**2,T0*sqrt(B),sqrt(T0**3))

@lru_cache(None)
def equal():
    # For two equal inputs, the row supports entering every possible
    # zero event are the same. Count scaled collisions within this row.
    x=np.arange(q)
    S=np.array([u^rot(u,1)^rot(u,2)^rot(u,3)^rot(u,4) for u in inv])
    Y=S[x[None,:]^x[:,None]]^S[None,:]
    m=max(144,5+3*36)
    seen=0
    for i in range(1,q):
        for j in range(i+1,q):
            if j>=(i^j):continue
            seen+=1
            code=q*Y[i]+Y[j]
            row=np.bincount(code,minlength=q*q)
            n=int(row[code].sum())
            for t in (2,3,140):
                a=np.array(list(mt[t]))
                n+=int(row[q*a[Y[i]]+a[Y[j]]].sum())
            m=max(m,n)
    assert seen==10795 and m==275
    for i,j in combinations(range(4),2):
        ratios=[mt[coeff(0,i,k)][inv[coeff(0,j,k)]] for k in range(4)]
        assert len(set(ratios))==4
        if 1 in ratios:
            assert {min(r,inv[r]) for r in ratios}=={1,2,3,min(140,inv[140])}
    print('plane shared row, representatives and total',seen,m)
    return F(m,4*q*q)

@lru_cache(None)
def short_three():
    # If two output positions are zero, all three first responses are
    # scaled versions of one variable. Check where all three marks fit.
    import six_sites as ss
    from collections import Counter
    H=set()
    def lin(x):return x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4)
    for t in range(2,q):
        w=Counter((inv[x]^inv[x^1],inv[x]^inv[x^t]) for x in range(q))
        for (a,b),u in w.items():
            if u==4:
                for r in range(1,q):H.add((lin(mt[r][a]),lin(mt[r][b])))
    assert len(H)==510
    counts=Counter()
    for I in combinations(range(4),3):
        for i,j in combinations(range(4),2):
            t=[ss.det((ss.mix(i,a),ss.mix(i,b)),(ss.mix(j,a),ss.mix(j,b))) for a,b in combinations(I,2)]
            subsets=[{(mt[inv[c]][u],mt[inv[c]][v]) for u,v in H} for c in t]
            n=len(set.intersection(*subsets))
            if n:assert len(set(t))==1
            counts[n]+=1
    assert counts=={0:20,510:4}
    print('plane three-mark short supports',counts)
    return [(25,292)]*4+[(84,356),(316,4348)]

def short_moment(p):
    # For the five supports without simultaneous marks, increments
    # over the number of paths are at most 16^p + 4^p.
    import marked_column as m
    total=0
    for b,c in short_three():
        u=b+(4**(3*p) if b==316 else 16**p+4**p)
        diag=b*(q-4+4**p)**2+u*q**2
        off=F(p,2)*91**(p-2)*25*b*b
        total+=(diag+off)/q**(5*p)
    return min(total,m.short(3,p))

def tighten(data,moments):
    import marked_column as m
    tab,T,H,W,R=data
    V,V6=moments
    a=(0,0,0)
    b=(0,0)
    row=tab[a].copy()
    d,e=v.t2,m.fa.off
    E=sum((d**2*c+e**2*k*k)/q**6 for k,c in short_three())
    row[b]=min(row[b],E)
    tab=dict(tab)
    tab[a]=row
    T,H,V=T.copy(),H.copy(),V.copy()
    T[a]=min(T[a],sum(row.values()))
    def reg(p):return sum(m.regular(a,f,x,p) for f,x in row.items() if f!=b)
    H[a]=min(H[a],(sqrt(P*short_moment(3))+sqrt(P*reg(3)))**2)
    V[a]=min(V[a],short_moment(4)+reg(4))
    def env(t):return {k:max(x for f,x in t.items() if len(f)>=k) for k in W}
    print('plane three-active T,H,V scales 64,100,120',float(env(T)[3]*2**64),
          float(env(H)[3]*2**100),float(env(V)[3]*2**120))
    return (tab,T,H,env(T),env(H)),(V,V6)

