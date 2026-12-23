"""Projected moments of the common-label line on any shortened layout."""
from shift_mom import *
from shift_table import run_one,check_rows
from itertools import combinations_with_replacement,permutations
from collections import defaultdict,Counter
from math import factorial
T=2**42
W0=2**32
@lru_cache(None)
def read_table(f):
    rows=run_one(f)
    check_rows(rows,f)
    D={}
    for _,i,j,g,m,z,l,a,d0,u,_ in rows:
        if not g:mask=z
        else:mask=2*z+1
        if f:
            key=l,int(i!=j),mask,g
            D[key]=max(D.get(key,0),root(F(a,2**(18*l)),l))
        else:
            for t,x in ([(2,u)] if i!=j else [(0,a),(1,d0)]):
                key=l,t,z.bit_count(),g,m
                D[key]=max(D.get(key,0),root(F(x,2**(14+18*(4 if l==2 else l))),4 if l==2 else l))
    return D

@lru_cache(None)
def back_one(l,s,I,t):
    assert I&s==I
    j=I.bit_count()
    if j>1:return back_multi(l,t,s.bit_count()-j,j)
    a=I.bit_length()-1 if I else 0
    return read_table(1)[l,t,((s>>a)|(s<<(4-a)))&15,j]
def order(row):
    return factorial(len(row))//prod(factorial(x) for x in Counter(row).values())
@lru_cache(None)
def lane(l,x,c):
    r=x.bit_count()
    out=[(0,W0)]
    for v in range(1,x+1):
        if v&x!=v:continue
        h=v.bit_count()
        d=c-r+h
        if d>0:out.append((v,ceil(W0*root(k**(l*d-h),l))))
    return out
@lru_cache(None)
def choices(l,R):
    H=defaultdict(list)
    for C in product(*(range(max(r,1)) for r in R)):
        if sum(C)>4:continue
        key=tuple(sorted((r,c) for r,c in zip(R,C) if c))
        H[key].append(C)
    return H

def weight(l,R,n,key):
    return sum(prod(comb(int(u),l-v+h) for v,h,u in zip(R,C,n) if h) for C in choices(l,R)[key])
def projected(l,rows,M):
    pos=tuple(sum(((u>>a)&1)<<i for i,u in enumerate(rows)) for a in range(4))
    R=tuple(u.bit_count() for u in pos)
    D={}
    for key,cs in choices(l,R).items():
        v=0
        for C in cs:
            for (a,A),(c,B1),(g,G),(d1,D1) in product(*(lane(l,x,h) for x,h in zip(pos,C))):
                at=(a,c,g,d1)
                h=D.get(at)
                if h is None:
                    r=s=1
                    for i,w in enumerate(rows):
                        z=((a>>i)&1)|(((c>>i)&1)<<1)|(((g>>i)&1)<<2)|(((d1>>i)&1)<<3)
                        t,u=M[w,z]
                        r*=t
                        s*=u
                    h=r+3*s
                    D[at]=h
                v+=h*A*B1*G*D1
        yield key,v

@lru_cache(None)
def bounds(l):
    M={(s,a):tuple(ceil(T*back_one(l,s,a,t)) for t in (0,1)) for s in range(1,16)
       for a in range(s+1) if s&a==a}
    out=defaultdict(Counter)
    for rows in combinations_with_replacement(range(1,16),l):
        R=tuple(sorted(sum((u>>i)&1 for u in rows) for i in range(4)))
        m=order(rows)
        for key,v in projected(l,rows,M):
            out[R][key]+=v*m
    return {r:{key:F(v*prod(comb(l,i-j) for i,j in key),T**l*W0**4*b**sum(j for _,j in key)) for key,v in H.items()} for r,H in out.items()}

if __name__=='__main__':
    for l in (3,4):
        H=bounds(l)
        print(l,len(H),float(sum(v[()] for v in H.values())))
        for R in [(l,)*4,(l-1,l-1,l,l)]:
            print(R,[(key,round(float(v/H[R][()]),10)) for key,v in H[R].items()])

