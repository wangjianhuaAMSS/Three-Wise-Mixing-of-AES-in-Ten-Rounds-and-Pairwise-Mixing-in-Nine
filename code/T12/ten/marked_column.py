"""Concentration of paths with many exceptional S-box responses.
Only used on the input side of the ten-round estimate.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,factorial
from collections import Counter
from itertools import product
import coupled_column as cc
from coupled_column import cp,fa,v,q,sqrt,st
from certificate import inv
from ten_pair import rot

P=F(3392,q**5)
PEAK=cp.PEAK

@lru_cache(None)
def scalar():
    def lin(u):
        return u^rot(u,1)^rot(u,2)^rot(u,3)^rot(u,4)
    lists=[]
    for f in [lin,lambda u:u]:
        rows=[]
        for i in range(1,q):
            r=Counter(f(inv[x]^inv[x^i]) for x in range(q))
            assert Counter(r.values())=={4:1,2:126}
            rows.append((sum(1<<x for x in r),max(r,key=r.get)))
        lists.append(rows)
    caps=Counter()
    for a,x in lists[0]:
        for b,y in lists[1]:
            same=x==y
            caps[same]=max(caps[same],(a&b).bit_count())
    assert caps=={False:82,True:75}
    # 5 marks may coincide only in the second case.
    assert max(82+15+1,75+31)*32<=P*q**5
    for d in (2,3,4):
        mass=(1+(q*v.p2-1)/8**(d-1))/q
        # Eliminate three of the 4 equations. Any mark in this
        # triple gives a second independent scalar constraint.
        val=F(8,q**3)*(mass+7*st.s.moment(3))
        assert val<P
    print('PASS scalar intersections, distinct and same marks, peak x q^5',
          caps[False],caps[True],int(P*q**5),flush=True)
    return P

def support(d,n,lines):
    # At most d degrees of freedom in pairs over GF(256).
    # All remaining equations may have an arbitrary right-hand side.
    if d==0:return F(1)
    cap=F(q**d)
    if n>d:
        if d==2:cap=min(cap,cc.triple*q**3)
        if d>=3:cap=min(cap,cc.joint4*q**(d-1))
    if n>=d and lines:
        cap=min(cap,4*q**(d-1))
        if d>=2:cap=min(cap,v.p2*q**d)
        if len(lines)>1:
            if len(set(lines))>1:cap=min(cap,q**(d-1))
            elif d>=2:cap=min(cap,16*q**(d-2))
    return cap

@lru_cache(None)
def marked(l,lines):
    # Expand ordinary weight times [1+3*mark] or [1+mark].
    # Sum the terms of degree < d, then charge higher terms to
    # the d-subsets of the marks on a single path.
    d=l-4
    m=len(lines)
    n=l-m
    assert d in (2,3,4)
    lo=F(0)
    for a in range(min(d-1,n)+1):
        for b in product((0,1),repeat=m):
            k=a+sum(b)
            if k>=d:continue
            ls=tuple(x for x,z in zip(lines,b) if not z)
            lo+=comb(n,a)*3**a*support(d-k,n-a,ls)
    rates=[F(0)]
    for i in range(l+1):
        if i<d:rates.append(F(0));continue
        r=min(n,i)
        coeff=sum(comb(r,j)*3**j*comb(i-r,t)
                for j in range(r+1) for t in range(i-r+1) if j+t>=d)
        rates.append(max(rates[-1],F(coeff,comb(i,d))))
    return tuple((lo+comb(l,d)*r)*2**m/q**l for r in rates)

def placement(b):
    return factorial(4)//(factorial(4-len(b))*factorial(b.count(0))*
                        factorial(b.count(1))*factorial(b.count(2))*factorial(b.count(3)))

@lru_cache(None)
def peak(a,b):
    l=len(a)+len(b)
    x=cp.peak(a,b)
    if l==5:return x
    return min(x,marked(l,tuple(sorted(i for i in a+b if i)))[-1])

def regular(a,b,energy,p):
    # Sum over fixed outputs y of p(y)^p. If at least i marked
    # positions coexist on a path, at most q^(l-i) outputs per
    # specified mark set and placement have to be paid separately.
    l=len(a)+len(b)
    assert l>=6 and p>=2
    top=peak(a,b)
    caps=marked(l,tuple(sorted(i for i in a+b if i)))
    result=energy*top**(p-2)
    excess=0
    for i in range(l,0,-1):
        lower=min(top,caps[i])
        excess+=placement(b)*comb(l,i)*q**(l-i)*top**2*(min(top,caps[i+1])**(p-2)-lower**(p-2))
        result=min(result,energy*lower**(p-2)+excess)
    return result

@lru_cache(None)
def short(h,p):
    # On a fixed support, pre-last-S paths have distinct values in
    # EVERY active output coordinate. Use the sharp off-diagonal
    # bound only on pairs of distinct paths.
    k=5-h
    cap=cp.peak((0,)*h,(0,)*k)*q**5
    b0=q-4+4**p
    def score(item):
        mass,sq=item
        # If the path has any initial mark, none of the final k
        # coordinates can be marked. Count all unmarked paths again.
        weighted=min(sq**(p//2) if p%2==0 else sq*4**h,
              mass+(4**(p*h)-1))
        diag=mass*b0**k+weighted*q**k
        off=F(p,2)*cap**(p-2)*5**k*mass**2
        return (diag+off)/q**(5*p)
    def sumup(rows):return sum(map(score,rows))
    val=sumup(fa.short_numerators(h))
    if h==2:val=max(val,sumup([(268,292),(36,276),(36,60),(36,60)]))
    return val

def revise(data):
    scalar()
    table,T,H0,W,R0=data
    H=H0.copy()
    V={}
    sixth={}
    prev,_=cp.moments(data)
    for a,row in table.items():
        h=len(a)
        fourth=0
        h0=h1=0
        for b,x in row.items():
            pk=peak(a,b)
            if h+len(b)==5:
                z=min(x*pk**2,cp.ap.short_four(h),short(h,4))
                h0=min(P*pk*x,P*short(h,3),fa.short(h)[2])
            else:
                z=regular(a,b,x,4)
                h1+=P*regular(a,b,x,3)
            fourth+=z
            k=a,len(b)
            sixth[k]=sixth.get(k,0)+z*pk**2
        H[a]=min(H0[a],(sqrt(h0)+sqrt(h1))**2)
        V[a]=min(prev[a],H[a],fourth)
    def env(t):
        return {h:max(x for a,x in t.items() if len(a)>=h) for h in W}
    R=env(H)
    V6={(h,b):max(sixth.get((a,b),0) for a in T if len(a)>=h)
            for h in W for b in W}
    for h in W:
        print('marked h, H x 2^100, V x 2^120, ratios',h,
              *(float(x) for x in (R[h]*2**100,env(V)[h]*2**120,R[h]/R0[h],env(V)[h]/env(prev)[h])))
    return (table,T,H,W,R),(V,V6)
