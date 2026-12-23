"""Column estimates for the projected distribution."""
from fractions import Fraction as F
from math import comb
from itertools import permutations,product,combinations
from collections import Counter
import numpy as np
import ten as old
import ten_pair as tp
import certificate as c
import optimize as b
import refine as r
import sources as s

N,M,Q,D,P=old.N,old.M,old.Q,old.D,old.P
A=F('0.0001631')
B=F(346,2**40)
T=F('4.35')/2**42
PT=F('.80')/2**29
RHO=F('1.35e-19')
SIGMA=F('2.31e-18')
L=Q**2

def spectral():
    # Orthogonal +/- transform, with intermediate entries at most 256.
    I=c.inv
    moments=[]
    high=0
    for t in range(1,256):
        x=np.bincount([(I[u]^I[u^1])+256*(I[u]^I[u^t]) for u in range(256)],
                      minlength=65536).astype(np.int64)
        for j in range(16):
            y=x.reshape(-1,2,2**j)
            a,h=y[:,0].copy(),y[:,1].copy()
            y[:,0],y[:,1]=a+h,a-h
        assert x[0]==256 and abs(x).max()==256
        # On a line there are nonzero masks constant on the line.
        if t>1:high=max(high,int(abs(x[1:]).max()))
        moments.append(F(int((x**4).sum()),256**4))
    print('byte fourth Walsh moments, line / distinct',moments[0],max(moments[1:]))
    g=F(145,100)
    h=F(14,5)
    assert max(moments[1:])<g**4 and moments[0]<(g*h)**4 and 16<g*h**3
    avg=sum(comb(4,k)*(h**3-1)**k*s.moment(k+1) for k in range(4))
    v=(g**4*avg)**4
    assert v<4500 and high==64
    print('PASS nonconstant byte masks on distinct triples, maximum',high,'/256')
    return v

def slope():
    # Check every relative multiplier for the mixed projection.
    slopes=set()
    for v in range(4):
        for i,j,k in permutations(range(4),3):
            for a,d in permutations(range(4),2):
                def q(t):
                    return c.mt[s.coeff(v,t,d)][c.inv[s.coeff(v,t,a)]]
                slopes.add(c.mt[q(k)^q(i)][c.inv[q(k)^q(j)]])
    assert len(slopes)==36 and not {0,1}&slopes
    x=np.arange(256,dtype=np.int64)
    S=np.array([z^tp.rot(z,1)^tp.rot(z,2)^tp.rot(z,3)^tp.rot(z,4)^99 for z in c.inv],dtype=np.int64)
    diff=S[x[None,:]^x[:,None]]^S
    assert set(S)==set(range(256))
    # Which ratios can raise the second-layer collision count to 268?
    bad=[]
    for t in range(2,256):
        freqs=Counter(zip(diff[1],diff[t]))
        energy=sum(m*m for m in freqs.values())
        assert energy in (256,268)
        if energy==268:bad.append(t)
    assert bad==[188,189]
    p,q=[np.array(list(c.mt[j]))[diff] for j in bad]
    hits=max(int(((p[a]==diff)|(q[a]==diff)).sum(axis=1).max()) for a in range(1,256))
    assert hits==9
    assert (F(268*256**4+(hits+12)*(268**4-256**4),65536**5)
            + F(25,65536)**4)<T
    print('PASS exceptional ratios',bad,'maximum first-layer count',hits)
    peak=0
    for j in sorted(slopes):
        p=np.array(list(c.mt[j]),dtype=np.int64)[diff[1:]]
        for a in range(1,256):
            v=(diff[a]^p)+256*x[:255,None]
            y=np.bincount(v.ravel(),minlength=255*256).astype(np.int64).reshape(255,256)
            y[a-1]=0
            peak=max(peak,int((y*y).sum(axis=1).max()))
    assert peak==638 and 520<peak
    print('PASS all 36 mixed slopes, maximum collision count',peak)
    return (s.upper_sqrt(F(peak,65536))+F(1,64))**8

def operators(full):
    R=c.make_matrix()
    if full:
        c.certify(1,R,r.BYTE,F('.00058'))
        c.certify(4,R,F('.00058'),F('1.4e-13'))
        r.local(R)
        r.global_ops(c.ranklist(R,4))
    # Use the exact elementary pair bound 18/256 from ten-round notes.
    u=b.LOCAL.copy()
    u.update({(0,0):F('.000096'),(0,1):0,(0,2):F('.014'),(0,3):F('.177')})
    u=b.strengthen(R,1,u,{(1,1):'.0039',(1,2):'.09'},True)
    b.comparison(u,F(18,256),A)
    p=r.schatten(2,F(8383,8192),u,F(18,256))
    w=b.GLOBAL.copy()
    w.update({(0,4):4*p/65536/A**4,(1,3):F('.00037'),(2,2):F('.0003'),
              (0,2):F('2e-11')*r.A/A,(0,3):F('4e-7')*r.A/A})
    b.comparison(w,A,SIGMA)
    u=b.LOCAL.copy()
    u.update({(0,2):F('.0042'),(0,3):F('.111')})
    b.comparison(u,r.BYTE,A)
    allcaps=b.LOCAL.copy()
    allcaps.update({(0,2):F('.014'),(0,3):F('.177')})
    hs=r.schatten(5,F(1045181,4096),allcaps,r.BYTE)
    w=b.GLOBAL.copy()
    w.update({(0,2):F('2.5e-13'),(0,3):F('1.36e-8')*r.A/A,(1,2):F('1e-12'),
              (0,0):F('5e-23'),(1,3):F('4e-8'),(2,2):F('4e-8'),(0,4):24*hs/Q/A**4})
    b.comparison(w,A,RHO)

def bound(full=False):
    operators(full)
    old.peak(PT)
    b.mds(c.make_matrix())
    assert P==s.moment(5) and P>=s.moment(2)**4
    assert b.pair_source(256,r.BYTE,F(1,64),F(520,65536))<B
    d=F(268,65536)
    assert b.triples(256,r.BYTE,F(1,64),F(520,65536),d,2)<T
    H4=spectral()
    H=slope()
