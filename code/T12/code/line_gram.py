"""Coarse-to-star single-difference Gram with the adjacent AES DDT included."""
from fractions import Fraction as F
from itertools import combinations
from functools import lru_cache
import numpy as np
import certificate as c
from ten_pair import ddt,rot
import optimize as opt

q=256
a=F(18,q)
G=range(4)
masks=[x for k in range(5) for x in combinations(G,k)]
d=255*65536//4
mt=np.array([list(row) for row in c.mt],dtype=np.int64)

def field_sum(items):
    z=0
    for w in items:z^=w
    return z

def mc(rev):
    row=[(14,11,13,9),(2,3,1,1)][rev]
    return [[row[(j-i)%4] for j in G] for i in G]

def det(M,I,J):
    assert len(I)==len(J)
    if not I:return 1
    return field_sum(c.mt[M[I[0]][b]][det(M,I[1:],J[:h]+J[h+1:])]
                     for h,b in enumerate(J))

def byte(rev):
    # H on the field, its Walsh representation and the two cross terms.
    W=1-2*(mt&1)
    assert np.array_equal(W@W,q*np.eye(q,dtype=np.int64))
    C=np.array(ddt(c.inv),dtype=np.int64)
    assert np.array_equal(C,C.T) and np.max(C[1:])==4
    H=255*(C@C)
    H[1:,1:]-=65536
    H[0,0]=0
    if rev:
        P=[x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4) for x in range(q)]
        assert sorted(P)==list(range(q))
        r=np.argsort(P)
        H=H[np.ix_(r,r)]
    matrices={}
    for i in (0,1):
        for j in (0,1):
            X=W@H if i else H
            if j:X=X@W
            den=(4 if i==j else 1)*16**(i+j)
            assert not (X%den).any()
            matrices[i,j]=Y=X//den
            assert abs(Y).max()<=17000 and not Y[0].any() and not Y[:,0].any()
    assert 17000**3*256**2<2**63
    return matrices

def star(t,rev,verify=None):
    M=mc(rev)
    H=byte(rev)
    @lru_cache(None)
    def inner(p,r,s):
        X=H[p]
        v=1
        for i,j in zip(r,s):
            v=v*X[np.ix_(mt[i],mt[j])]
        return int(v.sum())

    def line(I,T,J,h):
        # h independent restrictions left on t variables.
        dual=int(t==3 and h==1)
        if dual:
            coeff=[det(M,I,J+(k,)) for k in T]
        else:
            coeff=[det(M,I,J+tuple(j for j in T if j!=k)) for k in T]
        assert all(coeff)
        r=tuple(c.mt[c.inv[coeff[0]]][b] for b in coeff)
        if verify:verify(I,T,J,dual,r)
        return dual,r

    V=[[F(0) for _ in masks] for _ in masks]
    for T in combinations(G,t):
        for B in masks:
            if set(T)&set(B):continue
            atoms=[]
            for i,I in enumerate(masks):
                for J in masks:
                    h=len(I)-len(J)
                    if not 0<h<t or not set(J)<=set(B):continue
                    dual,r=line(I,T,J,h)
                    atoms.append((i,dual,r,(-1)**(len(B)-len(J))*16**dual))
            for i,p,r,x in atoms:
                for j,h,s,y in atoms:
                    V[i][j]+=F(x*y*inner((p,h),r,s),255**len(B)*(d if p==h else 4*d)**t)
    return V

def certify():
    W=[[q**(4-len(set(I)|set(J))) for J in masks] for I in masks]
    for M in map(mc,(0,1)):
        for I in masks:
            for J in masks:
                if len(I)==len(J):assert det(M,I,J)
    for i in G:
        for j in G:
            assert field_sum(c.mt[mc(0)[i][k]][mc(1)[k][j]] for k in G)==int(i==j)
    caps={(0,0):F('.000096'),(0,1):0,(1,1):F('.0039'),(1,2):F('.09')}
    for t in (2,3):
        cap=0
        for rev in (0,1):
            V=star(t,rev)
            assert not any(V[0]) and not any(V[-1])
            b=F({(2,0):5747,(2,1):5650,(3,0):4503,(3,1):4503}[t,rev],10**8)
            opt.positive([[b*b*x-y for x,y in zip(u,v)] for u,v in zip(W,V)])
            print('PASS coarse with byte t,reverse,cap x 10^6',t,rev,float(b*10**6),flush=True)
            cap=max(b,cap)
        caps[0,t]=cap/a**t
    result=F('.0001462')
    opt.comparison(caps,a,result)
    return result

if __name__=='__main__':
    if not __debug__:raise RuntimeError
    print('PASS line Gram',float(certify()))
