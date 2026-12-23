"""Norm certificates for sqrt(q) diag(sqrt(w)) R. No historical tables."""
from operators import up,blocks,diag,sizes,K,masks
from pathlib import Path
import gradebounds as gb
from local import F,k,q,Q,a,b,lru_cache,np,pos,comb
from math import ceil
import json
here=Path(__file__).resolve().parent
from plan import weights
unit=weights[-1]
def upper(x,den=10**10):
    return F(ceil(x*den),den)
def root(x,den=10**10):
    return upper(up(x),den)

def positive(A):
    # Clear denominators by a single positive scalar and use fraction-free elimination.
    from math import lcm
    assert (A==A.T).all() and all(isinstance(x,(F,int)) for x in A.flat)
    den=lcm(*(x.denominator for x in A.flat))
    V=np.array([[int(t*den) for t in row] for row in A],dtype=object)
    d=1
    while len(V):
        e=V[0,0]
        assert e>0
        X=V[1:,1:]*e-np.outer(V[1:,0],V[0,1:])
        assert not (X%d).any()
        V=X//d
        d=e
@lru_cache(None)
def parts(rev):
    G=gb.coarse(rev)
    H=gb.reverse_power()*q*a**8*(diag-np.outer(sizes,sizes)*F(1,Q)) if rev else gb.top()
    return {(h,j):G[j][h-1] if j<4 else H for h,j in blocks[4:]}
@lru_cache(None)
def entry(t,h,i,j):
    v=gb.entry(t,h,i,j)[0]
    return upper(v)
@lru_cache(None)
def arrays(w):
    assert len(w)==4 and all(F(0)<t<=1 for t in w)
    x=[w[len(T)-1] for T in masks[1:]]
    left=diag
    right=np.diag([F(d,v) for d,v in zip(sizes,x)])
    C=np.array([parts(0)[h,j]*w[h-1] for h,j in blocks[4:]],dtype=object)
    B=np.array([parts(1)[h,j] for h,j in blocks[4:]],dtype=object)
    N=np.array([[upper(root(w[h-1])*entry(t,h,i,j)) for t,i in blocks] for h,j in blocks],dtype=object)
    return left,right,K,C,B,N
def test(w,ticket):
    D,Y,K,C,B,M=arrays(w)
    assert len(ticket)==19 and all(type(t)==int for t in ticket)
    c=F(ticket[0],10**6)
    p,z,r=([F(x,10**7) for x in row] for row in (ticket[1:7],ticket[7:13],ticket[13:]))
    assert 0<min(p+z)<=max(p+z)<c and 0<=min(r)<=max(r)<=1
    G=c*D-sum(A*(1/x) for A,x in zip(C,p))
    H=c*Y-sum(A*(1/x) for A,x in zip(B,z))
    X=np.diag([c]*4+[c-x for x in z])
    U=np.diag([c]*4+[c-x for x in p]+p)
    N=np.zeros((16,10),dtype=object)
    N[:10]=M
    for s in range(6):
        N[10+s,:4]=r[s]*M[4+s,:4]
        N[4+s,:4]-=N[10+s,:4]
    assert np.array_equal(N[4:10]+N[10:],M[4:]) and not N[10:,4:].any()
    for A in [np.block([[G,-K.T],[-K,H]]),np.block([[X,-N.T],[-N,U]])]:
        positive(A)
    return c
@lru_cache(None)
def bound(w):
    j=weights.index(w)
    return min(F('9.514'),test(w,json.loads((here/'endnorm.json').read_text())[j]))
if __name__=='__main__':
    for w in weights:
        print('certified',*map(float,w),float(bound(w)),flush=True)
    print("PASS 9 terminal operator norms")

