"""Diagnostic for the algebraic identities. Does not certify any AES-specific bound.

Use an eight-letter alphabet and exact arithmetic in a prime field so that
unprojected vectors can be stored explicitly. The two implementations use
different state representations. Direct checks include the stationary mass,
each choice of projected positions, and all two-graph identities by shape.
"""
import numpy as np
from itertools import combinations, product
from math import isqrt
from functools import lru_cache

p=65521
q=8
assert all(p%i for i in range(2,isqrt(p)+1))
def inv(t):return pow(int(t),-1,p)
def root(t):return next(i for i in range(1,p) if i*i%p==t)
b=root(q)
Q=q-1
# All dense dot products have at most 4096 terms between reduced residues.
assert q**4*(p-1)**2<2**63
def mul(a,b):
    out=0
    while b:
        if b&1:out^=a
        a=(a<<1)^(11 if a&4 else 0)
        b>>=1
    return out
times=np.array([[mul(i,j) for j in range(q)] for i in range(q)],dtype=np.int64)
inverse=[0]+[next(y for y in range(1,q) if mul(x,y)==1) for x in range(1,q)]
M=np.array([[inverse[i^j] for j in range(4)] for i in range(4,8)])
points=np.array(list(product(range(q),repeat=4)),dtype=np.int64)
def mix(G):
    return np.bitwise_xor.reduce(times[points[:,None,:],G[None,:,:]],axis=2)
def flat(A):
    return A@np.array([q**j for j in reversed(range(A.shape[1]))],dtype=np.int64)
direct=np.hstack([points,mix(M)])
dual=np.hstack([mix(M.T),points])
index=flat(direct[:,4:])
back=np.argsort(index)
def mds():
    for g in direct,dual:
        for S in combinations(range(8),4):
            assert len(np.unique(flat(g[:,S])))==q**4

I=np.eye(q,dtype=np.int64)
zero=I[0]
c=np.full(q,inv(b),dtype=np.int64)
u=(1-zero)*inv(root(Q))%p
E=np.outer(zero,zero)
C=np.outer(u,u)%p
J=(I-E-C)%p
F=(1-2*(times&1))*inv(b)%p
sigma=q*inv(Q)%p
assert np.array_equal(F@F%p,I)
assert np.array_equal(F@J%p,J@F%p)
assert np.array_equal(u,root(Q)*inv(Q)%p*(b*c-zero)%p)
assert np.array_equal((E+C)%p,sigma*((E+np.outer(c,c)-(np.outer(c,zero)+np.outer(zero,c))*inv(b))%p)%p)
# A non-symmetric doubly stochastic kernel fixing zero. The integer weights
# give a common denominator 7. Each component is an actual permutation.
K=(I+2*I[[0,4,3,5,6,2,7,1]]+4*I[[0,6,4,7,3,2,1,5]])*inv(7)%p
R=(K-E-C)%p
assert not np.array_equal(R,R.T)
assert np.array_equal(R,K@J%p) and np.array_equal(R,J@K%p)
pi=np.full(q**4,inv(q**4-1),dtype=np.int64)
pi[0]=0

def prodvec(v):
    out=np.ones(1,dtype=np.int64)
    for u in v:out=np.outer(out,u).ravel()%p
    return out

def tensor(mats,x):
    z=x.reshape((q,)*len(mats))
    for j,U in enumerate(mats):
        z=np.tensordot(U,z,axes=(1,j))%p
        z=np.moveaxis(z,0,j)
    return z.ravel()

def layer(v):
    return tensor([K]*4,v[back])
def A(v):
    return (layer(v)-pi*(v.sum()%p))%p

def grouped(v):
    # Dynamic program in the number of J factors, with no support split.
    z={0:v}
    for k in range(4):
        res={}
        for i,x in z.items():
            for add,B in ((0,(E+C)%p),(1,J)):
                w=x.reshape((q,)*4)
                y=np.moveaxis(np.tensordot(B,w,axes=(1,k)),0,k).ravel()
                res[i+add]=(res.get(i+add,0)+y)%p
        z=res
    return z

def H(v):
    z=grouped(v)
    return (z[3]+z[4])%p
def P(v):return (v-H(v))%p
def walk():
    for src in ((1,0,0,0),(0,2,0,7),(0,2,4,6),(1,2,3,4)):
        init=prodvec([I[i] for i in src])
        obs=tensor([K]*4,init)
        f2=(obs-pi)%p
        f4=A(f2)
        f8=(layer(layer(layer(obs)))-pi)%p
        assert np.array_equal(f8,A(A(f4)))
        variants=[A(P(A(P(f4)))),A(H(A(f4))),A(P(A(H(A(f2)))))]
        assert np.array_equal(f8,sum(variants)%p)
        assert np.array_equal(A(H(A(f2))),layer(H(layer(obs))))
        sections=[np.zeros_like(f8) for _ in range(5)]
        for choices in product(range(3),repeat=4):
            piece=tensor([(E,C,J)[k] for k in choices],f8)
            j=choices.count(2)
            sections[j]=(sections[j]+piece)%p
        assert all(np.array_equal(sections[i],z) for i,z in grouped(f8).items())
        assert np.array_equal(f8,sum(sections)%p)
        assert all(z.sum()%p==0 and z[0]==0 for z in variants)

# Side of a graph with a fixed set of marked, unrestricted (c) and
# zero (e) coordinates. Test vectors range in J for the open endpoints.
@lru_cache(None)
def external(left,i,a):
    v=[]
    for k in range(i):
        z=(np.arange(q,dtype=np.int64)+1+k+4*int(left))**(k+1)
        v.append(J@(z%p)%p)
    v+=[c]*a+[zero]*(4-i-a)
    return tuple(v)

def side(left,l,i,a,m):
    # A direct implementation on all q^4 states.
    out=external(left,i,a)
    h=prodvec(out)
    up=tensor([K.T]*4,h)[index] if left else layer(h)
    fixed=prodvec([c]*m+[zero]*(4-l-m))
    before=up.reshape(q**l,-1)@fixed%p
    actual=tensor([J]*l,before)
    n=l+i
    d=n+a+m-4
    if min(d,n-d)<=0:
        assert not actual.any()
        return actual,None,None
    alt=int(2*d>n)
    s=min(d,n-d)
    # Second implementation by a punctured and shortened primal or dual graph.
    ends=['open']*i+['c']*a+['z']*(4-i-a)
    middle=['open']*l+['c']*m+['z']*(4-l-m)
    labels=middle+ends if left else ends+middle
    g=(dual if alt else direct)
    take=np.ones(len(g),dtype=bool)
    for k,typ in enumerate(labels):
        if typ==('c' if alt else 'z'):take&=g[:,k]==0
    cols=g[take]
    assert len(cols)==q**s
    mid=cols[:,:l] if left else cols[:,4:4+l]
    ext=cols[:,4:4+i] if left else cols[:,:i]
    assert len(np.unique(flat(mid)))==len(cols)
    basis=F if alt else I
    val=np.full(len(cols),pow(b,n-4-s,p),dtype=np.int64)
    for z in range(i):
        test=R.T@out[z]%p if left else out[z]
        val=val*(basis@test%p)[ext[:,z]]%p
    coeff=np.zeros(q**l,dtype=np.int64)
    coeff[flat(mid)]=val
    recovered=tensor([((J if left else R)@basis)%p]*l,coeff)
    assert np.array_equal(recovered,actual),(left,l,i,a,m,s,alt)
    return actual,coeff,alt

def graphs():
    count=live=0
    modes=set()
    for l in (2,3,4):
        slots=range(3 if l==2 else 5)
        # Enumerate numbers of open and constant endpoints and all middle
        # constant counts. This also includes the vanishing cases.
        params=[(i,a,m) for i in slots for a in range(5-i) for m in range(5-l)]
        L=[side(True,l,*z) for z in params]
        S=[side(False,l,*z) for z in params]
        for left,right in product(L,S):
            actual=int(left[0]@right[0])%p
            count+=1
            if left[2] is None or right[2] is None:
                assert actual==0
                continue
            lmat=F if left[2] else I
            rmat=F if right[2] else I
            kernel=(lmat@R%p)@rmat%p
            y=tensor([kernel]*l,right[1])
            assert int(left[1]@y)%p==actual
            modes.add((l,left[2],right[2]))
            live+=1
    assert len(modes)==12
    print('PASS',count,'two-graph tests,',live,'nondegenerate,',len(modes),'orientations')

if __name__=='__main__':
    if not __debug__:raise RuntimeError
    mds()
    walk()
    graphs()
    print('PASS algebraic diagnostic on an eight-letter example. No numerical estimate for AES is used or obtained.')
