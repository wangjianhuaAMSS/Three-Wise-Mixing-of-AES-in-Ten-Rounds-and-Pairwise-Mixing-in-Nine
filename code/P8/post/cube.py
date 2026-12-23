"""Integer bases for eight vertices of an additive cube and the one-byte estimate."""
from firstmom import *
import sparse, itertools
from collections import Counter
from math import prod,factorial,isqrt

def rank(S):
    V={0}
    for i in S:V|={x^(8+i) for x in V}
    return len(V).bit_length()-1
@lru_cache(None)
def shapes():
    masks=[]
    V=set(range(8))
    out=Counter()
    for m in range(256):
        a=tuple(i for i in range(8) if m>>i&1)
        z=tuple(V-set(a))
        if any(rank(z+(i,))==rank(z) for i in a):continue
        masks.append(m)
        d=4-rank(z)
        valid=[sum(1<<(3*i) for i in b) for b in itertools.combinations(a,d) if rank(z+b)==4]
        pair={i+j for i in valid for j in valid}
        goal=2*len(a)-4*d
        assert {0:0,4:4,6:4,7:2,8:0}[len(a)]==goal
        for t in itertools.combinations(a,goal):
            target=sum((2-int(i in t))<<(3*i) for i in a)
            assert any(target-x in pair for x in pair)
            out[len(a)]+=1
    assert len(masks)==52 and out=={0:1,4:14,6:420,7:168,8:1}
    return masks
@lru_cache(None)
def groups():
    # Multiplicity before identifying equal vertex patterns.
    out=Counter()
    n=0
    for m in itertools.combinations_with_replacement(shapes(),4):
        cnt=24//prod(factorial(t) for t in Counter(m).values())
        n+=cnt
        if (m[0]|m[1]|m[2]|m[3])!=255:continue
        u,v,w,x=sorted(m,key=int.bit_count)
        ids=tuple(sorted(((u>>j)&1)|(((v>>j)&1)<<1)|(((w>>j)&1)<<2)|(((x>>j)&1)<<3) for j in range(8)))
        out[tuple(sorted(t.bit_count() for t in m)),ids]+=cnt
    assert n==52**4 and len(out)==1151
    return out
@lru_cache(None)
def weights(a):
    w=json.loads((here/'bases.json').read_text())[str(a)]
    assert len(w)==len(groups())
    result=Counter()
    for ((axis,m),count),row in zip(sorted(groups().items()),w):
        assert set(row)<={'0','1','2'}
        price=Counter()
        used=[0]*4
        pos=0
        for v in m:
            cols=[j for j in range(4) if v>>j&1]
            h=len(cols)
            r=list(map(int,row[pos:pos+h+1]))
            assert sum(r)==2
            for j,t in enumerate(r):
                if t:price[h,j]+=t
                for k0 in cols[:j]:used[k0]+=t
            pos+=h+1
        assert pos==len(row) and sum(price.values())==16
        assert used==[{0:0,4:8,6:8,7:4,8:0}[h] for h in axis]
        result[tuple(sorted(price.items()))]+=count
    return result
def bound(a,t):
    def root(v):
        assert v>=0
        return isqrt(isqrt((v.numerator<<256)//v.denominator))+1
    u={(h,j):root(z) for h,row in t.items() for j,z in enumerate(row)}
    val=sum(n*prod(u[x]**j for x,j in terms) for terms,n in weights(a).items())
    return F(isqrt(val)+1,2**512)
@lru_cache(None)
def freq():
    E,V=sparse.raw()
    A={}
    for h in (1,2):
        D=128**(h+1)
        X=V[0] if h==1 else (V[0][:,None,:]*V[0][None,:,:]).reshape(k*k,k)
        P=abs(X.astype(float)@E.astype(float)).astype(np.int64)+1
        assert int(P.max())<=2**14 and 16**h*128<2**53 and D<Q
        assert int(P.max())**2*k**h<2**63
        A[h]=[sparse.mass(h)]
        for j in range(1,h+1):
            w=(P**2).reshape(k**j,k**(h-j),k).sum(1)
            assert w.min()>0
            den=2**max(0,int(w.max()).bit_length()+4*j-31)
            R=(w+den-1)//den
            assert int(R.max())**2*k**j<2**63
            A[h].append(up(F(int((R**2).sum(0).max())*den**2,D**4)))
    for h in (3,4):
        A[h]=[sparse.mass(h)]+[up(sparse.fourth(h,i)) for i in range(1,h+1)]
    return A
@lru_cache(None)
def single():
    return 1776*bound(1,freq())
def geometry():
    # Choose the zero output row r, free output row t.
    assert np.array_equal(np.bitwise_xor.reduce(mt[M[:,:,None],N[None,:,:]],axis=1),np.eye(4,dtype=M.dtype))
    for r,t in itertools.permutations(range(4),2):
        assert len(set(map(int,mt[M[r],N[:,t]])))==4
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    geometry()
    print('shapes',len(shapes()),'groups',len(groups()),'aggregated bases',len(weights(1)),len(weights(2)),flush=True)
    for h,L in freq().items():print(h,*map(float,L),flush=True)
    print('single cube',float(single()))

