"""The mean tensors on zero physical lanes."""
from cosets import k,b,q,Q,np,ceil,C as Y,M as U,mt,cosets,orbit,F,up,product,comb,lru_cache
from collections import Counter
from itertools import combinations,permutations
from math import prod
from fullprice import pat as shape
def table():return Y[1:,1:]
@lru_cache(None)
def multiplicity(name,s):
    if name=='0':return 1
    assert len(name)<=len(s)
    return sum(prod(comb(x,y) for x,y in zip(s,m)) for m in set(permutations(map(int,name.ljust(len(s),'0')))))
modes=multiplicity
@lru_cache(None)
def raw(r):
    g=cosets()[1]
    def val(same,h):
        return max(abs(x) for (i,s),x in g.items() if (orbit[i][0]==orbit[i][1])==same and s.bit_count()==h)
    y=[[0]+[val(v,h) for h in range(1,5)] for v in (True,False)]
    out=Counter()
    for w in product(range(1,16),repeat=r):
        n=tuple(sorted(r-sum(z>>j&1 for z in w) for j in range(4)))
        if n[-1]==r:continue
        h=tuple(s.bit_count() for s in w)
        out[n]+=sum(m*prod(t[s] for s in h) for t,m in zip(y,(1,5)))
    return out
grid=2**50
@lru_cache(None)
def conditional():
    # mu, short line with one forced zero. Only the coordinates outside zero slots are tested.
    C=table()//2
    assert q==b**4 and Q==q-1 and k==b-1
    assert np.array_equal(U,[[[2,3,1,1][(j-i)%4] for j in range(4)] for i in range(4)])
    # A common scaling permutes the output values and acts transitively off zero.
    perm=np.argmax(C,axis=0)
    assert len(set(perm))==k and (C[perm,np.arange(k)]==2).all()
    for j in range(1,b):
        move=mt[j,1:]-1
        assert np.array_equal(C[np.ix_(perm[move],move)],C[perm,:])
    G=np.full((b,b),-64,dtype='int64')
    G[1:,1:]=C.T@C-64
    G[0,0]=16320
    assert int(abs(G[1:,1:]).max())<=66 and 66**3*k**2<2**63
    assert all(np.array_equal(G[np.ix_(mt[j],mt[j])],G) for j in range(1,b))
    pairs=list(combinations(range(4),2))
    z=np.arange(1,b)
    mix=np.array([[mt[int(v[i]),z][:,None]^mt[int(v[j]),z][None,:] for v in U] for i,j in pairs]).reshape(6,4,-1)
    marks=np.stack([np.flatnonzero(w==0) for row in mix for w in row]).reshape(6,4,k)
    assert all((mix[i,:,marks[i,h]]==0).sum()==k for i,h in product(range(6),range(4)))
    out={}
    for i,j,g in product(range(6),range(6),range(4)):
        x=mix[i,:,marks[i,g,0]]
        assert x[g]==0 and min(np.delete(x,g))>0
        B=G[x[:,None],mix[j]]
        for s in range(1,16):
            if s>>g&1:continue
            h=s.bit_count()
            y=np.prod(B[[a for a in range(4) if s>>a&1]],0)
            out[i,j,g,s,-1]=F(int(y.sum()),64**h*k*k)
            for l in range(4):
                if not s>>l&1:out[i,j,g,s,l]=F(int(y[marks[j,l]].sum()),64**h*k)
    return out


@lru_cache(None)
def original(i,j,s):
    pairs=list(combinations(range(4),2))
    original=[(0,1),(1,2),(2,3),(0,3),(0,2),(1,3)]
    C=cosets()[1]
    z=[]
    for a in range(4):
        def rot(t):return original.index(tuple(sorted((h+a)%4 for h in pairs[t])))
        x=(s<<a|s>>(4-a))&15
        for t in [(rot(i),rot(j)),(rot(j),rot(i))]:
            if t in orbit:z.append(C[orbit.index(t),x])
    assert z and len(set(z))==1
    return z[0]

@lru_cache(None)
def projected(z):
    # Maximum inner products after forcing z channels to zero.
    # h remaining active, w projected active. z=1 includes the two mixed cases.
    assert z in range(1,5)
    T=conditional()
    caps=Counter()
    for i,j in product(range(6),repeat=2):
        for m in range(1,16):
            if m.bit_count()!=z:continue
            rest=[s for s in range(16) if not s&m]
            for s in rest:
                h=s.bit_count()
                base=original(i,j,s) if s else F(1)
                chi=F((-1)**h*(k-b*h),k)
                if s:base-=2*chi/Q+F(k**h,Q**2)
                for a in range(16):
                    if a&m!=a or not (s or a):continue
                    for t in ([a] if z>1 else [u for u in (0,m) if s or u]):
                        I=[u for u in range(4) if a>>u&1];J=[u for u in range(4) if t>>u&1]
                        x,y=len(I),len(J)
                        if not s:
                            def v(r):return (-1)**r*(1-F(b*r,k))+F(k**r,Q)
                            val=v(x)*v(y)
                        else:
                            r=F(b,k)
                            val=base-r*(sum(T[i,j,g,s,-1] for g in I)+sum(T[j,i,g,s,-1] for g in J))
                            val+=r*r*sum(T[i,j,g,s,l] for g in I for l in J)
                            val*=(-1)**(x+y)
                            def summed(n):
                                return (-1)**n*(chi-r*n*(-1)**h)
                            val+=(k**x*summed(y)+k**y*summed(x))/Q+F(k**(h+x+y),Q**2)
                        key=(h,x,y,int(i!=j))
                        if i==j and a==t:assert val>=0
                        caps[key]=max(caps[key],abs(val)/b**z)
                        if z==1 and a==t==m:
                            other=original(i,j,s|m)-val/b
                            if i==j:assert other>=0
                            key=(h,x,y,int(i!=j),'positive')
                            caps[key]=max(caps[key],abs(other))
    return caps

@lru_cache(None)
def marginal(r,z):
    # Output unscaled matrix indices (ordered zero counts on other 4-z lanes,
    # sorted zero counts on z chosen lanes).
    out=Counter()
    cols=range(1,1<<r)
    outer=Counter()
    for row in product(cols,repeat=4-z):
        n=tuple(sorted(r-s.bit_count() for s in row))
        h=tuple(sorted(sum((s>>i)&1 for s in row) for i in range(r)))
        outer[n,h]+=1
    P=projected(z)
    for (n,h),mult in outer.items():
        if z==1:
            for a,t in product(cols,repeat=2):
                bits=[(h[i],(a>>i)&1,(t>>i)&1) for i in range(r)]
                if not all((u or (x and y)) for u,x,y in bits):continue
                val=sum(m*prod(P[w,x,y,v] for w,x,y in bits) for v,m in enumerate([1,5]))
                out[n,(r-a.bit_count(),),(r-t.bit_count(),)]+=mult*val
        else:
            stats=Counter()
            for row in product(cols,repeat=z):
                y=tuple(sum((s>>i)&1 for s in row) for i in range(r))
                dims=tuple(sorted(zip(h,y)))
                if min(dims)==(0,0):continue
                stats[tuple(sorted(r-s.bit_count() for s in row)),dims]+=1
            pay=Counter()
            for (s,dims),cnt in stats.items():
                val=sum(m*prod(P[w,x,x,v] for w,x in dims) for v,m in enumerate([1,5]))
                pay[s]+=cnt*ceil(grid*up(val))
            for s,x in pay.items():
                for t,y in pay.items():out[n,s,t]+=F(mult*x*y,grid*grid)
    return out

@lru_cache(None)
def mat(r,name,z):
    s=shape(r)
    m=[modes(name,t) for t in s]
    A=np.zeros((len(s),len(s)),dtype=object)
    if not z:
        for i,t in enumerate(s):
            if m[i]:A[i,i]=raw(r)[t]/m[i]
    else:
        assert z+(len(name) if name!='0' else 0)<=4
        for (n,x,y),v in marginal(r,z).items():
            w=multiplicity(name,n) if name!='0' else 1
            if not w:continue
            i=s.index(tuple(sorted(n+x)))
            j=s.index(tuple(sorted(n+y)))
            assert m[i] and m[j]
            A[i,j]+=F(comb(4,z)*w,m[i]*m[j])*v
    assert np.array_equal(A,A.T)
    return A
