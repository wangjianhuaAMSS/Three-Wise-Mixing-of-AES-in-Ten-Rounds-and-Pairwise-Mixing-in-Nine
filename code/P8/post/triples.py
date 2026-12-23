"""Three active inputs, dual adjoint. Direct orbit computation of all
one-coordinate restricted marginals and two-coordinate Walsh energies."""
from events import *
from local import gfprod,kernel
D=2**40
rho=F(520,65536)
d0=rho-F(1,k)
e0=F(1,k)-F(252,65536)
def event_table(C,M):
    # Fix the first scaled input to 1. All columns form a single orbit
    # under simultaneous multiplicative permutation of row labels.
    H=C[:,0][mt[1:,1:]-1]
    assert len(set(map(tuple,H)))==k and set(map(tuple,H))==set(map(tuple,C.T))
    assert all(np.array_equal(np.roll(M,j,0),np.roll(M,-j,1)) for j in range(4))
    one=[];two=[]
    for h,i in enumerate(M):
        x=mt[inv[i[0]],mt[i[1],1:,None]^mt[i[2],None,1:]]
        Y=np.r_[0,C[:,0]][x]
        assert int(C.max())**6*k*k < 2**63
        one.append((C.T@Y@C,(C**2).T@(Y**2)@(C**2)))
        for g in range(h+1,4):
            j=M[g]
            w=inv[mt[i[1],j[2]]^mt[i[2],j[1]]]
            u=mt[w,mt[i[0],j[2]]^mt[i[2],j[0]]]
            v=mt[w,mt[i[1],j[0]]^mt[i[0],j[1]]]
            assert u and v and i[0]==mt[i[1],u]^mt[i[2],v] and j[0]==mt[j[1],u]^mt[j[2],v]
            X=C[mt[u,1:]-1]
            Y=C[mt[v,1:]-1]
            Z=C[:,0,None]*Y
            two.append((h,g,X.T@Z,(X**2).T@(Z**2)))
    return one,two
def rescale(P):
    Y=np.r_[0,P[:,0]][mt[1:]]
    assert len(set(map(tuple,Y)))==k and set(map(tuple,Y[:,1:]))==set(map(tuple,P.T))
    return Y
def marginal(Y,L):
    # Label coordinates g,h represent densities Y[0],Y[g],Y[h].
    # For an observation t != 0 rescale the three labels to t,g*t,h*t.
    A=np.arange(b)
    Phi=Y@W
    assert not np.any(Phi%16)
    Phi=Phi//16
    assert np.all(Phi[:,0]==b) and abs(Phi[:,1:]).max()<=32
    assert b**4<2**53 and b*64**3<2**53
    sums={j:np.zeros((k,k),dtype=np.int64) for j in (3,4)}
    for j,row in enumerate(L):
        # For each t, the unrestricted marginal at one by Fourier inversion.
        X=[Phi[:,mt[c]].astype(np.float64) for c in row[:3]]
        X[0]*=W[1]
        # H[t] is one of the 3 candidate zero coordinates.
        cuts=[]
        for g in range(4):
            if j==g:continue
            sub=L[[j,g],:3]
            assert kernel(sub[:,1:],2).shape[1]==0
            u=A
            r,s=sub
            w=inv[mt[r[1],s[2]]^mt[r[2],s[1]]]
            a1=mt[r[0],u]^1
            a2=mt[s[0],u]
            v=mt[w,mt[s[2],a1]^mt[r[2],a2]]
            z=mt[w,mt[s[1],a1]^mt[r[1],a2]]
            R=np.stack([u,v,z])
            S=gfprod(L[:,:3],R)
            assert (S[j]==1).all() and (S[g]==0).all()
            singles=np.nonzero((S==0).sum(0)==1)[0]
            pairs=np.nonzero((S==0).sum(0)==2)[0]
            assert len(singles)+len(pairs)==b and len(pairs)==2
            cuts.append(([Y[:,t[singles]].astype(float) for t in R],R[:,pairs]))
        totals=np.zeros((k,k),dtype=np.int64)
        for t in range(k):
            idx=mt[t+1,1:]-1
            def xy(V):
                return ((V[1]*V[0][t])@V[2].T).astype(np.int64)[np.ix_(idx,idx)]
            total=16*xy(X)
            delta=total-2**28
            penalty=0
            for V,R in cuts:
                z=xy(V)
                assert z.min()>=0 and z.max()<2**24
                sums[3]+=z*z
                delta-=z
                for u,v,w in R.T:
                    penalty+=Y[t,u]*np.outer(Y[idx,v],Y[idx,w])
            assert not np.any(penalty%2)
            delta-=penalty//2
            assert abs(delta).max()<2**26
            sums[4]+=delta*delta
            totals+=delta+2**28
        assert 12*k*2**48<2**63 and 4*k*2**52<2**63
        if not j:mass=totals
        else:assert np.array_equal(totals,mass)
    return sums,mass

def joint2(Y,L):
    # Nontrivial frequencies on two outputs. The sum is unchanged
    # if the pushed masks are also allowed to contain one zero.
    Phi=Y@W//16
    A=np.indices((k,k)).reshape(2,-1)+1
    energy=np.zeros((k,k),dtype=np.int64)
    assert 6*k*k*256**2*32**4<2**63 and k*k*256**2*32**4<2**53
    # Only one of the three forms may vanish. Chunk to bound memory.
    for i,j in combinations(range(4),2):
        X=gfprod(L[[i,j],:3].T,A)
        assert not ((X==0).sum(0)>1).any()
        for lo in range(0,k*k,2048):
            u,v,w=X[:,lo:lo+2048]
            R=((Phi[:,v]**2)*(Phi[0,u]**2)).astype(np.float64)
            T=(Phi[:,w]**2).astype(np.float64)
            energy+=(R@T.T).astype(np.int64)
    return energy

def div(x,d):
    return (x+d-1)//d
def charge(x,c):
    p=ceil(c*2**96*D)
    y=div(x.astype(object)*p,2**96)
    assert y.min()>=0 and y.max()<D
    return y.astype(np.int64)
def sqrt_grid(x):
    from math import isqrt
    return np.fromiter((isqrt(int(z))+1 for z in x.flat),np.int64).reshape(x.shape)
def scalar(c):return np.full((k,k),ceil(c*D),dtype=np.int64)

@lru_cache(None)
def grades(f=1):
    P,L=at(f,1)
    Y=rescale(P)
    one,two=event_table(Y[:,1:].T,L)
    p2=[x for i,j,x,z in two]
    p3=[z-sum(x for h,g,x,y in two if i in (h,g)) for i,(z,y) in enumerate(one)]
    p4=B**3-sum(p2)-sum(p3)
    assert min(x.min() for x in p2+p3+[p4])>0
    T2=sum(y for h,g,x,y in two)
    T3=sum(y for x,y in one)-2*T2
    T4=(520*256)**3-T2-T3
    assert 4*64**6*k*k+6*64**6*k<2**63 and min(T3.min(),T4.min())>=0
    R=F(q,B**6)
    H={(1,0):scalar(F(4*k*q,Q**2)),(1,1):scalar(0)}
    def sqr(v):return v.astype(object)**2
    for j,row in enumerate((p2,p3,[p4]),2):
        diff=sum(sqr(np.abs(v-ceil(F(B**3*k**j,Q)))+1) for v in row)
        H[j,0]=charge(diff,R/k**j)
    # For t=2,3 the marginals of order >=t-1 are injective.
    a2=a*a
    L0=sum(sqr(x) for x in p2)
    L1=2*(T2*k-L0)
    L2=T2*k*k-L0-L1
    assert min(L1.min(),L2.min())>=0
    H[2,1]=charge(L1,R*a2/k**2)
    H[2,2]=np.minimum(charge(L2,R*a2**2/k**2),charge(T2,R*d0**2)+charge(L0,R*e0**2))
    sums,mass=marginal(Y,L)
    assert np.array_equal(mass,p4)
    L0=sum(sqr(x) for x in p3)
    L1=sums[3].astype(object)*k-3*L0
    L2=3*T3.astype(object)*k*k-3*L0-2*L1
    L3=T3.astype(object)*k**3-L0-L1-L2
    assert min(L1.min(),L2.min(),L3.min())>=0
    for j,x in enumerate((L1,L2,L3),1):H[3,j]=charge(x,R*a2**j/k**3)
    U=k*sums[4].astype(object)-4*sqr(p4-k*2**28)
    H[4,1]=charge(U,R*a2/k**4)
    # Two unrestricted projected coordinates, then remove zero events.
    phi=joint2(Y,L)
    # Divisor 256^6 from the six Fourier factors and 256^2 from Plancherel.
    raw=charge(phi,F(q*a2**2,k**2*256**8))
    # For each pair, at least one of the remaining positions is zero.
    # Each two-coordinate fiber has at most two preimages in the union.
    # Summing over all pairs counts a single-zero point 3 times, a double
    # zero once. Use the squared mass of those preimages.
    corr=charge(3*T3+T2,2*R*a2**2/k**2)
    H[4,2]=raw+corr+2*sqrt_grid(raw.astype(object)*corr)
    H[4,3]=charge(T4,4*R*a2**3/k)
    H[4,4]=charge(T4,R*a2**4)
    # Reconstruct each of the 15 coarse probabilities, in bitmask order.
    G={15^(1<<i)^(1<<j):x for i,j,x,y in two}
    G.update({15^(1<<i):x for i,x in enumerate(p3)})
    G[15]=p4
    G.update({1<<i:np.zeros((k,k),dtype=np.int64) for i in range(4)})
    assert set(G)==set(range(1,16))
    return H,G
if __name__=='__main__':
    H,G=grades()
    for key,X in sorted(H.items()):
        print(key,float(F(int(X.max()),D)),float(F(int(X.sum()),k*k*D)))
    print('total peak',float(F(int(sum(H.values()).max()),D)))
