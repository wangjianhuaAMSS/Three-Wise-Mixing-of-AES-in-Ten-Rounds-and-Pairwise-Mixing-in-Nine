"""Energy of inverse-sign events in an external word on nearly full layouts."""
from shortback import bounds,root,F,up,k,b,q,Q,np,lru_cache,mt,at,combinations,comb,prod,product,Counter,rho,p,e
from byte import W
from shift_mom import TBL
@lru_cache(None)
def sign():
    C,M=at(0,0)
    A=np.vstack((np.zeros((1,k),dtype=np.int64),C//16))-1
    L=A.copy();L[0]=1;L[L==3]=1
    R=np.column_stack((np.ones(b,dtype=np.int64),L))
    assert np.array_equal(R.T@R,b*np.eye(b,dtype=np.int64))
    # Closure of sign rows. The multiplication on columns is tested before
    # passing to the Fourier coefficients of a product along scaled columns.
    ids={r.tobytes() for r in R}
    for row in R:
        assert {r.tobytes() for r in row*R}==ids
    G=A.T@L
    assert np.all(G.diagonal()==b) and np.all((G==-4).sum(1)==128)
    assert set(G.ravel())=={-4,0,b}
    Y=W[1:]@L
    assert (Y.T@Y==np.eye(k,dtype=np.int64)*b**2).all()
    assert abs(Y).max()==32
    records={row.tobytes() for row in Y}
    orbit=set()
    for m in range(1,b):
        I=mt[m,1:]-1
        assert {row.tobytes() for row in Y[:,I]}==records
        orbit.add(Y[0,I].tobytes())
        if m in (1,2,3):assert (G[np.ix_(I,I)]==G).all()
    assert orbit==records and k*32**4<2**63
    triple=F(int(abs((Y[0]*Y)@Y.T).max()),b**3)
    quad=F(int((Y**4).sum(1).max()),b**4)
    assert triple<=F('.025') and quad<=F('.0084')
    # Uniform bounds on Fourier coefficients at nonzero modulation.
    assert b*3*3<2**53
    for X,V in [(A,L),(L,L)]:
        peak=0
        for a in range(1,b,15):
            Z=((X.T*W[a:a+15,None,:]).astype(float)@V.astype(float)).astype(np.int64)
            peak=max(peak,int(abs(Z).max()))
        assert peak<=36
    return A,L,M,triple,quad

@lru_cache(None)
def measured():
    P,M=at(1,1)
    V=W[1:,1:]@P
    assert (V%128==0).all()
    g=V//128
    assert abs(g).max()==4
    assert np.array_equal(g.T@g,(P.T@P//1024-64)*16)
    I=mt[1:,1:]-1
    idx={row.tobytes():i for i,row in enumerate(P.T)}
    order=[idx[row.tobytes()] for row in P[:,0][I]]
    assert len(set(order))==k
    T=g[:,order]
    rows={row.tobytes() for row in T}
    assert all({row.tobytes() for row in T[:,z]}==rows for z in I)
    # Any fourth product outside the three index pairings.
    assert k*4**4<2**53
    V=T.astype(float)
    peak=0
    for i in range(0,k,16):
        B=(V[:,0,None]*V).T@(V[:,i:i+16,None]*V[:,None,:]).reshape(k,-1)
        H=B.reshape(k,-1,k).astype(np.int64)
        s=np.arange(k)[:,None,None];t=np.arange(i,min(k,i+16))[None,:,None];a=np.arange(k)[None,None,:]
        H[((s==0)&(t==a))|((t==0)&(s==a))|((a==0)&(s==t))]=0
        peak=max(peak,int(abs(H).max()))
    peak=F(peak,32**4)
    assert peak<F('.000745')
    Z=np.abs(((g.T*W[1:,None,1:]).astype(float)@g.astype(float)).astype(np.int64))
    u=int(Z.max());assert u<=245
    for t in (1,2,3):
        assert set(map(bytes,P.T))==set(map(bytes,P[mt[t,1:]-1].T))
    prices={}
    A=P.astype(float)
    for h in [2,3,4]:
        div=max(1,(u**h*4096**2+2**52-1)//2**52)
        assert (u**h//div+1)*4096**2<2**53
        R=((Z**h+div-1)//div).astype(float)
        z=max(int((A.T@R[i:i+12]@A).max()) for i in range(0,k,12))
        prices[h]=F(z*div,4096**2*1024**h)
    return peak,F(u,1024),prices

@lru_cache(None)
def fourth(h):
    assert 2<=h<=4
    a=measured()[0]
    u,v=TBL[1][0][:2]
    return (root(b**h*(3*rho**2*u**h+a**(h-2)*v),4)+F(16**h,Q))**4
def limit(h,j):
    assert 2<=j<=h<=4
    peak,z,v=measured()
    err=F(2,Q)*3**j+F(k**h,Q**2)
    return (v[j] if h==j else e**(h-j)*v[j]+p**(h-j)*rho*z**j)+err
@lru_cache(None)
def meter(h,j):
    z=limit(h,j)
    return min(k**j*z**4,z**2*fourth(h))
def profile(d,m):
    out=Counter()
    assert 0<=m<=d<=2
    for miss in product(range(4),repeat=d):
        cols=tuple(sorted((4-miss.count(i),4-d+m-miss[:m].count(i)) for i in range(4)))
        out[cols]+=1
    return out
def spectrum(s,j):
    if s==j:return [None,None,F(1),*sign()[-2:]][s]
    return min(F(k**(s-j),8**(s-2)),up(k**(s-j))/8**(j-1))
def shape(d):return (3,)*d+(4,)*(4-d)
@lru_cache(None)
def relative(d):
    H=bounds(4)[shape(d)][()]
    z=F(0)
    for m in range(d+1):
        cost=0
        for pairs,c in profile(d,m).items():
            s=4-d+m
            v=prod(spectrum(s,j)*meter(h,j) for h,j in pairs)
            if s==2:v=min(v,prod(k*limit(h,j)**4 for h,j in pairs))
            cost+=c*root(v,4)
        z+=4*comb(d,m)*(F(1,b)+F(4*k,b)*cost*comb(4,d)/H)
    return min(F(1),z)
if __name__=='__main__':
    print('spectra',*map(float,sign()[-2:]))
    print('peaks',*map(float,measured()[:2]),*map(float,measured()[2].values()))
    for d in range(3):print(d,float(relative(d)),flush=True)
