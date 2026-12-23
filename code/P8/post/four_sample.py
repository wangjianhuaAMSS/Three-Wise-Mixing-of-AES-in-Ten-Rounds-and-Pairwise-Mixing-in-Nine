"""Conditioning the four samples on one hidden byte; all forward shifts."""
from shift_mom import *
def raw():
    C,M=at(0,0)
    assert (C%32==0).all()
    X=np.vstack((np.zeros((1,k)),C/16))-1
    V=C.astype(float)/32
    T=W[1:,:].astype(float)
    return V,M,X,T

def audit():
    V,M,X,T=raw()
    L=X.copy()
    L[0,:]=1
    L[L==3]=1
    assert np.array_equal(L.T@L,b*np.eye(k)) and not L.sum(0).any()
    A=np.column_stack([np.ones(b),L]).astype('int8')
    ids=np.zeros(b,dtype='int64')
    for row in A:
        t=2*ids+(row<0)
        if len(set(t))>len(set(ids)):ids=t
    assert sorted(ids.tolist())==list(range(b))
    ix=np.argsort(ids)
    for i in range(b):
        assert np.array_equal(A[:,ix[ids^ids[i]]],A*A[:,i,None])
    r=np.r_[0,np.argmax(X,axis=0)]
    assert len(set(r))==b
    a=np.arange(b)
    for c in range(1,b):
        perm=np.empty(b,dtype='int64')
        perm[r]=r[mt[c,:]]
        assert np.array_equal(perm[a[:,None]^a],perm[:,None]^perm)
        assert np.array_equal(X[np.ix_(perm,mt[c,1:]-1)],X)
    Y=T@L
    values=[]
    for A in (Y,T@X):
        assert abs(A).max()<=32 and k*32**4<2**53
        peak=0
        for i in range(0,k,16):
            J=(A[:,0,None]*A).T@(A[:,i:i+16,None]*A[:,None,:]).reshape(k,-1)
            U=J.reshape(k,-1,k).astype(np.int64)
            s=np.arange(k)[:,None,None]
            t=np.arange(i,min(k,i+16))[None,:,None]
            z=np.arange(k)[None,None,:]
            paired=((s==0)&(t==z))|((t==0)&(s==z))|((z==0)&(s==t))
            U[paired]=0
            peak=max(peak,int(abs(U).max()))
        values.append(F(peak,b**4))
    g,m=values
    assert g<=F('.000565') and m<=F('.000745')
    hi=0
    for i in range(0,k,16):
        J=(Y[:,0,None,None]*Y[:,i:i+16,None]*Y[:,None,:]).reshape(k,-1)
        hi=max(hi,int(abs(T.T@J).max()))
    v=F(int(abs(T.T@(Y[:,0,None]*Y[:,1:])).max()),b*b)
    z=F(hi,b**3)
    assert v<=F(1,8) and z<=F('.02002')
    a=F(1,64)
    assert g+4*z*a+3*(1+v)*a**2+4*a**3+k*a**4<=F('.0027')
    assert (z+3*a+3*a*a+k*a**3)/32<=F('.0027')
    assert F(17,16*1024)<=F('.0027')
    print('sign closure and unpaired fourth sums checked',*map(float,(g,m,z,v)))

def conditional_audit():
    V,M,X,T=raw()
    vmax=dmax=0
    assert 9*128<2**53 and b**2*(9*128)**2<2**63
    for a in (1,2,3):
        Y=X[:,mt[a,1:]-1]
        for l in range(0,k,16):
            N=((Y[None,:,:]*V[:,l:l+16].T[:,None,:])@Y.T).astype('int64')
            C=N**2
            bound=C.sum((1,2))[:,None]+16*C.sum(2)+64*C.diagonal(axis1=1,axis2=2)
            vmax=max(vmax,int(bound.max()))
        for i in range(0,k,12):
            J=(X.T*T[i:i+12,None,:])@Y
            assert abs(J).max()<=36 and 36**2*128<2**53
            dmax=max(dmax,int((J**2@V).max()))
    A=F(vmax,b**2*128**2)
    D0=F(dmax,b**2*128)
    assert A<=F('.01052') and A*D0**2<=F('3.41e-7')
    print('conditional double covariance sums checked',float(A),float(A*D0**2))

@lru_cache(None)
def power(pair,dual,n):
    u,g,a,_=TBL[0][dual]
    if dual:
        g=F('3.41e-7')
        a=F('.01052')
    if pair:
        m=F(17,16) if dual else p
        if n==1:return a if dual else (rho*p+e)**2
        return (a*m**(n-2))**2
    z=3*rho**2*u**4+F('.0027' if dual else '.000745')**2*g
    if n==1:return up(g)
    if n==2:return g
    if n==3:return up(g*z)
    return z*u**(n-4)

@lru_cache(None)
def together(seq):
    n=len(seq)
    if not n:return F(1)
    score=root(prod(power(i,j,n) for i,j in seq),n)
    if n==1:return score
    for k0,(i,j) in enumerate(seq):
        others=seq[:k0]+seq[k0+1:]
        score=min(score,up(power(i,j,2)*root(prod(power(z,v,2*n-2) for z,v in others),n-1)))
        cap=(F(17,16) if j else p)**2 if i else TBL[0][j][0]
        score=min(score,cap*together(others))
    return score
@lru_cache(None)
def tilt(l,s,u,J,M):
    t=J.bit_count()
    f=M.bit_count()
    def inside(x):return tuple((int(bool(h&M)),int(bool(h&u&s))) for h in (1,2,4,8) if h&x)
    a=inside(s&~u&J)
    c=inside(u&~s&J)
    z=inside(u&s&J)
    v=min(together(a)*together(c+z),together(c)*together(a+z))
    # This form is only used without a shared, untranslated coordinate.
    x=root(v,4)+root(k**(t+f),4)*dlt(0,t,len(z))
    if l==3:x*=root(root(k**t,3),4)
    return x
if __name__=='__main__':
    conditional_audit()
    audit()

