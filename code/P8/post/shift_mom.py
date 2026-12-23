"""Second and fourth moments of the random character factors on one axis."""
from events import *
from supportline import root3
from math import prod
beta=F(81,64)
rho=F(130,128**2)
d=F(65,128**2)
p=F(66,64)
e=F(1,64)
def root(z,n):
    if n==1:return z
    return up(z) if n==2 else root3(F(z)) if n==3 else up(up(z))
@lru_cache(None)
def cov(f):
    C,M=at(f,f)
    assert set(M.flat)=={1,2,3}
    X=np.vstack((np.zeros((1,k),dtype='int64'),C))-16
    G=X.T@X
    assert (G.diagonal()==66*1024).all()
    np.fill_diagonal(G,0)
    assert abs(G).max()==1024
    assert np.max(abs(X))<=48 and (X.sum(0)==0).all()
    Z=W[1:,:]@X
    assert (Z%16==0).all()
    Z=Z//16
    assert abs(Z).max()==32
    Y=C.T@C
    assert (Y.diagonal()==rho*B**2).all()
    np.fill_diagonal(Y,0)
    assert Y.max()<=d*B**2
    assert all(mt[M[i,a],M[j,c]]!=mt[M[i,c],M[j,a]] for i,j in combinations(range(4),2) for a,c in combinations(range(4),2))
    if f:
        assert sorted(map(bytes,C.T))==sorted(map(bytes,C[:,0][mt[1:,1:]-1]))
        assert (X**4).sum(0).max()<=852*16**4
    else:
        assert set(X.flat)=={-16,16,48}
        assert ((X==48).sum(0)==1).all() and (X==48).sum(1).max()==1
        H=C//32
        assert np.array_equal(H*32,C)
        h=(H**2).T@(H**2)
        assert h.diagonal().max()<=142
        np.fill_diagonal(h,0)
        assert h.max()<=69
        for i,j in combinations(range(4),2):
            for a,c in combinations(range(4),2):
                t=mt[mt[M[i,a],M[j,c]],inv[mt[M[i,c],M[j,a]]]]
                T=(X*X[:,mt[t,1:]-1])//256
                assert int(abs(T.T@T).sum(1).max())<=b*F(33,16)**2
    T=Z**4
    ug=F(int(T.sum(0).max()),b**4)
    ua=0
    for r in range(1,256,16):
        U=(X.T.astype(float)*W[r:r+16,None,:])@X
        assert 48**2*b<2**53
        A=U.astype(np.int64)
        assert np.array_equal(A,U) and (A%64==0).all()
        A=A//64
        assert abs(A).max()<=(252 if f else 144)
        ua=ua+(A**4).sum(0)
    assert 252**4*k<2**63
    if not f:assert (ua.diagonal()==k*32**4).all()
    ua=F(int(ua.max()),1024**4)
    vals=[0]*6
    for t in ([1] if f else [1,2,3]):
        V=C[mt[inv[t],1:]-1].T.copy()
        mats=[X.astype(float),Z.astype(float)]
        for j in range(0,k,12):
            U=V[j:j+12,None,:]
            H,A=[((T[None,:,:]*U)@T.T).astype(np.int64) for T in mats]
            assert 48**2*B<2**53
            # A/b^3 is R_g. H/(16^2*B) is the physical covariance.
            assert int(abs(A).max())**2*k*k<2**63
            a2=A**2
            h2=((abs(H)+255)//256)**2
            h4=h2.sum(2)
            assert int(h4.max())**2*b<2**63
            h0=(abs(H[:,np.arange(b),np.arange(b)])+511)//512
            H[:,np.arange(b),np.arange(b)]=0
            h=(abs(H)+511)//512
            g=(abs(A)+1023)//1024
            assert int(h0.max())**4*b<2**63 and int(h.max())**4*b*b<2**63 and int(g.max())**4*k*k<2**63
            v=[int((g**4).sum((1,2)).max()),int(a2.sum((1,2)).max()),int(a2.sum(2).max()),
               int((h0**4).sum(1).max()),int((h**4).sum((1,2)).max()),int((h4**2).sum(1).max())]
            vals=list(map(max,vals,v))
    jg,ag,dg,diag,off,da=[F(n,2**s) for n,s in zip(vals,(72,56,56,52,60,72))]
    dinf=up(diag)/b
    if not f:dinf=(1+F(16,b)+F(64,b)*rho)/b
    # diags >= 1 for the ordinary covariance; for dual use the triangle bound.
    uinf=p*p*rho+e*e
    if not f:uinf-=F(1,b)
    ja=min((root(diag**2/b**3,4)+up(off))**4,diag**2/b**3+off*(6*dinf**2+4*dinf*uinf+uinf**2))
    aa=diag/b+off
    return (ug,jg,ag,dg),(ua,ja,aa,da),(diag,off)

if __name__=='__main__':
    for f in 0,1:
        for line in cov(f):print(f,*map(float,line))


TBL=(
((F('.0084'),F('7.10e-8'),F('.00858'),F('.0000456')),
 (F('.00985'),F('9.34e-8'),F('.00453'),F('.0000739'))),
((F('.0084'),F('7.10e-8'),F('.00858'),F('.0000486')),
 (F('.04545'),F('1.064e-7'),F('.00477'),F('.0000758'))))
def check():
    for f in range(2):
        for L,H in zip(cov(f),TBL[f]):
            assert all(z<=u for z,u in zip(L,H))
    print('one-axis sign covariances and fourth moments verified')

def dlt(h,j,m):return 2*F(9,8)**m/Q+F(k**(h+m),Q**2)
@lru_cache(None)
def core(f,j,m,w=-1):
    assert j>=2 and (w==-1 or not f)
    data=TBL[f]
    def calc(t):
        u,z,_,_=data[t]
        return z*u**(j-2)
    if w<0:
        return root(root(calc(1)**m*calc(0)**(j-m),j),4)
    H=[1]*(m-w)+[0]*(j-m-1+w)
    assert len(H)==j-1
    return root(data[w][2]*min(data[t][3]*prod(data[x][0] for x in H[:i]+H[i+1:]) for i,t in enumerate(H)),4)

@lru_cache(None)
def diag(j,m,c,w,same):
    # ordinary kernel, c=1 permits equal inner columns.
    u=TBL[0]
    v=[root(u[0][0],4),F(1,8) if same else root(u[1][0],4)]
    a=rho if c else d
    l=up(F(142 if c else 69,128**4))
    out=a*v[1]**m*v[0]**(j-m)*root(k if w>=0 else 1,4)
    for t in ([w] if w>=0 else [0,1]):
        if (t and not m) or (not t and j==m):continue
        op=(F(1,2) if same else F(33,16)) if t else F(9,8)
        cand=op*l
        if w<0:
            peak=F(1,32) if same and t else F(36,256) if t else F(1,8)
            cand=up(cand*peak*a)
        out=min(out,cand*v[0]**(j-m-1+t)*v[1]**(m-t))
    return out

@lru_cache(None)
def source_multi(l,t,h,j,m,w=-1):
    assert l in (3,4) and t in range(3) and j>=2
    if w>=0:assert l==4
    x=e**h*core(0,j,m,w)
    if h:
        if t<2:
            a=rho if not t else d
            u,v=[p**h*diag(j,m,z,w,True) for z in (1,0)]
            x=root(a*(x+u)**4+(1-a)*(x+v)**4,4)
        else:x+=h*p*e**(h-1)*diag(j,m,1,w,False)
    x+=root(k**(j+int(w>=0)),4)*dlt(h,j,m)
    if l==3:x*=root(root(k**j,3),4)
    if w>=0:x=min(x,root(k,4)*source_multi(l,t,h,j,m))
    return x

@lru_cache(None)
def back_multi(l,t,h,j):
    assert l in (3,4) and j>=2 and t in (0,1)
    v=root(k,4)
    U=root(TBL[1][1][0],4)
    z=v*e**h*core(1,j,j)
    if h:
        z+=(v*rho*h*p*e**(h-1) if t else root(rho**4+(k-1)*d**4,4)*p**h)*U**j
    z+=root(k**(1+j),4)*dlt(h,j,j)
    if l==3:z*=root(root(k**(j+1),3),4)
    return z

