"""Support-resolved operator blocks, including the full fourth grade."""
import dual_joint as dj
import local as lo, one_high as oh
from local import np,F,q,Q,a,b,k,C,M,N,masks,mul,inv,W,comb,kernel,gfprod,up,product,combinations,lru_cache
from math import prod
from collections import Counter

@lru_cache(None)
def top():
    H=lo.byte_grams(C)
    A=H[0,0][0]
    assert all(np.array_equal(A[np.ix_(s,s)],A) for s in mul[1:])
    assert 17000**4<2**63
    def data(S,one):
        h=len(S)
        X=np.indices([1 if one else k]+[k]*(h-1),dtype=np.int64).reshape(h,-1)+1
        return gfprod(M[:,list(S)],X)
    def dual(S):
        v,=set(range(4))-set(S)
        return mul[N[v,:],1:]
    @lru_cache(None)
    def pts(S,s=False):return data(S,s) if len(S)<=2 else dual(S)
    def dot(X,Y,T):
        ans=0
        for x in X.T:
            d=prod(T[u,v] for u,v in zip(x,Y))
            # 128-bit equivalent with two exact signed limb sums.
            ans+=int((d//2**32).sum())*2**32+int((d%2**32).sum())
        return ans
    @lru_cache(None)
    def piece(S,T):
        if len(T)<len(S):return piece(T,S)
        if len(T)==4:return F(0)
        if len(T)==2:
            def rot(S,h):return tuple(sorted((i+h)%4 for i in S))
            candidates=[(rot(S,h),rot(T,h)) for h in range(4)]
            pair=min(candidates)
            if pair!=(S,T):return piece(*pair)
        if len(T)<=2:
            G,d=H[0,0]
            return F(k*dot(pts(S,True),pts(T),G),d**4)
        flag=int(len(S)==3)
        G,d=H[1,flag]
        return F(256**(1+flag)*dot(pts(T),pts(S),G),d**4)
    # Inputs on small supports are already exact. A plane of dimension
    # three or four is an unrestricted subspace, including its proper faces.
    T=masks[1:]
    D=np.array([[int(set(R)<=set(S)) if len(S)>2 else int(S==R) for R in T] for S in T],dtype=object)
    I=np.eye(len(T),dtype=object)
    E=I-(D-I)+(D-I)@(D-I)
    assert np.array_equal(E@D,I)
    G=np.array([[piece(S,U) for U in T] for S in T],dtype=object)
    V=q*E@G@E.T
    assert np.array_equal(V,V.T) and all(t==0 for t in V.sum(0))
    return V
@lru_cache(None)
def coarse(rev):
    g=lo.coarse_marked(*((N,C.T) if rev else (M,C)))
    return g

@lru_cache(None)
def reverse_power():
    H=lo.byte_grams(C.T)[0,0]
    X,s=H
    assert max(abs(X.ravel()))<=17000
    order=[1]
    for _ in range(k-1):order.append(mul[3,order[-1]])
    assert len(set(order))==k
    D=np.array(X[np.ix_(order,order)],dtype=object)
    Z=D@D
    Z=Z@Z
    den=F(s)**4*a**8*k
    c=[sum(Z[j,(j+i)%k] for j in range(k)) for i in range(k)]
    assert c[1:]==c[:0:-1] and sum(c)==0
    for _ in range(7):
        c=[sum(c[j]*c[(i-j)%k] for j in range(k)) for i in range(k)]
    v=F(61,100)
    assert sum(map(abs,c))<(den*v)**128
    return v
def mean(A,h,i,j):
    if not i and j>=2:
        G=coarse(0)[j][h-1] if j<4 else top()
        m=A
    elif not j and 2<=i<=3:
        G=coarse(1)[i][A-1];m=h
    elif not j and i==4:
        v=reverse_power()*q*a**8
        return up(v),up(v*comb(4,h)*(1-F(k**h,Q)))
    else:return None
    I=[x for x,S in enumerate(masks[1:]) if len(S)==m]
    H=G[np.ix_(I,I)]
    assert H.dtype==object and all(v>=0 for v in H.diagonal())
    return up(F(max(abs(H).sum(1)),k**m)),up(F(np.trace(H),k**m))
@lru_cache(None)
def lines(A):
    h=5-A
    D={}
    for S in combinations(range(4),A):
        for T in combinations(range(4),h):
            Z=list(sorted(set(range(4))-set(T)))
            X=kernel(M[np.ix_(Z,S)],A)
            Y=gfprod(M[np.ix_(T,S)],X)
            assert X.shape==(A,1) and Y.shape==(h,1) and X.min()>0 and Y.min()>0
            D[S,T]=mul[X[:,0],1:],mul[Y[:,0],1:]
    H0=[lo.byte_grams(B)[0,0] for B in (C.T,C)]
    def grade(u,x,y,i):
        n=len(x)
        G,d=H0[u]
        p=[G[np.ix_(v,w)] for v,w in zip(x,y)]
        assert comb(n,i)*17000**i<2**63
        return sum(prod(g) for g in combinations(p,i))
    def weight(u,i):
        m=[A,h][u]
        if i==4:return a**8
        peak=0
        for key,x in D.items():
            r=np.zeros(k,dtype=object)
            for k1,y in D.items():
                if key[u]!=k1[u]:continue
                t=grade(u,x[u],y[u],i)
                assert int(abs(t).max())*k<2**63
                r+=abs(t).sum(1)
            peak=max(peak,int(r.max()))
        return min(a**(2*i),F(peak,H0[u][1]**i*k**(m-i)))
    w=[{i:weight(u,i) for i in range(1,v+1)} for u,v in enumerate((A,h))]
    val=Counter()
    for x,y in D.values():
        for i,j in product(w[0],w[1]):
            t=grade(0,x,x,i)
            s=grade(1,y,y,j)
            if int(abs(t).max())*int(abs(s).max())*k*k<2**63:
                d=int((t*s).sum())
            else:d=int((t.astype(object)*s).sum())
            assert d>=0
            val[i,j]+=F(q*d,k**(5-i-j)*H0[0][1]**i*H0[1][1]**j)
    return {(i,j):(up(q*w[0][i]*w[1][j]),up(s)) for (i,j),s in val.items()}

@lru_cache(None)
def mult(A,h,rev):
    L=N if rev else M
    d=A+h-4
    best=0
    for T in combinations(range(4),h):
        for J in combinations(T,d):
            B=Counter()
            for S in combinations(range(4),A):
                Z=sorted(set(range(4))-set(T))
                R=L[np.ix_(Z+list(J),S)]
                X=kernel(np.hstack([R,np.eye(A,dtype=np.int64)]),2*A)
                assert np.array_equal(X[A:,:],np.eye(A,dtype=np.int64))
                Y=X[:A,A-d:]
                assert Y.min()>0
                for row in Y:B[tuple(mul[inv[row[0]],row])]+=1
            best=max(best,max(B.values()))
    assert 0<best<=5-A
    return best
def forms(A,h,rev):
    d=A+h-4
    v=mult(A,h,rev)
    n=A*comb(4,A)
    return a**(1+d)*up(F(q*comb(4,h)*comb(h,d),k**3))*(up(v*b**(d-1))+up(3*n*b**(d-2)))
@lru_cache(None)
def entry(A,h,i,j):
    o,y=oh.cell(A,h,i,j)
    if not o or not y:return o,y
    d=A+h-4
    if i+j and d>0:y=min(y,direct_hs(A,h,i,j))
    Y=mean(A,h,i,j)
    if Y is not None:o,y=min(o,Y[0]),min(y,Y[1])
    if i*j and A+h==5:
        x,z=lines(A)[i,j]
        o,y=min(o,x),min(y,z)
    if d>=2:
        if i==1 and j==d:o=min(o,forms(A,h,False))
        if j==1 and i==d:o=min(o,forms(h,A,True))
    def side(A,h,i):
        w=comb(A,i)
        z=min(k**(A-i),comb(4,h)*b**max(d-i,0))
        if d>=i:
            if d>=min(2*i,A):w=1
            else:w=F(w,comb(d,i))
        return up(F(w*q*z,k**(A-i)))*a**(i0+j0)
    i0,j0=i,j
    if d>=1:
        if j==h:o=min(o,side(A,h,i))
        if i==A:o=min(o,side(h,A,j))
    return min(o,y),y

def direct_hs(A,h,i,j):
    s=A+h
    r=i+j
    n=lo.support_count(s)
    d=s-4
    assert r and d>0 and n>0
    z=F(b**max(d-r,0))-F(n,k**r)
    p=oh.check.d0
    e=oh.check.e0
    v=p**r
    for t in range(min(d,r)):
        w=n-1 if not t else n//k-1 if t==1 else b**(d-t)-1
        v+=comb(r,t)*p**t*e**(r-t)*w
    return up(F(q*n*comb(4,A)*comb(4,h)*comb(A,i)*comb(h,j),k**(s-r))*min(v,z*a**(2*r)))
def energy3():
    c=oh.check
    P=c.P
    D=c.events3()
    H=c.three(D,True)
    V=W[1:,1:]@(C[1:,1:]**2)
    assert abs(V).max()<=72
    t=F(128)**3
    mass=(P(2)**3+F(int(abs(V).max()),b**2)*(b*P(4)-P(2)**2))/b
    H[2][2]=min(H[2][2],12*q*a**4*mass/k)
    p=c.d0
    e=c.e0
    r=F(0)
    for i in range(4):
        u=D[i,(i+1)%4][3]
        v=sum(F(D[i,j][4]+u**2,b*t*t) for j in range(4) if j!=i)
        r+=q*(p**3*mass+p*e**2*v+e**3*u**2/t**2)
    H[2][3]=min(H[2][3],r,4*q*a**6*mass)
    H[3][4]=min(H[3][4],q*(p**4*P(2)**3+6*p*p*e*e*P(3)+4*p*e**3*P(2)+e**4))
    return H
def energy4():
    H=[list(row) for row in oh.fullparts()]
    p=oh.check.d0;e=oh.check.e0
    H[0][1]=min(H[0][1],F(q,128**8)*(375*p+3121*e))
    return H


if __name__=='__main__':
    for A in [3,4]:
        for h in range(1,5):
            for i,j in product(range(A+1),range(h+1)):
                o,z=entry(A,h,i,j)
                print('block',A,h,i,j,*map(float,(o,z)),flush=True)


