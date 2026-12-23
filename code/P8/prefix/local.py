"""Self-contained AES two-round column check. Run python3 -B local.py.
Integer tables with checked ranges, Fraction for every comparison.
No reference tables or earlier scripts are imported.
"""
from fractions import Fraction as F
from itertools import combinations, product
from collections import Counter
from functools import lru_cache
from math import comb, isqrt
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions must be enabled')
b,k,q,Q = 256,255,256**4,256**4-1
a = F(18,b)
def up(x):
    x=F(x)
    assert x>=0
    scale=2**205
    t=isqrt(x.numerator*scale**2//x.denominator)
    return F(t+(t*t*x.denominator!=x.numerator*scale**2),scale)
def pos(A):
    T=[list(map(F,row)) for row in A]
    while T:
        assert all(x==list(y) for x,y in zip(T,zip(*T))) and T[0][0]>0
        T=[[x-r[0]*y/T[0][0] for x,y in zip(r[1:],T[0][1:])] for r in T[1:]]
def spectral(A,cap):
    A=list(zip(*A))
    pos([[F(cap)**2*(i==j)-sum(x*y for x,y in zip(u,v))
          for j,v in enumerate(A)] for i,u in enumerate(A)])
def prod8(x,y):
    v=0
    while y:
        if y&1: v ^= x
        x = (x<<1) ^ (0x11b if x>=128 else 0)
        y >>= 1
    return v
I=range(b)
mul=np.array([[prod8(i,j) for j in I] for i in I],dtype=np.int64)
inv = [0]+[next(y for y in I if mul[x,y]==1) for x in range(1,b)]
W=1-2*(mul&1)
assert np.array_equal(W@W,b*np.eye(b,dtype=np.int64))
def rot(x,r): return ((x<<r)|(x>>(8-r)))&255
def aes_box(x):
    u=inv[x]
    return 99^u^rot(u,1)^rot(u,2)^rot(u,3)^rot(u,4)
sbox=[aes_box(i) for i in I]
assert sorted(sbox)==list(I) and sbox[:4]==[99,124,119,123]
C=np.zeros_like(W)
for x,y in product(I,repeat=2):
    C[sbox[x]^sbox[x^y],y]+=1
M=np.array([[ [2,3,1,1][(j-i)%4] for j in range(4)] for i in range(4)])
N=np.array([[ [14,11,13,9][(j-i)%4] for j in range(4)] for i in range(4)])
def subsets(U):
    return [t for h in range(len(U)+1) for t in combinations(U,h)]
masks=subsets(range(4))
def kernel(rows,n):
    A=np.array(rows,dtype=np.int64).reshape((-1,n))
    piv=[]
    for j in range(n):
        idx=next((i for i in range(len(piv),len(A)) if A[i,j]),None)
        if idx is None: continue
        r=len(piv)
        A[[idx,r]]=A[[r,idx]]
        L=mul[inv[A[r,j]],A[r]]
        A ^= mul[A[:,j,None],L[None,:]]
        A[r]=L
        piv.append(j)
    free=[h for h in range(n) if h not in piv]
    V=np.zeros((n,len(free)),dtype=np.int64)
    V[free,range(len(free))]=1
    if piv: V[piv,:]=A[:len(piv),free]
    return V
def gfprod(A,B):
    return np.bitwise_xor.reduce(mul[A[:,:,None],B[None,:,:]],axis=1)
assert np.array_equal(gfprod(M,N),np.eye(4,dtype=int))
for U in (M,N):
    for h in range(1,5):
        for J,L in product(combinations(range(4),h),repeat=2):
            assert kernel(U[np.ix_(J,L)],h).shape[1]==0

def tables():
    assert np.all(C.sum(0)==b) and np.all(C.sum(1)==b)
    for A in (C,C.T):
        D=A[1:,1:]
        assert (D==4).sum()==k and np.all((D==4).sum(0)==1)
        assert np.all((D==2).sum(0)==126) and D.min()==0
        V=(W@A)[1:,1:]
        assert abs(V).max()<=32 and (V**2).sum(0).max()<=67584
        assert (V**4).sum(0).max()<=36077568
    D=(C[1:,1:]>0).astype(np.int64)
    E=(C[1:,1:]==4).astype(np.int64)
    assert (D@D).max()==82 and (D@D+31*(E@E)).max()==106
    v2=F(33,32)
    v4=F(36077568,b**4)
    def B(i):return F(126*2**i+4**i,b)
    peak=[F(106,8)]
    for d in (2,3,4):
        m=2*d-1
        e=5-d
        total=F(1)
        for z in range(d-1):
            r=d-1-z
            L=m-z
            v=up(v2**(4*r-L)*v4**(L-2*r)) if L<=4*r else F(v4**r,8**(L-4*r))
            total+=comb(m,z)*v
        for j in range(1,e+1):
            h=max(0,d-j)
            v=4**m
            if h:
                t,r=divmod(m,h)
                v=B(t)**(h-r)*B(t+1)**r
            total+=F(comb(e,j),b**min(j,d))*v
        peak.append(2**e*total)
    assert peak[0]==F(53,4) and all(x<y for x,y in zip(peak[1:],map(F,['9.169','4.819','2.499'])))
    print('q K caps for active-byte sums 5..8',*[float(x) for x in peak])

def byte_grams(C):
    # Numerator of Z*Z with denominator k b^2. W/16 is orthogonal.
    div=int(C.sum(0)[0])//b
    V=C.T@C
    assert div in (1,16) and not np.any(V%(div**2))
    H=k*(V//div**2)
    H[1:,1:]-=b*b
    H[0,0]=0
    grams={}
    for i,j in product((0,1),repeat=2):
        U=W@H if i else H
        U=U@W if j else U
        m=16**(i+j)*(4 if i==j else 1)
        assert not np.any(U%m)
        X=U//m
        den=k*b*b//(4 if i==j else 1)
        assert not np.any(X[0,:]) and not np.any(X[:,0])
        assert abs(X).max()<=17000 and 17000**3*65536<2**63
        grams[i,j]=(X,den)
        if i==j:
            T=X[1:,1:]*4+b*b
            assert np.all(T%k==0)
            T=T//k
            assert np.all(T.diagonal()==520)
            assert Counter(T.ravel().tolist())=={520:255,252:18360,256:28560,260:17850}
        else:
            assert F(int((abs(X)**3).sum()),den**3)<=F('.000001181')
    return grams

def coarse_marked(L,C,cap2=None,cap3=None):
    # Unnormalized indicators on the 15 nonzero input supports.
    # Each marked incidence tensor is a physical line or Fourier line.
    H=byte_grams(C)
    B=np.vstack((np.eye(4,dtype=np.int64),L))
    @lru_cache(None)
    def coeff(fixed,marked):
        V=kernel(B[list(fixed),:],4)
        T=gfprod(B[list(marked),:],V)
        r=T.shape[1]
        dual=int(r==2)
        if dual: T=kernel(T.T,len(marked))
        assert T.shape[1]==1 and T.min()>0
        line=tuple(int(z) for z in mul[inv[T[0,0]],T[:,0]])
        return dual,line
    @lru_cache(None)
    def inner(x,y):
        u,r=x
        v,s=y
        X,den=H[u,v]
        Z=1
        for p,t in zip(r,s):
            Z=Z*X[np.ix_(mul[p],mul[t])]
        return F(int(Z.sum())*16**(u+v),den**len(r))
    result={}
    for h,cap in ((2,cap2),(3,cap3)):
        parts=[np.full((15,15),F(0),dtype=object) for _ in range(4)]
        for Y in masks[1:]:
            G=parts[len(Y)-1]
            for J in combinations(Y,h):
                terms=[]
                marked=tuple(4+j for j in J)
                for i,S in enumerate(masks[1:]):
                    active=S+tuple(4+j for j in Y)
                    atoms=Counter()
                    extra=tuple(j for j in active if j not in marked)
                    for removed in subsets(extra):
                        d=len(active)-4-len(removed)
                        if not 0<d<h:continue
                        fixed=tuple(j for j in range(8) if j not in active or j in removed)
                        atoms[coeff(fixed,marked)]+=(-1)**len(removed)
                    if atoms: terms.append((i,atoms))
                for i,P in terms:
                    for j,R in terms:
                        G[i][j]+=F(sum(P[x]*R[y]*inner(x,y) for x in P for y in R),k**(len(Y)-h))
        result[h]=[q*A for A in parts]
        if cap is None:continue
        G=sum(parts)
        pos([[cap**2*k**len(S)*(i==j)-G[i][j] for j in range(15)]
             for i,S in enumerate(masks[1:])])
        print('marked',h,'scaled HS',float(up(q*sum(G[i][i]/k**len(s) for i,s in enumerate(masks[1:])))),'scaled operator cap',float(cap*65536))

    return result

def marked_bound(i,j,cap):
    h=i+j
    A=[]
    for n in range(i,5):
        row=[]
        for m in range(j,5):
            d=n+m-4
            val=0
            if d>=1:
                w=comb(n+m-h,d-1)
                if h==2: val=w*k
                if h==3: val=(w+(16*comb(n+m-h,d-2) if d>=2 else 0))*k*up(k-1)
                if h==4:
                    assert i==j==2
                    val=w*k*(k-1)
                    if d>=2: val+=comb(n+m-h,d-2)*k**2
                    if d>=3: val+=comb(n+m-h,d-3)*k*(k-1)*b
            row.append(val*up(F(comb(4,m)*comb(m,j)*comb(4,n)*comb(n,i),k**(n+m))))
        A.append(row)
    spectral(A,F(cap)/(65536*a**h))

def support_count(m):
    return sum((-1)**j*comb(m,j)*b**max(m-4-j,0) for j in range(m+1))
def hs_sq(h,r):
    l=min(r,h-r)
    if not l: return F(0)
    if l==1:
        return b**(r-1)*sum(s*abs(F(z,b*b)-F(1,k))**h
                    for s,z in ((255,520),(18360,252),(28560,256),(17850,260)))
    x=F(520,b*b)-F(1,k)
    y=F(1,k)-F(252,b*b)
    return b**(r-l)*k**l*(x**h+sum(comb(h,i)*k**(l-i)*x**i*y**(h-i) for i in range(l)))

def hs(i,j):
    h=i+j
    total=F(0)
    for n in range(max(i,1),5):
        for m in range(max(j,1),5):
            L=m+n
            d=L-4
            if not h:
                price=(support_count(L)-F(k**L,Q))**2
            elif h==3 and d>=2:
                x,y=comb(L-h,d-1),comb(L-h,d-2)
                price=x*x*hs_sq(3,1)+y*y*hs_sq(3,2)+2*x*y*16*F('.000001181')
            else:
                price=sum(comb(L-h,d-r)*up(hs_sq(h,r)) for r in range(1,min(d+1,h)))**2
            total+=F(comb(4,n)*comb(n,i)*comb(4,m)*comb(m,j),k**(L-h))*price
    return up(q*total)
def comparison():
    # Distinguish the exact signed coarse matrix from an absolute majorant.
    # Conjugate the signed coarse matrix by a diagonal square root in each PSD test.
    for sign in (1,-1):
        pos([[F('6.269')*F(k**i,comb(4,i))*(i==j)
              +sign*65536*(support_count(i+j)-F(k**(i+j),Q)) for j in range(1,5)] for i in range(1,5)])
    marked_bound(1,1,'1.094')
    marked_bound(1,2,'1.945')
    marked_bound(2,2,'1.426')
    x,y=F('.00005747'),F('.00004503')
    coarse_marked(M,C,x,y)
    coarse_marked(N,C.T,F('.00005650'),y)
    special={(0,0):F('6.269'),(0,1):F(0),(0,2):65536*x,(0,3):65536*y,
             (1,1):F('1.094'),(1,2):F('1.945'),(2,2):F('1.426')}
    R=range(5)
    U=[[special.get(tuple(sorted((i,j))),65536*a**(i+j)) for j in R] for i in R]
    H=[[hs(i,j) for j in R] for i in R]
    pos([[F('9.514')*(i==j)-U[i][j] for j in R] for i in R])
    total=sum(x*x for row in H for x in row)
    moment=sum(sum(min(H[l][i]*U[l][j],H[l][j]*U[l][i]) for l in R)**2 for i,j in product(R,repeat=2))
    assert total<4157 and moment<76800
    print('scaled operator < 9.514, scaled HS squared',float(total),'scaled fourth Schatten moment',float(moment))
    for row in H: print('HS',*[round(float(x),7) for x in row])

if __name__=='__main__':
    tables()
    comparison()
