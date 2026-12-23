"""Bounds indexed by input/output support sizes and centered byte counts."""
from byte import *
from local import masks,kernel,gfprod,coarse_marked,support_count,pos
from math import prod
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'four'))
from one_high import cell
from events import at
blocks=tuple((h,j) for j in range(1,5) for h in range(j,5))
sizes=np.array([k**len(t) for t in masks[1:]],dtype=object)
diag=np.diag(sizes)
K=np.array([[65536*(support_count(len(I)+len(J))-F(k**(len(I)+len(J)),Q)) for I in masks[1:]] for J in masks[1:]],dtype=object)
assert not K.sum(0).any()

def eig(H,M,den=10**7):
    v=np.sqrt(np.array(M.diagonal(),dtype=float))
    x=np.linalg.eigvalsh(np.asarray(H,dtype=float)/np.outer(v,v))[-1]
    c=F(ceil(den*x)+1,den)
    assert all(isinstance(x,(int,F)) for x in H.flat)
    pos((M*c-H).tolist())
    return c

@lru_cache(None)
def coarse(f,adj):
    P,L=at(f,adj)
    X=np.zeros((256,256),dtype=np.int64)
    X[0,0]=4096
    X[1:,1:]=P
    table=coarse_marked(L,X)
    V={(h,j):table[j][h-1] for h,j in blocks[4:] if j<=3}
    V[4,4]=q*a**8*(diag-np.outer(sizes,sizes)*F(1,Q))
    assert all(np.array_equal(t,t.T) and not t.sum(0).any() for t in V.values())
    return V

def pad(x):return np.vstack((np.eye(4,dtype=np.int64),x))
@lru_cache(None)
def directions(f,adj,A,h):
    P,L=at(f,adj)
    d=A+h-4
    assert d>=2
    m=0
    for T in combinations(range(4),h):
        Z=[r for r in range(4) if r not in T]
        for J in combinations(T,d):
            forms=[]
            for S in combinations(range(4),A):
                fixed=[x for x in range(4) if x not in S]+[4+x for x in Z]
                V=kernel(pad(L)[fixed,:],4)
                R=gfprod(L[list(J),:],V)
                H=kernel(np.column_stack((R,np.eye(d,dtype=np.int64))),2*d)
                assert np.array_equal(H[d:],np.eye(d,dtype=int))
                C=gfprod(V,H[:d])
                for r in S:
                    assert C[r].min()>0
                    forms.append(tuple(mt[inv[C[r,0]],C[r]]))
            m=max(m,max(forms.count(t) for t in forms))
    return m

@lru_cache(None)
def line(f,adj,A):
    P,L=at(f,adj)
    h=5-A
    # Gram rows after projection onto the marked positions.
    grids={}
    for S in combinations(range(4),A):
        for T in combinations(range(4),h):
            active=list(S)+[j+4 for j in T]
            V=kernel(pad(L)[[i for i in range(8) if i not in active]],4)
            v=gfprod(pad(L)[active,:],V)
            assert v.shape==(5,1) and v.min()>0
            g=mt[v[:,0,None],np.arange(1,256)]
            grids[S,T]=(g[:A]-1,g[A:]-1)
    out=[]
    den=k*128**2
    for j,m in enumerate((A,h)):
        R=P.T@P if j else P@P.T
        assert np.all(R%1024==0)
        H=k*(R//1024)-128**2
        d=int(abs(H).max())
        assert k*4*d**3<2**63
        norms={}
        for i in range(1,m+1):
            norms[i]=a**(2*i)
            if i==4:continue
            peak=0
            for u,x in grids.items():
                r=np.zeros(k,dtype=object)
                for v,y in grids.items():
                    if u[j]!=v[j]:continue
                    mats=[H[np.ix_(sx,sy)] for sx,sy in zip(x[j],y[j])]
                    Z=sum(prod(t) for t in combinations(mats,i))
                    assert int(abs(Z).max())*k<2**63
                    r+=abs(Z).sum(1)
                peak=max(peak,int(r.max()))
            norms[i]=min(norms[i],F(peak,k**(m-i)*den**i))
        out.append(norms)
    return out

@lru_cache(None)
def positive(f,adj,A,h,i,j,advanced=True):
    assert 0<i<=A and 0<j<=h
    op=cell(A,h,i,j)[0]
    d=A+h-4
    if d<=0:return op
    if advanced and d==1:
        X,Y=line(f,adj,A)
        op=min(op,up(q*X[i]*Y[j]))
    def full(A,h,i):
        v=comb(A,i)*min(F(1),F(comb(4,h)*b**max(d-i,0),k**(A-i)))
        if advanced and d>=i:
            overlap=F(comb(A,i),comb(d,i)) if d<min(2*i,A) else F(1)
            v=min(v,F(comb(4,h)*b**(d-i),k**(A-i))*overlap)
        return up(q*a**(2*(i+j))*v)
    if j==h:op=min(op,full(A,h,i))
    if i==A:op=min(op,full(h,A,j))
    def one(A,h,r):
        m=directions(f,r,A,h)
        n=A*comb(4,A)
        return up(F(q*comb(4,h)*comb(h,d),k**3))*a**(d+1)*(up(m*b**(d-1))+up(3*n*b**(d-2)))
    if advanced and d>=2 and i==1 and j==d:op=min(op,one(A,h,adj))
    if advanced and d>=2 and j==1 and i==d:op=min(op,one(h,A,1-adj))
    return op

def masses(f,adj,m):
    X=coarse(f,adj);Y=coarse(f,1-adj)
    M=np.array([[positive(f,adj,m,h,i,j,False) for i in range(1,m+1)] for h,j in blocks],dtype=object)
    v=eig(M.T@M,np.eye(m,dtype=object))
    S=[i for i,x in enumerate(masks[1:]) if len(x)==m]
    Z=np.ix_(S,S)
    b0=eig(sum(X.values())[Z],diag[Z])
    U=K[:,S]
    const=U@U.T*F(1,k**m)
    z=eig(const+sum(X for (h,j),X in Y.items() if h==m),diag)
    print('orientation',f,adj,'m',m,'v,b,z',*map(float,(v,b0,z)),flush=True)
    return v,b0,z
if __name__=='__main__':
    for m in (3,4):masses(1,1,m)
