"""Moment envelopes for the D2 to D3 entries, before rounding off a common label."""
from events import *
from itertools import combinations
import platform,io
D=F(520,65536)-F(1,k)
E=F(1,k)-F(252,65536)
pairs=list(combinations(range(4),2))
z=np.arange(1,b)
def conv(c):return mt[c,1:]-1

@lru_cache(None)
def line(r,i=3,adj=1):
    P,L=at(1,adj)
    u,v=pairs[r]
    t=mt[L[i,u],inv[L[i,v]]]
    y=L[:,u]^mt[t,L[:,v]]
    assert y[i]==0 and len(np.flatnonzero(y))==3
    pos=(i-1)%4
    t0=inv[y[pos]]
    return tuple(int(x) for x in [*mt[t0,np.roll(y,3-i)[:3]],t0,mt[t0,t]])
@lru_cache(None)
def tags(r):
    P,L=at(1,1)
    u,v=pairs[r]
    out=np.zeros((k,k),dtype=np.int64)
    for i in range(4):
        *_,c,d=line(r,i)
        p=P[conv(c)].T@P[conv(d)]
        A=p==520*256
        assert p.max()==520*256 and not np.any(out[A]) and (A.sum(0)==1).all() and (A.sum(1)==1).all()
        out[A]=i+1
    return out
def valid(G,u):
    # Repeated squaring on the nonzero multiplicative group, using integer arrays.
    ratio=mt[np.array(inv)[1:,None],z]-1
    assert np.array_equal(G,G.T) and np.array_equal(G,G[0][ratio])
    g=G[0].astype(object)
    t=(k*g-sum(g))*u.denominator
    d=k*B**4*u.numerator
    for i in range(8):
        if sum(abs(t))<=d:return True
        if i>=7:return False
        t=t@t[ratio]
        d*=d
    return False
def formula(r,which):
    P,L=at(1,1)
    *_,c,d=line(r)
    X,Y=P[conv(c)],P[conv(d)]
    if which==0:
        G=(X@X.T)*(Y@Y.T)
        m,l=k*k,F(1)
        tests=('.000056','.0000576')
    else:
        A=tags(r)
        i,j=np.nonzero((A>0) if which==1 else (A==4))
        T=X[:,i]*Y[:,j]
        v=T.sum(1)
        assert v.min()==v.max() and len(i)==(4 if which==1 else 1)*k
        m,l=len(i),F(int(v[0]),B**2)
        assert 4*k*64**4<2**53
        g=T.astype(float)
        G=(g@g.T).astype(np.int64)
        tests=(('.00000294','.0000032') if which==1 else ('.00000151','.0000016'))
    assert m<=l*k*k
    assert (G.sum(0)==G[0].sum()).all()
    t=F(int(G[0].sum()),B**4)
    u=next(F(x) for x in tests if valid(G,F(x)))
    return l/(k*k),(t-l/k-u)/k,u
@lru_cache(None)
def grid():
    H=(F(1,k*k),E**2-2*a*a/(k*k),2*a*a/k+D**2)
    allrows=[]
    for r in range(6):
        rows=[H]+[formula(r,i) for i in range(3)]
        allrows.append([[ceil(x*2**38) for x in row] for row in rows])
    return np.array(allrows,dtype=np.int64)
def buf():
    P,L=at(1,1)
    assert P.min()>=0 and P.max()<=64 and (P.sum(1)==4096).all()
    T=np.stack([np.stack([P[:,conv(j)] for j in line(r)[:3]]+[P[conv(j),:] for j in line(r)[3:]]) for r in range(6)])
    assert T.shape==(6,5,k,k)
    assert max(abs(grid().ravel()))<2**25
    return np.concatenate((grid().ravel().astype('<i4').view('uint8'),T.ravel().astype('uint8'))).tobytes()
def rebuild():
    assert sys.byteorder=='little'
    src=buf()
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'grid'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        subprocess.run(['clang++','-std=c++17','-O3',str(here/'hypergrid.cpp'),*lib,'-o',str(exe)],check=True)
        raw=subprocess.run([str(exe)],input=src,stdout=subprocess.PIPE,check=True).stdout
        A=np.frombuffer(raw,dtype='<i8')
        print('grid peaks',*A[:3],flush=True)
        if '--add' in sys.argv:(here/'hyperpeaks.txt').write_text(' '.join(map(str,A[:3]))+'\n')
        assert list(A[:3])==list(map(int,(here/'hyperpeaks.txt').read_text().split()))
        return A[3:].reshape(3,6,k,k)
@lru_cache(None)
def table():
    A=np.load(here/'hypergrid.npz',allow_pickle=False)['rows']
    assert A.shape==(3,6,k,k) and A.dtype==np.int64 and A.min()>0
    assert np.all(A[1:]<=A[:-1])
    return A
def check():
    assert 64**3*k<2**26 and k*64**6<2**44
    assert 2**25*((2**26+1)**2+2**52+2**44)<2**100
    assert q*q*2**38/B**6==2**30 and (F(q,Q)**2-1)<F(1,2**30)
    assert 2**20*520*256<2**38 and 2**20*4096**3<=2**56
    assert 2**25*(520*256)**2<2**61 and 2**48*(520*256)**2<2**84
    print('grids',grid()[:,3,:].tolist(),flush=True)
    if '--generate' in sys.argv:np.savez_compressed(here/'hypergrid.npz',rows=rebuild())
    V=table()
    if '--full' in sys.argv:assert np.array_equal(rebuild(),V)
    mask=np.array([tags(i) for i in range(6)])
    for X in V:print(*[float(X[sel].max()/q) for sel in (mask==4,mask==0,(mask!=4)&(mask!=0))])
    print('PASS three Schur weight tables')
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    check()
