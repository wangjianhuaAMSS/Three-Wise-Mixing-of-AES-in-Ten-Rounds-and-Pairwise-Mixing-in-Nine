"""Exact sizes of mixed rows, in the reverse Fourier orientation."""
from frow import *
import io
def rebuild(adj=1):
    P,L=at(1,adj)
    buf=' '.join(map(str,np.concatenate([L.ravel(),mt.ravel(),P.ravel()])))
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'enum'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        subprocess.run(['clang++','-O3','-std=c++17',str(here/'backpair.cpp'),*lib,'-o',str(exe)],check=True)
        o=subprocess.run([str(exe)],input=buf,capture_output=True,check=True,text=True)
        return np.loadtxt(io.StringIO(o.stdout),dtype=np.int64)
if __name__=='__main__' and '--generate' in sys.argv:
    np.savez_compressed(here/'backpair.npz',rebuild())


@lru_cache(None)
def data2():
    data=np.load(here/'backpair.npz',allow_pickle=False)['arr_0']
    if '--full' in sys.argv:assert np.array_equal(rebuild(),data)
    P,L=at(1,1)
    assert P.max()<=64 and (P.sum(0)==4096).all()
    assert data.dtype==np.int64 and data.shape==(2*k*k,5)
    A=data.reshape(2,k,k,5).transpose(3,0,1,2)
    assert np.array_equal(A[:,1],A[:,1].transpose(0,2,1))
    for j in (1,2):
        assert all(mt[L[r,0],L[t,j]]!=mt[L[r,j],L[t,0]] for r,t in combinations(range(4),2))
        z=sum(P[mt[inv[r[0]],1:]-1].T@P[mt[inv[r[j]],1:]-1] for r in L)
        assert np.array_equal(z,A[0,j-1])
    for h in supp:
        assert B**2*comb(4,h)*66**h+4*64**2*comb(3,h-1)*16320*66**(h-1)<2**53
    assert (A[1:]>=0).all() and A[1:].max()<2**44
    out=[]
    # 2^44 times the centering adjustment; denominator cleared in Python integers.
    for r,T in enumerate(A[1:],1):
        def correction(m):
            t=(-1)**r*(comb(4,r)-F(comb(3,r-1)*m,2**16))
            return ceil(2**44*(2*t/Q+F(comb(4,r)*k**r,Q**2)))
        delta={int(m):correction(int(m)) for m in np.unique(A[0])}
        Y=T+np.vectorize(delta.get,otypes=[np.int64])(A[0])
        assert Y.min()>=0
        out.append(Y)
    # The same block summed in the opposite direction provides a cross-check.
    x=F(msum(out[1]),2**44)
    y=F(msum(frequencies()[1]),q)
    assert x-2*F(6*k*k,2**44)<=y and y-F(6*k*k,q)<=x
    return A[0],out
def sq2(X):return F(4*int((X[0].astype(object)**2).sum())+2*int((X[1].astype(object)**2).sum()),2**88)
rare=B**2*520//65536
def classify():
    # At most one output coordinate attains the exceptional zero probability.
    P,L=at(1,1)
    values=[]
    for j in (1,2):
        x=sum((P[mt[inv[r[0]],1:]-1].T@P[mt[inv[r[j]],1:]-1]==rare).astype(int) for r in L)
        assert x.max()==1 and x.sum()==4*k and (x.sum(1)==4).all() and (x.sum(0)==4).all()
        values.append(x)
    return np.array(values)
def verify():
    lost,X=data2()
    z=classify()
    assert F(int(sum(X)[z==0].max()),2**44)<F('.002688')
    assert F(int(sum(X).max()),2**44)<F('.007934')
    assert sq2(sum(X))<F('2.711')
    for h,Y in enumerate(X+[sum(X)],1):
        print(h,'max normal exceptional all; total squared',float(Y[z==0].max()/2**44),
              float(Y[z>0].max()/2**44),float(Y.max()/2**44),float(sq2(Y)))
    print('PASS reverse mask two')
if __name__=='__main__':verify()

