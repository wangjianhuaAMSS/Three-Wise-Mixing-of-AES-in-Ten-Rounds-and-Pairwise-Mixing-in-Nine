"""Physical and Fourier column energies for both orbits of two active bytes."""
import io
from events import *
def rebuild(part):
    name=['energy','energy','energyf'][part]
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'test'
        subprocess.run(['clang++','-std=c++17','-O3',str(here/(name+'.cpp')),'-o',str(exe)],check=True)
        out=subprocess.check_output([str(exe)]+(['reverse'] if part==1 else []))
        return np.loadtxt(io.BytesIO(out),dtype=np.int64)
@lru_cache(None)
def raw(part):
    data=np.load(here/'energy.npz',allow_pickle=False)['arr_'+str(part)]
    if '--full' in sys.argv:assert np.array_equal(data,rebuild(part))
    assert data.dtype==np.int64 and data.shape==(2*k*k,3)
    X=data.reshape(2,k,k,3).transpose(3,0,1,2)
    assert np.array_equal(X[:,1],X[:,1].transpose(0,2,1))
    return X
S=q
def msum(x):
    return 4*int(x[0].sum())+2*int(x[1].sum())
def maxval(x):return F(int(x.max()),S)
@lru_cache(None)
def physical(reverse=0):
    p,x,y=raw(reverse)
    assert 0<=p.min() and p.max()<=520 and int(msum(p))==6*4*k*128**2
    assert 0<x.min() and x.max()<2**52 and 0<y.min() and y.max()<2**53
    def energy(v,m,j):
        bias=[(r*q*2**39*Q-comb(4,j)*k**j*q*2**52)//Q**2 for r in range(16385)]
        return (v-np.array(bias,dtype=np.int64)[m]+2**20-1)//2**20
    h3=energy(x,p,3)
    h4=energy(y,16384-p,4)
    total=(x+y-((q<<52)//Q)+2**20-1)//2**20
    miss=total-h3-h4
    v=F(S*q*(4*k+6*k*k),Q**2)
    assert int(miss.max())<=v+1 and int(miss.min())>=v-2
    assert 0<min(h3.min(),h4.min()) and max(total.flat)<2**26
    return total,h3,h4
@lru_cache(None)
def frequencies():
    X=raw(2)
    assert X.min()>=0 and X.max()<2**46
    p,x,y=raw(0)
    T=[z<<(6*(3-i)) for i,z in enumerate(X)]
    T.append(x+y-2**52-sum(T))
    out=[]
    for j,t in enumerate(T,1):
        assert 0<=t.min() and t.max()<2**52
        def adjust(m):
            z=(-1)**j*(comb(4,j)-F(comb(3,j-1)*m,64))
            return ceil(2**52*(2*z/Q+F(comb(4,j)*k**j,Q**2)))
        bias=np.array([adjust(m) for m in range(521)],dtype=np.int64)
        out.append((t+bias[p]+2**20-1)//2**20)
        assert out[-1].min()>=0
    diff=sum(out)-physical()[0]
    assert diff.min()>=0 and diff.max()<=4
    return out
def verify():
    assert 130**4<2**32 and (4*k*k+8*k)*130**4<2**48
    assert 128**4*130**4<2**63 and 128**2*16*16384*130**3<2**63
    assert 4*255**2*2**29<2**63
    for rev in (0,1):
        E=(C[1:,1:] if rev==0 else C[1:,1:].T)//2
        L=M if not rev else N
        T=raw(rev)[0]
        for z in (1,2):
            V=0
            for row in L:
                X=E[mt[inv[row[0]],1:]-1]
                Y=E[mt[inv[row[z]],1:]-1]
                V+=X.T@Y
            assert np.array_equal(V,T[z-1])
        for i,A in enumerate(physical(rev)):
            print('orientation/part peak, sum, square sum',rev,i,float(maxval(A)),float(F(msum(A),S)),
                  float(F(4*sum(int(x)**2 for x in A[0].flat)+2*sum(int(x)**2 for x in A[1].flat),S**2)))
    for i,A in enumerate(frequencies(),1):
        print('frequency weight peak and sum',i,float(maxval(A)),float(F(msum(A),S)))
    print('PASS physical, transposed and Fourier energies on two-byte inputs')
if __name__=='__main__':verify()
