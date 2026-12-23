"""Exact positive Gram actions on D2 -> a fixed D3 mask."""
from energy import *
import io
P0=2**20
R0=2**40
@lru_cache(None)
def slice_data():
    a=np.load(here/'three_mask.npz')['arr_0']
    assert a.shape==(2*k*k,12) and a.dtype==np.int64
    if '--full' in sys.argv:
        v=run('three_mask','')
        assert np.array_equal(np.loadtxt(io.StringIO(v),dtype=np.int64),a)
    h,d,L=a.reshape(2,k,k,4,3).transpose(4,3,0,1,2)
    assert h.max()<=130 and d.max()<2**32 and d.min()>0
    # Check the centred sums separately.
    nums=d.sum(0)
    assert np.array_equal(h.sum(0),raw(0)[0])
    z=physical()[1]
    eps=4*k**3*F(q, Q**2)+F(8,Q)
    diff=nums-64*z
    assert max(abs(int(diff.max())),abs(int(diff.min())))<=64*q*eps+64
    for t,A in enumerate(d):
        assert np.array_equal(A[1],d[(t+2)%4][1].T)
    return d,L
def weights():
    d=slice_data()[0]
    return [(d[(-i)%4,int(i>=4)]+2**18-1)//2**18 for i in range(6)]
def rebuild():
    A=weights()
    assert max(int(x.max()) for x in A)<2**14
    buf=' '.join('1 '+str(x) for w in A for x in w.flat)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'gram23'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        subprocess.run(['clang++','-O3','-std=c++17',str(here/'gram23.cpp'),*lib,'-o',str(exe)],check=True)
        o=subprocess.run([str(exe)],input=buf,check=True,text=True,stdout=subprocess.PIPE)
        return np.loadtxt(io.StringIO(o.stdout),dtype=np.int64)
if __name__=='__main__' and '--generate' in sys.argv:
    np.savez_compressed(here/'gram23.npz',rebuild())


@lru_cache(None)
def actions():
    A=np.load(here/'gram23.npz')['arr_0']
    assert A.shape==(6*k*k,2) and A.dtype==np.int64 and A.min()>0
    if '--full' in sys.argv:assert np.array_equal(A,rebuild())
    y,z=A.T.reshape(2,6,k,k)
    w=np.array(weights())
    dx=sum(int(x) for x in z.flat)*P0
    dy=int((y.astype(object)*w).sum())
    assert dx-int(z.size)*P0<=dy and dy-int(w.sum())<=dx
    def arrange(t):
        a,b,c,d,e,f=t
        return np.array([[a,e],[d,f.T],[c,e.T],[b,f]])
    u=arrange(y)
    v=arrange(z)
    assert np.array_equal(arrange(w),(slice_data()[0]+2**18-1)//2**18)
    return u,v
def verify():
    n=k*(k+1)//2+k
    assert n*142**3*2**16<2**53
    assert 2**14*k*k*64<2**63
    assert 4*6*(n+1)*k**3*(2**14*k*k*64)*(64+16*130+130**2)<2**127
    d,L=slice_data()
    u,v=actions()
    print('energy',d.max()/64/q,L.max(),u.max()/R0,v.max()/R0)
    for i in [0,1]:
        print('group',i,'l uniform',u[:,i].sum()/R0,'mass',d[:,i].sum()/64/q)
    print('PASS positive Gram for D2 to D3 with all exact supports')
if __name__=='__main__':verify()


def joint():
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'marg23'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        subprocess.run(['clang++','-O3','-std=c++17',str(here/'marg23.cpp'),*lib,'-o',str(exe)],check=True)
        return np.loadtxt(io.BytesIO(subprocess.check_output([str(exe)])),dtype=np.int64)
if __name__=='__main__' and '--marginal' in sys.argv:
    np.savez_compressed(here/'marg23.npz',joint())

@lru_cache(None)
def marginal():
    T=np.load(here/'marg23.npz',allow_pickle=False)['arr_0']
    if '--full' in sys.argv:assert np.array_equal(T,joint())
    assert T.shape==(4*k*k,2) and T.dtype==np.int64 and T.min()>0
    assert 127*128//2*2*16*130**2*4<2**53
    J=T.reshape(4,k,k,2).transpose(3,0,1,2)
    R=[];d,U=slice_data()
    for B1 in J:
        V=np.stack([B1[1].T,B1[3].T,B1[1],B1[3]])
        R.append(np.stack([B1,V],1))
    assert np.array_equal(R[0],d)
    h=[mt[r[0],inv[r[1]]] for r in M]
    v=[mt[r[0],inv[r[2]]] for r in M]
    assert v==[inv[h[1]],inv[h[3]],h[1],h[3]]
    assert np.all(R[1]>=d*d//k)
    return R[1]
if __name__=='__main__':marginal()

