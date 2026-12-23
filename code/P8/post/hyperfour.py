"""Whole-word sources read on a particular pair of nonzero positions."""
from events import *
from local import gfprod
def inputs():
    C,L=at(1,0)
    assert (C>=0).all() and C.max()<=64
    data=C.astype('uint8').tobytes()
    P,M0=at(1,1)
    assert np.array_equal(P,C.T)
    assert np.array_equal(gfprod(L,M0),np.eye(4,dtype=int))
    assert np.array_equal(np.roll(L,1,axis=0),np.roll(L,-1,axis=1))
    for i in (1,2):
        A=gfprod(M0[:,[0,i]],np.indices((k,k)).reshape(2,-1)+1)
        X,Y=A[:,A.min(0)>0][:2]
        U,V=A[:,A.min(0)>0][2:]
        assert len(X)==k*(k-4) and len(np.unique(256*U+V))==len(X)
        for row in (X,Y):
            t=np.zeros((k,k),dtype='uint8')
            t[U-1,V-1]=row
            data+=t.tobytes()
    return data
def generate():
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'test'
        flags=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        subprocess.run(['clang++','-O3','-std=c++17',str(here/'hyperfour.cpp'),*flags,'-o',str(exe)],check=True)
        return subprocess.run([str(exe)],input=inputs(),stdout=subprocess.PIPE,check=True).stdout.decode()
raw=here/'hyperfour.txt'
if __name__=='__main__':
    if '--generate' in sys.argv:raw.write_text(generate())
    if '--full' in sys.argv:assert generate()==raw.read_text()
    print(raw.read_text(),end='')

@lru_cache(None)
def limits():
    from triples import d0,e0
    C,L=at(1,0)
    assert k*k*64**4<2**53 and k**4*((2**33+4096)//4096)**4<2**128
    assert F(B**4*k*k,q*Q)<1
    data=[tuple(map(int,x.split())) for x in raw.read_text().splitlines()]
    assert [t[0] for t in data]==[1,2]
    assert all(0<m<M<2**33 and 0<w<2**128 for i,m,M,w in data)
    l=min(F(m,B**4) for i,m,M,w in data)
    h=max(F(M,B**4) for i,m,M,w in data)
    def power(t):return F(int((C**t).sum(0).max()),B**t)
    d=power(4)
    lo,hi=(1-v4)/b,(1+v4)/b
    # l,h concern exactly two nonzero coordinates. A line is already removed.
    R=[(F(0),d),(l,h),(lo-3*h-3*d,hi-3*l),(1-4*hi+6*l,1-4*lo+6*h+8*d)]
    D=[F(comb(4,i)*q,k**i)*max(F(k**i,Q)-x,y-F(k**i,Q))**2 for i,(x,y) in enumerate(R,1)]
    U=higher(4,power,True)
    H=[D[i-1]+sum(U[i,j] for j in range(1,i+1)) for i in range(1,5)]
    c=D[1]
    # On each support the unscaled squared mass is <= d^2 and
    # each marginal is pointwise <= d.
    z1=12*q*a*a/k*(h*d-l*l/k)
    z2=6*q*(d0*d0*d*d+2*d0*e0*h*d+e0*e0*h*h)
    assert min(z1,z2)>0
    H[1]=min(H[1],c+z1+z2)
    # Upper bounds restricted to four permutation graphs per support.
    rare=(up(4*(c+2*z1)/k)+up(z2))**2
    return H,rare
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    H,z=limits()
    print('reverse',*map(float,H),float(sum(H)),float(z))
    print('PASS D4 to D2 probabilities and reverse energy')

