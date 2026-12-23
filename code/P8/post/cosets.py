"""Exact support means and deviations from support means, two active inputs."""
import pairweight as pw
from energy import *
from supportline import root3
import json
N0=k*k
bits=[0,19,21,21,23]
orbit=[(0,0),(0,1),(0,2),(0,4),(0,5),(4,4),(4,5)]
sg=[0,5]
dg=[1,2,3,4,6]
def check_grid():
    assert 4000**4*N0<2**64
    assert 16320*66**3*k**3<2**62
    for h in range(1,5):
        s=comb(4,h)*66**h;t=16320*comb(3,h-1)*66**(h-1)
        assert (s+t)*128<2**53 and (s*128**2+130*t)*128<2**53
        assert s*128**4+4*t*130**2<2**53
        # Here each input can have its own mass on the four zero-byte lines.
        assert 2*(comb(4,h)+F(comb(3,h-1)*520,64))/Q+F(comb(4,h)*k**h,Q**2)<F(1,2**26)
    assert 130**2*255*255*4<2**63
@lru_cache(None)
def cosets():
    A=np.loadtxt(here/'cosets.txt',dtype=np.int64).reshape(7,2,k,16)
    assert np.all(A[:,:,:,0]==N0)
    assert np.array_equal(A[:,0].sum(1),A[:,1].sum(1))
    assert np.array_equal(A[sg,0],A[sg,1])
    assert int(abs(A).max())<2**48
    R={}
    for r in range(7):
        for s in range(1,16):
            h=s.bit_count()
            d=F(int(A[r,0,:,s].sum()),k**3*64**h)
            w=F(2*(-1)**h*(k-b*h),k*Q)+F(k**h,Q**2)
            R[r,s]=d+w
            if r in sg:assert R[r,s]>=0
    return A,R
@lru_cache(None)
def mean(r,h):
    return sum(x for (i,s),x in cosets()[1].items() if i==r and s.bit_count()==h)
# Outward grid 2^-42 for g(x)=G e_mean. Apply corrections only after contraction.
scale=2**42
@lru_cache(2)
def rawsum(h):
    A,_=cosets()
    s=[j for j in range(1,16) if j.bit_count()==h]
    assert int(abs(A).max())*len(s)<2**63
    B=A[:,:,:,s].sum(-1)
    E=C[1:,1:]//2
    assert int(abs(B).max())*128**2<2**63
    idx=mt[1:,np.array(inv[1:])]-1
    V=E.T@B[:,:,idx]@E
    assert V.shape==(7,2,k,k)
    for r in range(7):
        for j in range(2):
            assert int(V[r,j].astype(object).sum())==128**2*k*int(B[r,j].sum())
    # Covariances are needed only with the support mean taken on the right.
    out={}
    for r in range(7):
        for j in range(2):
            T=raw(0)[0][int(orbit[r][j]==4 or orbit[r][j]==5)]
            P=V[r,j].astype(object)
            den=128**2*N0*64**h
            w=F((-1)**h,Q)*(2*comb(4,h)-F(b*h*comb(4,h),k))+F(comb(4,h)*k**h,Q**2)
            u=F(-(-1)**h*comb(3,h-1),64*Q)
            if r in sg:w-=mean(r,h)
            z=P*scale//den
            z+=np.array([scale*(w+u*i)//1 for i in range(521)],dtype=np.int64)[T]
            d=np.array(z,dtype=np.int64)
            assert np.array_equal(d,z) and abs(d).max()<2**39
            out[r,j]=abs(d)+2
    return out

def root(x,d):
    if d==2:return up(x)
    if d==3:return root3(x)
    assert d==4
    return up(up(x))

@lru_cache(None)
def summaries(h):
    V=rawsum(h)
    res={}
    for d in (2,3,4):
        vals=[V[i,0].astype(object)**d for i in sg]
        res[d]=max(int(x.sum()) for x in vals),max(pw.squares(x) for x in vals)
    return res,F(max(int(x.max()) for (i,j),x in V.items() if i in dg),scale)
def weight(n):
    u,x,y=pw.params(n)
    return u*N0**2,x+y
def dev(h,n,d):
    U,E=weight(n)
    s,z=summaries(h)[0][d]
    return (F(s,N0)*U+up(E*U*z))/scale**d
def aperture(n):
    for h in range(1,5):
        print('h, same, distinct, spec, mean deviation L2',h,*map(float,[max(mean(i,h) for i in sg),max(abs(mean(i,h)) for i in dg),summaries(h)[1],up(dev(h,n,2)/weight(n)[0])]))
if __name__=='__main__':
    check_grid()
    if '--full' in sys.argv:assert (here/'cosets.txt').read_text()==run('cosets','')
    aperture(3)
    aperture(4)

