"""An upper bound on the one-coordinate marginal of squared full-support columns."""
from events import *
from triples import rescale,rho
from local import gfprod
def rebuild():
    P,L=at(1,1)
    rescale(P)
    assert np.array_equal(np.roll(L,1,0),np.roll(L,-1,1))
    assert (P.sum(0)==B).all() and (P.sum(1)==B).all()
    assert ((P*P).sum(0)==520*256).all() and ((P*P).sum(1)==520*256).all()
    U,V=np.indices((k,k)).reshape(2,-1)+1
    result=[]
    for d in (1,2):
        Y=gfprod(L[:,[0,d]],np.stack((U,V)))
        mask=Y.min(0)>0
        T=Y[:,mask]-1
        assert mask.sum()==k*(k-4)
        raw=P[U[mask]-1,0]*P[V[mask]-1,:].T
        cnt=raw.sum(1)
        assert raw.max()<=4096 and cnt.max()<=B**2
        assert B**4*k<2**63
        x,y,h=0,0,0
        for row in T:
            order=np.argsort(row)
            assert np.array_equal(row[order],np.repeat(np.arange(k),k-4))
            A=raw[:,order].reshape(k,k,k-4)
            w=A.sum(2)
            x=max(x,int((k*(w*w).sum(1)-cnt**2).max()))
            v=(A*A).sum(2)
            assert int(v.max())**2*k<2**63
            y=max(y,int((v*v).sum(1).max()))
        for i,j in combinations(range(4),2):
            a0=T[i]*k+T[j]
            assert len(np.unique(a0))==len(a0)
            assert k*4096**2<2**53
            for w in range(0,k,16):
                C=raw[w:w+16]
                P0=np.full((len(C),k*k),-256.,dtype=float)
                P0[:,a0]+=C
                A=P0.reshape(-1,k,k)
                G=abs(A@A.swapaxes(1,2)).astype(np.int64)
                # Round the absolute values up on a coarser grid before squaring.
                V0=(G+255)>>8
                assert int(V0.max())**2*k*k<2**63
                h=max(h,int((V0*V0).sum((1,2)).max()))
        result.append([int(cnt.min()),int(cnt.max()),x,y,h])
    return result
import json
raw=here/'hyperspread.json'
def upper():
    data=json.loads(raw.read_text())
    assert len(data)==2 and all(len(t)==5 and min(t)>0 and t[0]<=t[1]<B**2 for t in data)
    m,M,w,v,z=[f(x) for f,x in zip((min,max,max,max,max),zip(*data))]
    e=max(F(k**4,Q)-F(m,B**2),F(M,B**2)-F(k**4,Q))
    r=up(F(w,k*B**4))
    n=up(F(v,B**8))
    h=up(F(z*65536,B**8))
    c0=(up(rho-F(1,k))*r+e/k)*up(a*a*r*r+e*e/k)/k**3
    c1=3*a*a/k**2*(a*up(h)+r*up(F(1,k)*up(F(1,k))))**2
    c2=(3*a**4/k+a**6)*rho*n
    return q*(c0+c1+c2)
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    if '--generate' in sys.argv:raw.write_text(json.dumps(rebuild())+'\n')
    if '--full' in sys.argv:assert rebuild()==json.loads(raw.read_text())
    print('D4 marginal',float(upper()))
    assert upper()<F('.000130')
    print('PASS D4 squared marginal')

