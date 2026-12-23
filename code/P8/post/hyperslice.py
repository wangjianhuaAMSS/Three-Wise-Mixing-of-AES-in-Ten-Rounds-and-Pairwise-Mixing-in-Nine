"""Mass and marginal norm for a D2 column on each of the four partially active supports."""
from hypergrid import *
import backpair
from math import isqrt
def rotated(r,i):
    a,b=pairs[r]
    u,v=(a+3-i)%4,(b+3-i)%4
    return pairs.index(tuple(sorted((u,v)))),u>v
def restore(X):
    assert X.shape[-3:]==(6,k,k)
    def block(r,i):
        s,t=rotated(r,i)
        y=X[...,s,:,:]
        return y.swapaxes(-1,-2) if t else y
    return np.stack([np.stack([block(r,i) for i in range(4)]) for r in range(6)])
A=2**58
@lru_cache(None)
def masses(adj=1):
    P,L=at(1,adj)
    assert np.array_equal(np.roll(L,1,0),np.roll(L,-1,1))
    G=(P.T@P)//1024
    assert np.array_equal(G*1024,P.T@P) and G.max()==130
    assert 130**3*520*256<2**53 and 130**3*(520*256)**2<2**63
    assert F(2**35*520*256,Q)<2**21 and 2**26*k**3*(F(q,Q)**2-1)<2**19
    rows=[]
    for r in range(6):
        x,y,z,u,v=line(r,adj=adj)
        assert z==1
        g=np.prod([G[np.ix_(conv(c),conv(c))] for c in (x,y,z)],axis=0)
        m=P[conv(u),:].T[:,None,:]*P[conv(v),:].T[None,:,:]
        p=m.sum(2)
        assert p.max()<=520*256
        if adj:assert np.array_equal(p==520*256,tags(r)==4)
        X=(m.reshape(-1,k).astype(float)@g.astype(float)).reshape(m.shape).astype(np.int64)
        h=(m*X).sum(2)-p*2**35+2**26*k**3
        rows.append(h)
    d=restore(np.stack(rows))
    if not adj:return d+2**19,d-2**21
    # Check that the list of marked positions rotates in the same way.
    E=restore(np.stack([tags(r)==4 for r in range(6)]))
    R=np.stack([tags(r) for r in range(6)])
    assert np.array_equal(E,R[:,None,:,:]==np.arange(1,5)[None,:,None,None])
    assert d.min()>2**21 and d.max()<A//100
    x0=d+2**19
    assert F(int(x0[~E].max()),A)<F('.000548')
    assert F(int(x0[E].max()),A)<F('.005790')
    return x0,d-2**21
def full():
    _,T=backpair.data2()
    H=sum(T)
    def rot(i,j):
        t=(j-i)%4
        return H[t-1] if t<3 else H[0].T
    U=np.stack([rot(i,j) for i,j in pairs])
    s=(4*k+6*k*k)*2**26
    x,y=masses()
    R=(U<<14)-y.sum(1)-s
    assert R.min()>0 and np.all(R<2**55)
    return R
@lru_cache(None)
def boundary():
    # Since nonzero columns are permuted by a simultaneous scaling,
    # it suffices to evaluate the slice at unit slope.
    P,L=at(1,1)
    assert sorted(map(bytes,P.T))==sorted(map(bytes,P[mt[1:,1:]-1,0]))
    u=P.T[:,None,:]*P.T[None,:,:]
    G=(P.T@P)//1024
    assert np.max(G-np.eye(k,dtype=np.int64)*130)<=65
    assert (P**2).sum(0).max()==520*256
    assert 520*256*64*64**3<2**53
    t=u.reshape(-1,k).astype(float)
    m=(t@P.T.astype(float)).astype(np.int64)
    v=((t*t)@(P.T.astype(float)**2)).astype(np.int64)
    assert int(m.max())<2**24 and int(v.max())<2**44
    assert 65**2*(2**48+3*2**44)<2**63
    assert F(k*k*2**36)*(F(q,Q)**2-1)<2**22
    H=65**2*(m*m+3*v)-(m<<33)+k*k*2**36+2**22
    assert H.min()>0
    R=(H+(1<<37)-1)>>37
    assert int(R.max())**2*k<2**63
    I=u.sum(2).ravel()==520*256
    s=(R*R).sum(1)
    return tuple(up(F(int(s[e].max()),2**62)) for e in (~I,I))
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    for j,Y in enumerate(masses()[0]):
        print(j,'d3',Y.max()/A)
    H=full()
    print('full',H.min()/A,H.max()/A,H.mean()/A)
    assert F(int(H.max()),A)<F('.000724121')
    t,w=boundary()
    print('slice',float(t),float(w))
    assert t<F('.00004773') and w<F('.000418')
    print('PASS D3, D4 energy and D3 marginal')

