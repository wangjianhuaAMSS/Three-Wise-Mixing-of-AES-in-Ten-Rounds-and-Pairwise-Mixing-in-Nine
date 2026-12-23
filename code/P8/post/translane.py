"""Gram moments on one translated coordinate with three physical masks."""
from events import *
from itertools import combinations_with_replacement
tag=here/'translane.txt'
def base():
    P,M=at(1,1)
    H=P.T@P
    assert (H%1024==0).all()
    return P,M,H//1024
def matrices():
    C,M,G=base()
    R=1-2*(mt[1:,1:]&1)
    D=C.astype(np.float64)
    assert (D.sum(0)==4096).all() and 64**2*255<2**53
    J=((D.T*R[:,None,:])@D)/64
    assert np.array_equal(J,J.astype('int32')) and np.abs(J).max()<=440
    assert ((R@C)%16==0).all()
    L=(R@C)//16
    assert abs(L).max()<=32
    idx=mt[M,1:]-1
    assert 440*66**3*4096**2<2**53
    return D,G-64,J,L,idx
def generate():
    D,E,J,L,idx=matrices()
    W=(L[:,idx[0]]).transpose(1,0,2)@D.astype('int64')
    assert np.abs(W).max()<=32*4096
    assert 440*66**3*4096**2+2*32*4096*(2**32)<2**63
    for i,j in combinations_with_replacement(range(4),2):
        P=[E[np.ix_(v[i],v[j])] for v in idx[1:]]
        H=[np.ones_like(E)]
        for v in P:H.extend([t*v for t in H])
        norms=[[np.zeros(E.shape,dtype='int64') for _ in range(3)] for _ in H]
        for start in range(0,k,24):
            batch=slice(start,start+24)
            A=J[batch][:,idx[0,i]][:,:,idx[0,j]].copy()
            for m,t in enumerate(H):
                x=D.T@(A*t)@D
                Z=x.astype('int64')*(64**(3-m.bit_count()))
                if not m:
                    Z-=(W[i,batch,:,None]+W[j,batch,None,:])*2**32
                U=(np.abs(Z)+2**36-1)//2**36+1
                v=int(U.max())
                assert v<=2900 and 2900**4*k<2**63
                A2=U*U
                X,Y,R=norms[m]
                X+=A2.sum(0)
                Y+=(A2*A2).sum(0)
                R+=(A2*U).sum(0)
        for m,(X,Y,R) in enumerate(norms):
            def peak(Z):
                return max(int(t.max()) for t in [Z.sum(0),Z.sum(1)])
            A=peak(X.astype(object)**2)
            B=peak(Y.astype(object))
            S=peak(R.astype(object))
            H0=(P[0]*0+1)
            for z in range(3):
                if m>>z&1:H0*=P[z]
            den=64**(m.bit_count()+1)*4096**2
            C=D.T.astype('int64')@(H0*(E[np.ix_(idx[0,i],idx[0,j])]+64))@D.astype('int64')
            if not m:C-=den
            Z=(abs(C)*1+(den//2**18)-1)//(den//2**18)+1
            T=peak(Z.astype(object)**4)
            V=peak(Z.astype(object)**3)
            yield ' '.join(map(str,(i,j,m,A,B,S,T,V)))+'\n'

def load():
    rows=[list(map(int,v.split())) for v in tag.read_text().splitlines()]
    assert [v[:3] for v in rows]==[[i,j,m] for i,j in combinations_with_replacement(range(4),2) for m in range(8)]
    for h in range(4):
        assert abs(F(k**h*b-(1 if h==0 else 0),Q**2)-(F(2,Q) if h==0 else 0))*2**18<1
        assert (2*F(1,Q)+2*F(q,Q)**2/q)*2**16<1
    return rows
if __name__=='__main__':
    load()
    if '--full' in sys.argv:assert ''.join(generate())==tag.read_text()
    print('PASS one translated coordinate and three exact supports')
