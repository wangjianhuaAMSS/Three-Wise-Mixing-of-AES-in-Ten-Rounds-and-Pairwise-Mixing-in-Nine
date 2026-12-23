"""Exact physical support means. Contractions of a full input mask against a centered pair."""
from endnorm import *
from events import at,B,mt,W,inv,combinations
from math import prod,lcm
from operators import eig
from local import support_count
active=masks[1:]
def indices(s):return tuple(i for i,S in enumerate(active) if len(S)==s or (s==0 and len(S)>2))
@lru_cache(None)
def FC(s):
    # Support indicators, zero discarded only at the end.
    return np.array([[F((-1)**len(set(S)&set(T))*k**len(set(S)-set(T)),65536)
                      for S in (active[i] for i in indices(s))] for T in active],dtype=object)
@lru_cache(None)
def hgram(h,j):
    if j==0:
        I=list(indices(h))
        return (K[I,:].T@K[I,:])*F(1,k**h)
    return parts(0)[h,j] if j>=2 else np.zeros((15,15),dtype=object)
@lru_cache(None)
def meanblock(s,t,h,j):
    return FC(s).T@hgram(h,j)@FC(t)
@lru_cache(None)
def grams(s,t,w):
    return sum(x*meanblock(s,t,h,j) for h,x in enumerate(w,1) for j in range(h+1) if j!=1 and x)
def mass(s):
    return np.diag([int(sizes[j]) for j in indices(s)]).astype(object)
def sqnorm(X,D=None):
    if not X.any():return F(0)
    if D is None:D=np.eye(len(X),dtype=object)
    assert X.shape==D.shape and (D==D.T).all() and (X==X.T).all()
    L=np.linalg.inv(np.linalg.cholesky(np.array(D,dtype=float)))
    e=np.linalg.eigvalsh(L@np.array(X,dtype=float)@L.T)[-1]
    c=F(ceil(float(e)*10**13)+max(1,ceil(abs(float(e))*.2)),10**13)
    positive(c*D-X)
    return c
def mixed(A,ds,dt):
    if not A.any():return F(0)
    H=A@np.diag([F(1,x) for x in dt.diagonal()])@A.T
    return root(sqnorm(H,ds))
@lru_cache(None)
def mean(s,w):return sqnorm(grams(s,s,w),mass(s))
@lru_cache(None)
def means(s,t,w):return mixed(grams(s,t,w),mass(s),mass(t))

def digits(S):return sum(1<<i for i in S)
def rot(t,j):return ((t<<j)|(t>>(4-j)))&15
def h(x,y,z,t):
    return (x+y+z+t,x*y+z*t+(x+y)*(z+t),x*y*(z+t)+z*t*(x+y),x*y*z*t)
def table():
    P,L=at(1,0)
    H=np.full((256,256),-64,dtype=np.int64)
    H[0,0]=16320
    assert (P.T@P%1024==0).all()
    H[1:,1:]+=P.T@P//1024
    assert int(abs(H[1:]).max())==66 and not H.sum(1).any()
    assert all(np.array_equal(H[np.ix_(t,t)],H) for t in mt[1:])
    assert all(np.array_equal(np.roll(L,j,0),np.roll(L,-j,1)) for j in range(4))
    return P,L,H

@lru_cache(None)
def pairmeans():
    # Column for a support indicator, prior to the first dual byte transition at the pair.
    # The ratio of the two nonzero pair values indexes its k rows.
    P,L,H=table()
    R=at(1,1)[1]
    assert np.array_equal(np.bitwise_xor.reduce(mt[R[:,:,None],L[None,:,:]],axis=1),np.eye(4,dtype=int))
    HW=H@W
    assert not HW[:,0].any() and int(abs(HW[1:]).max())<=512 and int(abs(HW).max())<=16384
    assert k*16384*512**3<2**63 and max(comb(4,j)*k*k*16320*66**(j-1) for j in range(1,5))<2**63
    out={}
    for s in (3,5):
        z=L[:,0,None]^mt[L[:,s//2],1:]
        assert ((z==0).sum(0)<=1).all()
        v=[H[x,0] for x in z]
        d={0:np.array(h(*v),dtype=object)}
        for S in active:
            if len(S)>=3:continue
            a=digits(S)
            if len(S)==1:y=mt[L[:,S[0]],1:]
            else:y=(mt[L[:,S[0]],1:][:,:,None]^mt[L[:,S[1]],1:][:,None,:]).reshape(4,-1)
            g=[]
            for cut in range(0,k,17):
                r=h(*(H[v[cut:cut+17,None],u[None,:]] for v,u in zip(z,y)))
                g.append(np.array([t.sum(1) for t in r],dtype=object))
            d[a]=np.concatenate(g,axis=1)
        for j,r in enumerate(R):
            # Mask of size three, including lower faces, via the orthogonal line.
            t=15^(1<<j)
            x=prod(HW[v[:,None],mt[u,1:][None,:]] for v,u in zip(z,r)).sum(1)
            assert not (x%b).any()
            G=np.zeros((4,k),dtype=object)
            G[3]=x//b
            d[t]=G-sum(g for m,g in d.items() if m&t==m)
        d[15]=-sum(d.values())
        assert len(d)==16
        # Terms constant over the left support disappear in the centering.
        for t in range(1,16):
            U=Q*d[t]+k**t.bit_count()*d[0]
            out[s,t]=k*U-U.sum(1)[:,None]
            assert not out[s,t].sum(1).any()
        assert not sum(out[s,t] for t in range(1,16)).any()
        if s==5:
            for t in range(1,16):
                assert np.array_equal(out[5,rot(t,2)],out[5,t][:,np.array(inv[1:])-1])
    return out
def residual_raw(s,t,w):
    x=pairmeans()[s,t]
    d=lcm(*(u.denominator for u in w))
    y=sum(int(d*u)*64**(3-h)*x[h] for h,u in enumerate(w))
    return y,d*64**4*Q*k
@lru_cache(None)
def links(w):
    # Return B2(center)^* B_t(mean) for t=1,2,H. Compute t=2 after P exactly up to a grid.
    P,L=at(1,0)
    orbit={1:[],2:[],0:[]}
    grid=2**34
    G=np.zeros((6,6),dtype=object)
    pairs=[digits(active[i]) for i in indices(2)]
    for s,repeat in [(3,4),(5,2)]:
        Z=[]
        for t in range(1,16):
            y,d=residual_raw(s,t,w)
            assert not y.sum()
            a0=t.bit_count()
            if a0!=2:
                orbit[int(a0==1)].append(F(repeat*k*int(y@y),k**a0*d*d)*a**4)
                continue
            y=grid*y//(d*k)
            assert int(abs(y).max())*B**2<2**63
            z=np.array(y,dtype=np.int64)[mt[np.asarray(inv[1:]),1:]-1]
            X=(P.T@z@P)//B**2
            Z.append((t,X.ravel()))
        Y=dict(Z)
        for r in range(repeat):
            V=np.array([Y[rot(t,(-r)%4)] for t in pairs])
            if int(abs(V).max())**2*k*k>=2**63:V=V.astype(object)
            G+=(V@V.T).astype(object)
    link=upper(up(sqnorm(G*F(1,grid**2)))+F(2*k*6,grid))
    return {2:link,1:root(sum(orbit[1])),0:root(sum(orbit[0]))}
if __name__=='__main__':
    for w in weights:
        print('support mean',*map(float,w),'squares',float(mean(1,w)),float(mean(2,w)),flush=True)
        print('link and 1-2, 1-H, 2-H',*[float(x) for x in [links(w)[2],means(1,2,w),links(w)[1],means(1,0,w),means(2,0,w),links(w)[0]]],flush=True)
    print('PASS support means and link')

