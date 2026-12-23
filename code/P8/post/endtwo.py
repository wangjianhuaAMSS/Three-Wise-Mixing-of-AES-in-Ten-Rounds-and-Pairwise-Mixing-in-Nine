"""Centered two-byte inputs. Keep the exact physical zero-grade covariance."""
from endgram import *
import operators as op
@lru_cache(None)
def zero_cov():
    P,L=at(1,0)
    Z=np.zeros((4,4),dtype=object)
    for i,j in combinations(range(4),2):
        t=mt[L[:,i],np.array(inv)[L[:,j]]]
        assert len(set(t))==4
        R=np.array([(P[mt[x,1:]-1].T@P).T.ravel() for x in t],dtype=np.int64)
        assert all(int(y.sum())==k*B**2 for y in R)
        V=R*k-B**2
        assert not V.sum(1).any()
        Z+=V.astype(object)@V.T
    Z*=F(1,k**2*B**4)
    assert np.array_equal(Z,Z.T)
    return Z
@lru_cache(None)
def matrix_zero(w):
    # Columns on the four affine probabilities (after subtracting the mean).
    return np.array([[F(-b*(-1)**len(S),k**len(S))*int(i in S) for i in range(4)] for S in active],dtype=object)
def zgram(w):
    C=matrix_zero(w)
    return C.T@np.diag([w[len(S)-1]*k**len(S) for S in active])@C
def zbound(T):
    # Z and T are four by four psd. Test c Z - Z T Z > 0.
    if not T.any():return F(0)
    Z=zero_cov()
    return sqnorm(Z@T@Z,Z)
def zero(w):return zbound(zgram(w))
@lru_cache(None)
def compression(w,j):
    # In the 4-j constant positions: all active, or exactly one missing.
    m=4-j
    def g(d,e):
        x=F(0)
        for t in range(1<<m):
            v=w[j+t.bit_count()-1]
            r=(t^d).bit_count()+(t^e).bit_count()
            x+=v*(-1)**((t&d).bit_count()+(t&e).bit_count())*k**(r//2)
        return x/b**m
    t=(1<<m)-1
    y=g(t,t)
    if not m:return F(0),y,F(0)
    x=g(t-1,t-1)
    if m>1:x+=(m-1)*abs(g(t-1,t-2))
    z=abs(g(t,t-1))*up(m*k)
    assert min(x,y,z)>=0
    return x,y,z
@lru_cache(None)
def positive(j):
    # Unweighted grade j of the dual forward matrix, grouped by output weight.
    d0=F(520,65536)-F(1,k)
    e0=F(1,k)-F(252,65536)
    short=2*a*a/k+a**4
    over=8*a*a/k+a**4
    small=F(0)
    if j<=3:
        X,Y=op.line(1,0,2)
        small=q*(min(8*a*a/k,X[1])+X[2])*Y[j]
        small=min(small,sum(op.positive(1,0,2,3,i,j)**2 for i in (1,2)))
    large=q*[0,0,6,2,1][j]*a**(2*j+2)*F(comb(4,j),k**(4-j))
    if j==1:
        large=6*q*a*a*F(4,k**3)*(up(2*a*a/k+(k-1)*a**4)+3*up(short))**2
    large=min(large,sum(op.positive(1,0,2,4,i,j)**2 for i in (1,2)))
    return upper(small),upper(large)
@lru_cache(None)
def bygrade(w,j):
    if not j:return upper(zero(w))
    x,y,z=compression(w,j)
    u,v=positive(j)
    cap=max(w)*sum(gb.oh.comparison()[j][i]**2 for i in (1,2))
    return upper(min(cap,x*u+y*v+2*z*up(u*v)))
@lru_cache(None)
def center(w):return sum(bygrade(w,j) for j in range(5))
if __name__=='__main__':
    print('zero covariance',zero_cov())
    for j in range(1,5):print('positive',j,*map(float,positive(j)),flush=True)
    for w in weights:
        print('weights',*map(float,w),'parts',*[float(bygrade(w,j)) for j in range(5)],'total',float(center(w)),flush=True)
    print('PASS all nine centered pair charges')

