"""Bounds on reverse squared rows of sqrt(q) F (K-Pi)."""
from energy import *
from two_read import total,cols,sig,supp,G
import quad
from itertools import permutations
def trans(t,r,j): # input weight t, output weight r, grade j
    if min(t,r)<j:return F(0)
    m=4-j
    s=t-j;h=r-j
    # Sum of absolute entries in one row multiplied by corresponding column sum.
    def f(s,h):
        return sum(comb(s,i)*comb(m-s,h-i)*up(k**(s+h-2*i)) for i in range(min(s,h)+1))
    return min(F(1),f(s,h)*f(h,s)/256**m)
def transformed(H,r):
    return sum(sum(up(trans(t,r,j)*h) for (t,i),h in H.items() if i==j)**2 for j in range(r+1))

@lru_cache(None)
def mixed_rows():
    peak={}
    for t,v in enumerate(['mixedline','mixed'],1):
        lines=(here/(v+'.txt')).read_text().splitlines()
        if t==1:lines=lines[2:8]
        else:lines=lines[:-1]
        h=max(int(s.split()[-1]) for s in lines)
        assert k*k*(1024**2)**2<2**63
        peak[t]=(up(F(6*h,2**52))+up(6)*k/Q)**2
    return peak
@lru_cache(None)
def single():
    P,L=at(1,1)
    X=W[1:,1:]@P//16
    H=X.T@X
    assert (H%1024==0).all()
    G0=H//1024
    assert abs(G0).max()<=66
    out={}
    for r in supp:
        assert 66**r*B**2<2**63
        d=np.zeros(k,dtype=np.int64)
        for rows in combinations(L[:,0],r):
            T=np.ones((k,k),dtype=np.int64)
            for c in rows:
                ix=mt[c,1:]-1
                T*=G0[np.ix_(ix,ix)]
            d+=((T@P)*P).sum(0)
        out[r]=F(int(d.max()),B**2*64**r)+comb(4,r)*(F(2*(-1)**r,Q)+F(k**r,Q**2))
    return out
if __name__=='__main__':
    print('direct',[(t,float(s)) for t,s in mixed_rows().items()])
    print('one',list(map(float,single().values())))
    T=quad.grades4()
    for h in [T]:
        for t in supp:print('out',t,float(transformed(h,t)))
        print({k0:float(v) for k0,v in h.items()})

