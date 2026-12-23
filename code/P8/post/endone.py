"""Terminal weight-one labels, powers of the Gram and the overlap with centered pairs."""
from endgram import *
from math import isqrt
@lru_cache(None)
def lines(adj=0):
    P,L=at(1,adj)
    assert all(np.array_equal(np.roll(L,j,0),np.roll(L,-j,1)) for j in range(4))
    H=P.T@P//1024-64
    assert abs(H).max()<=66 and np.array_equal((H+64)*1024,P.T@P)
    assert 6*66**4*B**2<2**63
    result=[]
    for j in range(4):
        u=h(*(H[np.ix_(mt[t,1:]-1,mt[r,1:]-1)] for t,r in zip(L[:,0],L[:,j])))
        result.append([P.T@g@P for g in u])
    return np.array(result)
def bias(w):
    return sum(x*comb(4,h)*(F(2*(-1)**h,Q)+F(k**h,Q**2)) for h,x in enumerate(w,1))
def basis(w,adj=0):
    R=lines(adj)
    d=lcm(*(x.denominator for x in w))
    X=sum(int(x*d)*64**(3-h)*R[:,h].astype(object) for h,x in enumerate(w))
    return X,d*64**4*B**2
@lru_cache(None)
def caps(w,adj=0):
    # Power 1..4. In each block retain a separate maximum and a joint row sum.
    v=2**40
    X,d=basis(w,adj)
    c=bias(w)
    Z=abs((X*c.denominator+c.numerator*d)*v//(d*c.denominator))+1
    peak=F(int(Z[0].diagonal().max()),v)
    result=[peak]
    T=Z
    for m in (1,2,3,4):
        H=T.sum(-1)
        side=up(sum(F(int(x),v**m)**2 for x in H.max(1)))
        total=F(int(H.sum(0).max()),v**m)
        result.append((upper(side,10**20),upper(total,10**20)))
        if m<4:T=T*Z
    return tuple(result)

def prob(h,j):
    return F(comb(4-j,h-j)*k**(4-h),b**(4-j)) if h>=j else F()
@lru_cache(None)
def center():
    terms=[]
    for j in range(1,5):
        w=tuple(F(comb(4-h,j-h)*(-1)**(j-h)*b**(4-j),k**(4-h)) if h<=j else F() for h in range(1,5))
        H,d=basis(w)
        assert (H.sum(-1)==H.sum(-1)[:,:1]).all()
        T=k*H-H.sum(-1)[:,:,None]
        assert not T.sum(1).any() and not T.sum(2).any()
        terms.append(upper(F(int(abs(T).sum((0,2)).max()),k*d)))
    return tuple(terms)
@lru_cache(None)
def pair_center(w):
    # Project first to a nonconstant one-byte label. Two possible one-axis
    # components and the fully centered three-axis component remain.
    P,L,H=table()
    d=lcm(*(z.denominator for z in w))
    den=d*64**4
    assert max(4*d,1)*4*66**4*64**0*k*k<2**64
    total=F(0)
    for i,j in combinations(range(4),2):
        z=(mt[L[:,i],1:][:,:,None]^mt[L[:,j],1:][:,None,:])
        U=h(*(H[t,v] for t,v in zip(L[:,0],z)))
        lim=d*sum(comb(4,r)*66**r*64**(4-r) for r in range(1,5))
        assert lim*k*k<2**63
        V=sum(t*(int(x*d)*64**(3-r)) for r,(x,t) in enumerate(zip(w,U)))
        A=V.sum(1)
        D=V.sum(0)
        J=V[np.arange(k)[:,None],mt[1:,1:]-1].sum(0)
        U0=F(int(V.sum())**2,k)
        one=sum(int(x)**2 for x in np.r_[A,D])-2*U0
        three=k*int((V.astype(object)**2).sum())-one-sum(int(x)**2 for x in J)
        assert min(three,one)>=0
        total+=a**4*one+a**6*three
    # First coordinate in D1 is zero-mean. The uniform correction vanishes.
    return root(4*total/den**2)
if __name__=='__main__':
    print('grade',*map(float,center()),flush=True)
    for w in weights:
        t=caps(w)
        print(*map(float,w),'weight-one',*map(float,[t[0],t[1][0],t[1][1],t[2][0],t[2][1],pair_center(w)]),flush=True)
    print('adjoint',float(caps(unit,1)[0]))
    print('PASS weighted line Grams and centered-to-centered cross terms')

