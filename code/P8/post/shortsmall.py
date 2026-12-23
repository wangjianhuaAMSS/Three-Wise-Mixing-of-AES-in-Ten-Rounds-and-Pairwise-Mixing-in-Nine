"""A second, conditional estimate of source energy at small physical ranks."""
from shortfront import *
from math import isqrt
grid=[1,2**30,2**45,2**60,2**74]
scale=1<<44
D=scale*32**4
roots=np.frompyfunc(isqrt,1,1)

@lru_cache(None)
def patterns(l):
    rows=np.array(list(combinations_with_replacement(range(1,16),l)),dtype=np.int64)
    X=(rows[:,:,None]>>np.arange(4))&1
    counts=X.sum(1)
    if l==1:sub=[np.zeros(len(rows),dtype=int)]
    else:
        prev=patterns(l-1)[0]
        weights=16**np.arange(l-1)
        ids=np.full(16**(l-1),-1,dtype=np.int64)
        ids[prev@weights]=np.arange(len(prev))
        sub=[ids[np.delete(rows,i,axis=1)@weights] for i in range(l)]
        assert all(v.min()>=0 for v in sub)
    return rows,X,counts,sub

@lru_cache(None)
def multipliers(wide):
    A=np.zeros((5,5,2),dtype=object)
    point=np.zeros((5,5),dtype=object)
    err=np.zeros((5,5),dtype=object)
    for h in range(5):
        for u in range(5-h):
            err[h,u]=k**(h+2*u)*(4 if wide else 1)
            if h:
                g=min(beta*p**(h-1),p**h+(k-1)*e**h)
                if wide:g+=3*(k*e**h+h*p*e**(h-1))
                for j,r in enumerate((rho,d)):
                    A[h,u,j]=ceil(scale*g*(r+F(9**u-1,64**2)))
                point[h,u]=ceil(scale*((rho+F(9**u-1,64**2))*p**h+(1+F(3**u-1,64))**2*e**h))
            else:
                A[h,u,:]=ceil(scale*(1+F(9**u-1,64)))
                point[h,u]=ceil(scale*(1+F(3**u-1,64))**2)
    return A,point,err

def score(A):return A[:,0]+169*A[:,1]
def combine(P,H,den):
    v,w=score(P)[:,None],score(H)[:,None]
    r=roots(v*w)
    assert r.min()>0
    top=P+H+(P*w+H*v+r-1)//r
    return (top+den-1)//den

@lru_cache(None)
def paired(l,R,wide=False):
    if l==0:return np.array([[1,1]],dtype=object)
    _,X,counts,sub=patterns(l)
    ranks=np.array(R)
    base=paired(l-1,tuple(min(v,l-1) for v in R))
    den=D*Q**2*grid[l-1]//grid[l]
    assert den*grid[l]==D*Q**2*grid[l-1]
    out=4*paired(l,R) if wide else None
    M,point,E=multipliers(wide)
    for i in range(l):
        h=((ranks>=counts)*X[:,i,:]).sum(1)
        ix=np.flatnonzero(h>=2) if wide else np.arange(len(h))
        if not len(ix):continue
        h=h[ix]
        mask=X[ix,i,:]
        fixed=((ranks==0)*mask).sum(1)
        blank=((ranks==-1)*mask).sum(1)
        active=((ranks>=1)*(ranks<counts[ix]))*mask
        tags=active@(1<<np.arange(4))
        hit=active.sum(1)
        assert (blank+fixed+h+hit==mask.sum(1)).all()
        idx=sub[i][ix]
        free=base[idx]
        total=free*32**4
        correction=free.copy()
        for subset in range(1,16):
            take=np.flatnonzero((tags&subset)==subset)
            if not len(take):continue
            sm=tuple(min(v-((subset>>j)&1),l-1) for j,v in enumerate(R))
            nxt=paired(l-1,sm)[idx[take]]
            a=subset.bit_count()
            total[take]+=nxt*32**(4-a)
            correction[take]+=nxt*254**a
        P=M[h,fixed]*total
        if not wide:
            P[h==0,1]=P[h==0,0]
            alt=point[h,fixed+hit]*free[:,0]*32**4
            use=(170*alt<score(P))
            P[use]=alt[use,None]
        C=E[h,fixed+blank,None]*correction*D
        cand=combine(P*Q**2,C,den)
        if out is None:out=cand
        else:
            take=score(cand)<score(out[ix])
            out[ix[take]]=cand[take]
    assert out.dtype==object and (out[:,0]>=out[:,1]).all() and out.min()>0
    return out

@lru_cache(None)
def index(l):
    size=2**l-1
    raw=np.indices((size,)*4).reshape(4,-1).T+1
    cols=((raw[:,:,None]>>np.arange(l))&1)
    m=cols.transpose(0,2,1)@(1<<np.arange(4))
    z=l-cols.sum(2)
    vals=patterns(l)[0]
    ids=np.full(16**l,-1,dtype=int)
    ids[vals@(16**np.arange(l))]=np.arange(len(vals))
    row=ids[np.sort(m,axis=1)@(16**np.arange(l))]
    assert np.array_equal(row<0,m.min(1)==0)
    return row,z@(l**np.arange(4))

@lru_cache(None)
def direct(l):
    vals=patterns(l)[1].sum(2)
    H={}
    for h in set(tuple(sorted(t)) for t in vals.tolist()):
        a,v,u=[prod(axis(l,t,j,0,0,-1) for j in h) for t in (0,1,2)]
        z=(111**2-3121)*u+(3121-375)*max(v,u)+375*max(a,v,u)
        H[h]=ceil(z*grid[l]*16384)
    return np.array([H[tuple(sorted(t))] for t in vals.tolist()],dtype=object)

@lru_cache(None)
def groups(l,r):
    rows=defaultdict(list)
    for s in range(1,2**l):
        z=l-s.bit_count()
        m=min(z,l-r)
        n=comb(z,m)
        assert 6%n==0
        for a in range(2**l):
            if a&s==0 and a.bit_count()==m:rows[a].append((s-1,(6//n)**2))
    for row in rows.values():
        assert all(i==j or ((i+1)|(j+1)).bit_count()<=r for i,_ in row for j,_ in row)
    return tuple(rows.values())
@lru_cache(None)
def initial(l,r):
    H=tuple(x if x else -1 for x in r)
    cand=[]
    for wide in (False,True):
        A,B=paired(l,H,wide).T
        if not wide:cand.append((130*A+16254*B)*111**2)
        cand.append((3121*16384*B+(A-B)*65*(3121+375))*(1 if wide else 4))
    y=np.minimum.reduce(cand)
    ix,z=index(l)
    can=(patterns(l)[2]<=r).all(1)
    y[can]=np.minimum(y[can],direct(l)[can])
    return np.r_[y,0][ix],z

def table(l,r,y):
    V,z=initial(l,r)
    assert len(y)==l**4
    S=2**l-1
    U=(V*y[z]**2).reshape((S,)*4)
    den=1
    for i,v in enumerate(r):
        if v==l or v<=1:continue
        U=np.moveaxis(U,i,0)
        U=np.moveaxis(np.array([sum(U[j]*m for j,m in g) for g in groups(l,v)],dtype=object),0,i)
        den*=6
    U=U.reshape(-1,S**r.count(l))
    z=sum((roots(U)+1).sum(0)**2)
    return F(256*z,den**2*grid[l]*16384)

