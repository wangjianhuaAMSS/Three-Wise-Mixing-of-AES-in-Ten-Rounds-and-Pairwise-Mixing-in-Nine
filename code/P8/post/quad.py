"""Four active input bytes in the transposed dual orientation."""
from triples import *
from local import kernel,gfprod

def matrices(f=1):
    P,L=at(f,1)
    Y=rescale(P)
    phi=Y@W
    assert np.all(phi%16==0)
    phi=phi//16
    assert np.all(phi[:,0]==256)
    t=np.arange(1,256)
    def line(p):
        A,B0,C,D=[v.astype(float) for v in p]
        V=np.empty((k,k,k),dtype=np.int64)
        for i in range(k):V[i]=(C*(A[0]*B0[i]))@D.T
        return V
    assert k*32**4<2**53
    s=line([phi[:,mt[c,t]] for c in L[0]])
    # single-zero mass = 2^40 + s * 2^8, at scale 2^48
    assert abs(s).max()<2**27
    yield s.astype(np.int32)
    del s
    U=kernel(L[1:],4)
    assert U.shape==(4,1) and U.min()>0
    V=[Y[:,mt[c,t]] for c in U[:,0]]
    assert k*64**4<2**53 and int((P**8).sum(0).max())<2**53
    r=line(V)
    assert r.max()<2**31
    yield r.astype(np.int32)
    del r
    yield line([z**2 for z in V])
    for j in (1,2):
        T=kernel(L[[0,j]],4)
        assert T.shape==(4,2) and np.array_equal(T[2:],np.eye(2,dtype=int))
        R=gfprod(T,np.indices((k,k)).reshape(2,-1)+1)
        X,Z=R[:2].reshape(2,k,k)
        assert k*k*64**4<2**53
        YY=Y[:,1:].astype(float)
        A=np.empty((k,k,k),dtype=np.int32)
        for i in range(k):
            V=(YY@(Y[0,X]*Y[i,Z]).astype(float)@YY.T).astype(np.int64)-2**32
            assert abs(V).max()<2**31
            A[i]=V
        yield A

def aggregate(f=1):
    # S[j] is the raw probability of output coordinate j being zero.
    # J[j] is the mass with only coordinate j nonzero.
    single,triple,squares,pair,opposite=matrices(f)
    sums=np.zeros(4,dtype=np.int64)
    lo=hi=None
    maxsq=0
    minp2=np.full(6,2**60,dtype=np.int64)
    mx=0;totals=0
    g,h=np.indices((k,k))+1
    for t in range(1,256):
        order=[np.ones_like(g),np.full_like(g,t),g,h]
        def rot(j):
            z=np.take(inv,order[j])
            return tuple(mt[z,order[(j+y)%4]]-1 for y in range(1,4))
        idx=[rot(j) for j in range(4)]
        J=[triple[w].astype(np.int64) for w in idx]
        S=[2**40+256*single[w].astype(np.int64) for w in idx]
        sq=sum(squares[w] for w in idx)
        maxsq=max(maxsq,int(sq.max()))
        T={(i,(i+1)%4):2**32+pair[idx[i]].astype(np.int64) for i in range(4)}
        T.update({(i,i+2):2**32+opposite[idx[i]].astype(np.int64) for i in range(2)})
        y0,y1=min(int(x.min()) for x in T.values()),max(int(x.max()) for x in T.values())
        lo=y0 if lo is None else min(lo,y0);hi=y1 if hi is None else max(hi,y1)
        p2=[x-sum(J[z] for z in range(4) if z not in a) for a,x in T.items()]
        p3=[x-sum(y for a,y in T.items() if i in a)+sum(J)-J[i] for i,x in enumerate(S)]
        p4=B**4-sum(S)+sum(T.values())-sum(J)
        assert min(x.min() for x in J+p2+p3+[p4])>=0
        assert np.all(sum(J)+sum(p2)+sum(p3)+p4==B**4)
        for i,v in enumerate(p2):minp2[i]=min(minp2[i],int(v.min()))
        coarse=[]
        for i,row in enumerate((J,p2,p3,[p4]),1):
            unit=1 if i<=2 else 256
            v=[(abs(x-ceil(F(B**4*k**i,Q)))+unit)//unit for x in row]
            assert max(int(x.max()) for x in v)<2**30 and 6*2**60<2**63
            z=sum(x*x for x in v)
            sums[i-1]=max(sums[i-1],int(z.max()))
            coarse.append(z)
        mx=max(mx,int((coarse[0]+div(coarse[1],k)+div(coarse[2]*2,k**2//2**15)+div(coarse[3],k**3//65536)).max()))
        totals+=k*k
    assert totals==k**3
    print('simultaneous',*map(int,sums),'squares',maxsq,'two zeros',lo,hi,'p2 lower',int(minp2.min()),'joint cap',mx)
    return tuple(map(int,(*sums,maxsq,lo,hi,minp2.min(),mx)))
if __name__=='__main__':aggregate()
BACK=(17473181090578432, 56215583336169496, 1272935570398210, 1304288963433481, 479387069710336, 4156555264, 4437573632, 4109369344, 17617267259748456)
TABLE=(53725464270345228,54220152525903764,1242829265038450,1384094459696400,2089885392415600,4129771520,4481908736,4090087056,53898957280738690)
@lru_cache(None)
def grades4(f=1):
    c1,c2,c3,c4,sq,low,high,pl,c=TABLE if f else BACK
    P,L=at(f,1)
    Y=rescale(P)
    h=np.arange(256)
    def power(t):return F(int((P**t).sum(0).max()),B**t)
    phi=Y[0]@W
    phi[0]=0
    Z=phi*phi
    v=Z[h[:,None]^h]@Z
    assert b*B**4<2**63
    corr=F(sum(int(x)**2 for x in v),B**8)
    sixth=F(sum(int(x)**6 for x in phi),B**6)
    m=up(corr)+4*up(sixth)
    g=Y[0,h[:,None]^h]*Y[0]
    z1=F(int(((g@W).astype(object)**4).sum()),256*B**8)
    z2=F(sum(int(x)**2 for x in (g*g).sum(1)),B**8)
    H=F(high,B**4)
    l=F(pl,B**4)
    L=(1-v4)/b-3*H
    w=min(z2,H*power(4))
    d=F(q,B**8)
    E={(t,0):d*u*u*v/k**t for t,(u,v) in enumerate([(1,c1),(1,c2),(256,c3),(256,c4)],1)}
    E[1,1]=d*a*a*sq
    E[2,1]=F(12*q,k)*a*a*(w-l*l/k)
    E[2,2]=6*q*a**4*power(4)**2
    E[3,1]=F(12*q,k**2)*a*a*(m/4096+2*up(w))**2
    E[3,2]=F(12*q,k)*a**4*(z1-L*L/k**2)
    E[3,3]=4*q*a**6*power(2)*power(3)**2
    T=higher(4,power,True)
    for j in range(1,5):E[4,j]=T[4,j]
    E[4,1]=min(E[4,1],F(4*q,k**3)*a*a*(up(v4/(64**2*b))+3*m/4096+3*up(w)+up(power(8)))**2)
    return E
if __name__=='__main__':
    A=grades4()
    print('D4',*[float(sum(x for (t,j),x in A.items() if t==r)) for r in range(1,5)],float(sum(A.values())))
