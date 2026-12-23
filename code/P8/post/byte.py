"""Four orientations of the word kernel. No archived numerical input."""
from pathlib import Path
import sys
from math import ceil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'prefix'))
from local import F,up,b,k,q,Q,a,C,M,N,mul as mt,inv,hs,np,comb,combinations,product

B=4096
v2,v4=F(33,32),F(36077568,256**4)
tr=0
y=np.arange(256)
for _ in range(8):
    tr^=y
    y=mt[y,y]
W=1-2*tr[mt]
assert set(tr)=={0,1} and np.array_equal(W@W,256*np.eye(256,dtype=np.int64))

def data():
    for f,adj in product(range(2),repeat=2):
        D=C.T if adj else C
        Z=W@D@W if f else D*256
        assert Z.min()==0 and Z[0,0]==65536 and np.all(Z%16==0)
        assert (Z.sum(1)==65536).all() and (Z.sum(0)==65536).all()
        P=Z[1:,1:]//16
        assert P.max()<=64 and (P.sum(0)==B).all()
        S=P.T@P
        assert set(np.unique(S))=={x*256 for x in [252,256,260,520]}
        assert (S.diagonal()==520*256).all()
        V=W@Z
        assert (V%256==0).all()
        H=V[1:,1:]//256
        assert abs(H).max()<=32 and (H**4).sum(0).max()<=36077568
        assert (H**2).sum(0).max()<=67584
        L=(M if adj else N).T if f else (N if adj else M)
        yield f,adj,P,L

def peak(P):
    # q K on a line of length five. Form integer powers before casting.
    # All summands, dot products and partial sums are exact in binary64.
    assert k*64**5<2**53
    H=0
    for s in range(1,5):
        X=(P.T**s).astype(np.float64)
        Y=(P.T**(5-s)).astype(np.float64)
        for g in range(1,256):
            H=max(H,int((X@Y[mt[g,1:]-1]).max()))
    assert F(H,2**28)<27
    def moment(r):
        return F(b**(r-1)*max(int((P**r).sum(ax).max()) for ax in (0,1)),B**r)
    print('dual q K length 5',float(F(H,2**28)))
    for d in range(2,5):
        h,r=divmod(4+d,d)
        bound=moment(h)**(d-r)*moment(h+1)**r
        print('dual q K length',4+d,float(bound))
        assert bound<27

def mixed(P,L):
    # 256 times the nontrivial byte character table applied to P/B.
    V=W[1:,1:]@P
    assert (V%16==0).all()
    V=V//16
    assert V.max()<=32 and V.min()>=-32
    fourth=first=second=0
    for slope in set(L.flat):
        U=V[:,mt[slope,1:]-1]
        T=(abs(U@P)+15)//16
        first=max(first,int(T.max()))
        assert first<=1456 and k*1457**4<2**63
        fourth=max(fourth,*(int(((T+1)**4).sum(ax).max()) for ax in (0,1)))
        second=max(second,int(((U**2)@P).max()))
    print('mixed max / fourth / second',first,float(F(fourth,q)),float(F(second,B)))
    assert fourth<3730*q and second<=350*B
    rb=F(520,65536)
    shift=F(65536,Q)
    assert F(67584,256)+up((rb-F(1,256))*F(1,64)*36077568)+2*256*32*rb+65536*F(1,64)*rb+shift<450
    assert 350+shift<351
    # Both diagonal budgets are used in the propagation argument.
    for delta in (F(2,15),F('.1283')):
        assert 4*3730+351**2*delta<490**2*delta
    for total in (4157,4251):
        assert 1020*4*3730+450**2*total<455**2*total

def line(C,M):
    G=C.T@C//1024
    assert G.max()==130 and 130**4*B**2<2**63
    norms=np.zeros((4,255),dtype=np.int64)
    diagonal=None
    for j in range(4):
        A=np.ones((255,255),dtype=np.int64)
        for row in M:
            A*=G[np.ix_(mt[row[0],1:]-1,mt[row[j],1:]-1)]
        A=C.T@A@C
        # q*<Kx,Ky> = A / 2^48, before subtracting q/Q.
        assert int(A.min())*Q>=2**48*q
        V=(A-2**48+2**32-1)//2**32
        assert V.min()>=0 and V.max()<9000 and 1020*9000**4<2**63
        if j==0:
            diagonal=F(4*int((V.diagonal()**2).sum()),2**32)
            assert int(V.diagonal().max())*10000<1283*65536
        for i in range(4):norms[i]+=(V**(i+1)).sum(1)
    return diagonal,[F(int(norms[i].max()),65536**(i+1)) for i in range(4)]
def weighttwo(C,M,visit=None):
    # Use scale 2^16 for the word collision multiplied by q.
    scale=2**16
    assert scale*q==B**4
    def quot(x,y):
        assert x.min()>=0 and int(x.max())+y<2**63
        return (x+y-1)//y
    S=0
    worst=0
    for i,j in combinations(range(4),2):
        R=np.zeros_like(C);Rs=np.zeros_like(C);T=np.zeros_like(C)
        for row in M:
            X=C[mt[inv[row[i]],1:]-1]
            Y=C[mt[inv[row[j]],1:]-1]
            v=X.T@Y
            R+=v;Rs+=v**2;T+=(X**2).T@(Y**2)
        A=B**2-R
        assert A.min()>0 and T.max()<=4*255*64**4
        base=quot(Rs,k**3)+quot(A*A,k**4)-scale
        def mul(X,coef):
            p=ceil(coef*2**32)
            assert int(X.max())*p+2**32<2**63
            return quot(X*p,2**32)
        c3=sum(comb(3,r)*a**(2*r)/k**(3-r) for r in [1,2,3])
        low=mul(T,c3)
        c4=4*a*a/k**3
        coef=(c4*2**44/k).__floor__()
        assert coef*B**4<2**63
        high=ceil(B**4*c4*(1+v4)/256)-(A*A*coef)//2**44
        other=sum(comb(4,r)*a**(2*r)/k**(4-r) for r in [2,3,4])
        high+=mul((520*256)**2-T,other)
        v=base+high+low
        assert v.min()>0 and v.max()<2**16
        if visit is not None:visit(v)
        S+=int((v**2).sum())
        worst=max(worst,int(v.max()))
    return F(S,scale**2),F(worst,scale)
def higher(s,byte_power=None,grades=False):
    def power(j):
        return F(4**j+126*2**j,256**j)
    if byte_power is not None:power=byte_power
    B0=up(v2*v4) if s==3 else v4
    # Probability bounds for any specified values on the indicated coordinates.
    mz=[F(1),(1+B0)/256,power(3) if s==3 else power(2)**2,
        F(0) if s==3 else power(4),F(0)]
    if s==4:
        # Fourier expansion on two output coordinates. Among the four
        # pulled-back masks at most one is zero except at total frequency 0.
        mz[2]=min(mz[2], (1+4*up(v2*v4)+v2**2)/256**2)
    def activity(t):
        z=4-t
        iq=F(k**t,Q)
        if z>=s:return iq
        if z>=2:return max(iq,mz[z]-iq)
        minus=(1-B0)/256
        lo=minus-3*mz[2] if z else 1-4*mz[1]
        hi=mz[1] if z else 1-4*minus+6*mz[2]
        return max(iq-lo,hi-iq)
    def joint(z,j):
        assert z<s
        if z+j<s:
            return mz[z]*mz[z+j]
        if z==0:return power(2)**s
        if z==s-1:return power(2*s)
        if s==3 and z==1:return power(3)**2
        if s==4 and z==2:return power(4)**2
        if s==4 and z==1:return power(3)**2*power(2)
        raise ValueError
    def four(j):
        if j>=s:return joint(0,j)
        # Nonconstant Fourier coordinates on all j positions. Count
        # nonzero input masks among the s source coordinates.
        W=sum(comb(s,t)*v2**(j+t-s) for t in range(s-j+1,s+1))/64**(s-j)
        if j==1:W=min(W,v4/64**(s-2))
        return min(joint(0,j),(up(W/256**j)+(4-j)*up(joint(1,j)))**2)
    def three():
        # One prescribed zero, one residual output, two more active outputs.
        # Fourier contraction in the residual coordinate and a sum over
        # the dual variable belonging to the zero constraint.
        L=(up(v2**3)+3*up(v4) if s==3 else v2*up(v4)+4*up(v4)/8)
        return (L/4096+2*up(joint(2,1)))**2
    delta=0; coarse=0; arr={}
    for t in range(1,5):
        z=4-t
        cc=comb(4,t)*q*activity(t)**2/k**t
        coarse+=cc; arr[t,0]=cc
        if z<s:
            for j in range(1,t+1):
                tail=joint(z,j) if z else four(j)
                if z==j==1:tail=min(tail,three())
                arr[t,j]=comb(t,j)*comb(4,t)*q*a**(2*j)*tail/k**(t-j)
                cc+=arr[t,j]
        delta+=cc
    if grades:return arr
    print('support',s,'d, full d, coarse and rest',float(delta),float(cc),float(coarse),float(delta-coarse))
    assert delta<F('.003') and cc<F('.0001')
    return delta,cc,coarse,delta-coarse
LINE=list(map(F,('28.27','1.216','.0685','.00431')))
def compute():
    assert 255*64**8<2**63
    ha=sum(hs(i,0)**2 for i in range(5))
    hb=sum(hs(i,j)**2 for i in range(5) for j in range(1,5))
    print('coarse, other HS squared',float(ha),float(hb))
    assert ha<F('321.01') and hb<F('3929.54')
    for f,adj,P,L in data():
        if f and not adj:peak(P)
        mixed(P,L)
        t1,h=line(P,L)
        t2,worst=weighttwo(P,L)
        def power(r):return F(int((P**r).sum(0).max()),B**r)
        T3=higher(3,power);T4=higher(4,power)
        if not f:assert max(T3[0],T4[0])<F('.001801')
        assert T4[0]<F('.000318')
        A=max(T3[2],T4[2]);Z=max(T3[3],T4[3])
        diag=t1+t2+ha*(A+2*Z)+hb*Z
        assert t1<F("16.58") and diag-t1<F("14.3") and diag<31 and max(worst,T3[0],T4[0])<F('.01125')
        assert diag-t1-t2<F('4.22') and max(T3[0],T4[0])<F('.00272')
        assert all(x<y for x,y in zip(h,LINE))
        if not f and adj:
            assert diag<F('29.34') and diag-t1<13 and worst<F('.010193') and T4[0]<F('.000264')
        if f and adj:assert h[2]<F('.06646') and h[3]<F('.004136')
        print('f,adj',f,adj,'t1,t2,max2,diag',*map(float,(t1,t2,worst,diag)),'sums',*map(float,h))
if __name__=='__main__':
    compute()
