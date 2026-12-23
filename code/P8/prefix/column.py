"""Source moments from the byte DDT. Run python3 -B column.py."""
from local import (b,k,q,Q,C,W,N,M,a,F,up,np,mul,inv,rot,comb,combinations,product)
D0=F(520,b*b)
v4=F(36077568,b**4)
def byte_power(j):
    return F(126*2**j+4**j,b**j)

def directed():
    # The trace table also checks the character formula giving ||Z||<=18/256.
    tr=np.zeros(b,dtype=np.int64)
    v=np.arange(b)
    for _ in range(8):
        tr^=v
        v=mul[v,v]
    A=[x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4) for x in range(b)]
    T=1-2*tr[mul]
    assert np.array_equal(T@T,b*np.eye(b,dtype=np.int64))
    assert len(set(A))==b and set(tr)=={0,1}
    J=mul[1:,1:]
    assert np.array_equal(C[A][1:,1:],1+T[np.array(inv)[J],1]+2*(J==1))
    return tr

def variants():
    for U,L in ((C,M),(C.T,N)):
        yield U,L,b
        E=W@U@W
        assert not np.any(E%16) and E.min()==0
        E=E//16
        assert np.all(E.sum(0)==4096) and np.all(E.sum(1)==4096) and E[0,0]==4096
        assert E[1:,1:].max()<=64 and np.max((E[1:,1:]**2).sum(0))<=520*256
        yield E,(N if L is M else M).T,4096

def one(U,L,T):
    # Both integer representations below give the same row scaling 128².
    E=U[1:,1:]
    G=E.T@E
    c=(T//128)**2
    assert not np.any(G%c)
    G=G//c
    assert G.max()==130 and 130**4*T**2<2**63
    H=np.ones_like(G)
    for m in L[:,0]:
        ids=mul[m,1:]-1
        H*=G[np.ix_(ids,ids)]
    A=(E.T@H@E).diagonal()
    V=[F(int(x)*q,T**2*128**8) for x in [A.min(),A.max()]]
    assert V[1]<F('1.1283')
    if U is C:
        assert V[0]>=F('1.126737') and V[1]<F('1.1283')
    print('one nonzero byte, q times the squared norm',*map(float,V))

def coarse(s,forward):
    # For all directions this suffices for 2/15. Forward weights 3 and 4
    # use Fourier cancellation to get 0.00882.
    P=byte_power if forward else lambda j:D0*F(1,64)**(j-2)
    m=[1,P(2),P(2)**2 if s==4 else P(3),P(4)]
    if forward:
        assert s in (3,4) and max(up(F(33,32)*v4),v4)<F(1,10)
        m[1]=F(11,10*b)
    total=F(0)
    for t in range(1,5):
        z=4-t
        mid=F(k**t,Q)
        if z>=s: err=mid
        elif not z: err=max(1-mid,mid-1+4*m[1])
        elif z==1 and forward: err=max(mid-F(9,10*b)+3*m[2],m[1]-mid)
        else: err=max(mid,m[z]-mid)
        total+=comb(4,t)*q*err**2/k**t
        if z>=s: continue
        for j in range(1,t+1):
            if z+j<s:
                h=m[z]*m[z+j]
            else:
                u=s-z
                r,e=divmod(2*s,u)
                h=P(r)**(u-e)*P(r+1)**e
            if not z: h-=(1-4*m[1])**2/k**j
            assert h>=0
            total+=q*comb(4,t)*comb(t,j)*a**(2*j)*h/k**(t-j)
    assert total<(F('.00882') if forward else F('.1283'))
    return total

def two():
    # Compute one rational polynomial per case, with Python integers
    # after clearing denominators. R, J and B are as in the note.
    x=D0-F(1,k)
    y=F(1,k)-F(252,b**2)
    coeff=3*a**2/k**2
    for j in (2,3):
        coeff+=comb(3,j)*min(a**(2*j),x**j+(k-1)*y**j)/k**(3-j)
    c1=(1+v4)/b
    u,v=4*a*a/k**3,6*a**4/k**2
    base=q*u*c1
    high=v
    for j in (3,4):
        r=F(comb(4,j),k**(4-j))
        base+=q*r*(j*c1*x*y**(j-1)+y**j)
        high+=r*x**j
    # Polynomial in 1, sum_j r_j², square of full-support count, B.
    coeffs=[base+high*520**2-F(q,Q),F(1,k**3)-3*a*a/k**3,
            F(1,k**4)-u/k-v/k**2,coeff-high]
    from math import lcm
    den=lcm(*(h.denominator for h in coeffs))
    c0,cR,cA,cB=(int(t*den) for t in coeffs)
    D=C[1:,1:]
    worst=F(0)
    for i,j in combinations(range(4),2):
        R=J=B=0
        for row in M:
            X=D[mul[inv[row[i]],1:]-1]
            Y=D[mul[inv[row[j]],1:]-1]
            r=X.T@Y
            R=R+r
            J=J+r*r
            B=B+(X**2).T@(Y**2)
        assert R.max()<=2080 and B.max()<=4*2272
        vals=(c0+cR*J.astype(object)+cA*((b*b-R)**2).astype(object)+cB*B.astype(object))
        worst=max(worst,F(int(vals.max()),den))
    assert worst<F('.00882')
    return worst

def frequency():
    # J=F K, plus its transpose (as a terminal Fourier transform).
    for idx,(U,L,T) in enumerate(variants()):
        if idx not in (0,3): continue
        assert np.array_equal(L,M if idx==0 else M.T)
        V=W@U
        assert not np.any((V*256)%T)
        V=V*256//T
        assert abs(V[1:,1:]).max()<=32
        assert (V[1:,1:]**2).sum(1).max()<=67584
        assert (V[1:,1:]**4).sum(1).max()<=36077568
        for r in np.unique(L):
            A=V[1:,mul[r]]
            H=A@U[:,1:]
            assert abs(H).max()*256<=1456*T
            assert (A**2@U[:,1:]).max()<=350*T
            rounded=(abs(H)*256+T-1)//T
            assert 1456**4*255<2**63
            assert (rounded**4).sum(0).max()<=3800*q
    bound=F(67584,256)+up((D0-F(1,256))*36077568/64)
    assert bound+2*b*32*D0+65536*D0/64<450
    assert max(4*3800+350**2*F(2,15),450**2*F(2,15))<490**2*F(2,15)
    print('Fourier peak <= 1456/65536, nonzero fourth sum < 490²(2/15)/q')

def source_fourth(tr):
    # Exact rank counts and an upper chord on the exceptional term.
    p=C[inv,1:].T//2
    B=128
    assert np.all(p.sum(1)==B)
    p2=(p**2).sum(1)
    p3=(p**3).sum(1)
    p4=(p**4).sum(1)
    h=(p@W)**2@W
    assert not np.any(h%b)
    h=h//b
    r1=p4
    r2=4*(p3*B-r1)+3*(p2*p2-r1)+6*(p*p*h).sum(1)
    r3=6*B*B*p2+4*B*(p*h).sum(1)+(h*h).sum(1)-7*r1-3*r2
    r4=B**4-r1-r2-r3
    ranks=[r1,r2,r3,r4]
    # Additive quotient ker Tr / {0,1}.
    basis=[0,1]
    for x in range(256):
        if not tr[x] and x not in basis: basis+=[x^u for u in basis]
    assert len(basis)==128 and all(basis[i^j]==basis[i]^basis[j] for i,j in product(range(128),repeat=2))
    Walsh=np.array([[(-1)**(i&j).bit_count() for j in range(64)] for i in range(64)],dtype=np.int64)
    extra=np.zeros((4,k),dtype=np.int64)
    for v in range(1,b):
        V=p[:,mul[v,basis]].reshape(k,64,2).sum(2)
        m=V[:,0].copy()
        V[:,0]=0
        t=V.sum(1)
        s2=(V**2).sum(1)
        s3=(V**3).sum(1)
        t3=((V@Walsh)**3).sum(1)
        assert not np.any(t3%64)
        t3=t3//64
        parts=[(0,0),(t,0),(2*m*t+s2,t*t-s2),
               (3*m*m*t+3*m*s2+s3,3*m*(t*t-s2)+3*(s2*t-s3)+t3)]
        for j,(u2,u3) in enumerate(parts):
            u1=m**j
            u4=(m+t)**j-u1-u2-u3
            assert u4.min()>=0
            for i,u in enumerate((u1,u2,u3,u4)):
                extra[i]+=comb(4,j)*m**(4-j)*u
    val=0
    assert B**4*142**4<2**63
    for r,counts in enumerate(ranks,1):
        t=2**(8-r)-1
        e=2**(5-r)+r-2
        assert np.all(counts>=0) and np.all(extra[r-1]<=e*counts)
        val=val+t**4*counts+(((t+e)**4-t**4)//e)*extra[r-1]
    single=F(int(val.max()),B**4*16**4)
    P=F(53,4)
    broad=1+(F('.00882')+F(1,Q))*(P*P+2*P+3)
    print('q³ sum of source fourth powers, single and broad',float(single),float(broad))
    assert single<F('2.15') and broad<F('2.81')

if __name__=='__main__':
    tr=directed()
    for U,L,T in variants(): one(U,L,T)
    print('any orientation, weight >= 2',*[float(coarse(s,False)) for s in (2,3,4)])
    print('forward, weight >= 2',float(two()),*[float(coarse(s,True)) for s in (3,4)])
    frequency()
    source_fourth(tr)
