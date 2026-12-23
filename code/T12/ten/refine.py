"""Check stronger three-point mixing bounds by exact arithmetic.
Python 3.9+, no dependencies. Run 'python3 -B refine.py --full' to check
the two base tables too. A run without --full takes them as lemmas.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, isqrt
import sys
import certificate as old
import optimize as base

A=F('0.00017')
BYTE=base.BYTE
PAIR_BYTE=F('0.071')
Q=2**32
P=old.P
q=256
add=old.add

def pair_byte():
    e=[1]
    for _ in range(254): e.append(old.mt[3][e[-1]])
    cnt=Counter(old.inv[u]^old.inv[u^1] for u in range(256))
    v=[255*cnt[x]-256 for x in e]
    a=[sum(v[i]*v[(i+j)%255] for i in range(255)) for j in range(255)]
    for _ in range(7):
        a=[sum(a[i]*a[j-i] for i in range(255)) for j in range(255)]
    assert 255*sum(x*x for x in a)<(255*256*PAIR_BYTE)**512
    print('PASS pair byte trace, power 512',PAIR_BYTE)

def pair_gram(rev):
    # Coarse flags 0 = unrestricted, 1 = zero; both unnormalized.
    x=[1<<(8*i) for i in range(4)]
    y=[int.from_bytes(bytes([2,3,1,1][(j-i)%4] for j in range(4)),'little') for i in range(4)]
    if rev: x,y=y,x
    K=range(16)
    sz=[q**(4-bin(i).count("1")) for i in K]
    W=[[q**(4-bin(i|j).count('1')) for j in K]for i in K]
    G=[[1+F((a-1)*(b-1),q**4-1) for b in sz]for a in sz]
    MM=[[[0 for j in K] for i in K] for _ in range(5)]
    def rec(t,B,a,b):
        if not a:
            def go(C,h,i,j):
                if h==4:
                    MM[t][i][j]+=b*q**C.count(None)
                    return
                D=add(C,x[h])
                E=add(C,x[h]<<32)
                go(C,h+1,i,j)
                go(D,h+1,i+(1<<h),j)
                go(E,h+1,i,j+(1<<h))
                go(add(D,x[h]<<32),h+1,i+(1<<h),j+(1<<h))
            go(B,0,0,0)
        else:
            v=a[-1]
            rec(t+1,add(B,v^(v<<32)),a[:-1],b)
            rec(t,B,a[:-1],b)
            rec(t,add(B,v),a[:-1],-b)
            rec(t,add(B,v<<32),a[:-1],-b)
            rec(t,add(add(B,v),v<<32),a[:-1],b*q)
    rec(0,(None,)*8,y,1)
    D=[[[sum((-1)**(t-u)*comb(4-u,t-u)*F(MM[u][i][j],255**(4-u))
              for u in range(t+1))-(G[i][j] if t==0 else 0)
         for j in K] for i in K] for t in range(5)]
    assert all(sum(X[i][j] for X in D)==W[i][j]-G[i][j] for i in K for j in K)
    for t,c in enumerate(map(F,('.000096','0','.014','.177'))):
        if not c: assert not any(any(row) for row in D[t])
        else: base.positive([[c*c*W[i][j]-D[t][i][j] for j in K] for i in K])
    print('PASS single difference Gram matrices, reversed',rev)

def redundant(f):
    return any(set(f)<={0,j} or set(f)<={4,j} for j in (1,2,3))

def entries(R,d,s,t,drop=True):
    for X in combinations(range(4),s):
        for Y in combinations(range(4,8),t):
            raw=X+Y
            pos=[i for i in range(8) if i not in raw]
            dx,dy=(sum(4*P[i] for i in L) for L in (X,Y))
            for flags in product(range(5),repeat=len(pos)):
                if drop and not s*t and redundant(flags[:4] if not s else flags[-4:]):
                    continue
                z=sum(c*P[i] for i,c in zip(pos,flags))
                fixed=z+dx+dy
                r=R[z]
                for i in raw:
                    u=P[i]
                    f=R[fixed]-R[fixed-4*u]
                    if (f==2*d or R[z+4*u]==r or
                        (f==d and any(R[z+j*u]==r for j in (1,2,3)))):
                        break
                else:
                    h=d*sum((0,1,1,1,2)[c] for c in flags)
                    e=R[z+dx]+R[z+dy]-h-2*d*(s+t)
                    lab=[5]*8
                    for i,c in zip(pos,flags):lab[i]=c
                    yield tuple(lab[:4]),tuple(lab[4:]),e,R[fixed]-r,raw,z

def space_id(raw,z):
    """Equations for the projected subspace. A different key certifies
    a different space. The star symbols are eliminated last.
    """
    order=[i for i in range(8) if i not in raw]+list(raw)
    B=[None]*16
    def insert(x):
        for k,y in enumerate(B):
            c=x&255
            if c:
                if not y:
                    B[k]=x.to_bytes(16,'little').translate(old.mt[old.inv[c]])
                    return
                x^=int.from_bytes(y.translate(old.mt[c]),'little')
            x>>=8
    for i in range(4,8):
        v=sum((int(i==j) if j>=4 else [2,3,1,1][(j-i)%4])<<(16*k)
              for k,j in enumerate(order))
        insert(v)
        insert(v<<8)
    for k,i in enumerate(order):
        v=1<<(16*k)
        for eq in ([],[v],[v<<8],[v^(v<<8)],[v,v<<8])[(z//P[i])%5]:
            insert(eq)
    # Reduce the remaining equations to canonical pivot form.
    n=2*len(raw)
    rows=[None]*n
    for i in reversed(range(n)):
        row=B[16-n+i]
        if row is None: continue
        x=int.from_bytes(row,'little')<<(8*i)
        for k,y in enumerate(rows):
            if y:
                x^=int.from_bytes(y.translate(old.mt[(x>>(8*k))&255]),'little')
        rows[i]=x.to_bytes(n,'little')
    return tuple(rows)

def gram_caps(R,t,reverse,c):
    # For each fixed star side, sum the column Gram matrix before projecting
    # the remaining raw coordinates. Group by dimension and subspace.
    groups=defaultdict(list)
    s,u=(t,0) if reverse else (0,t)
    for a,b,e,n,raw,z in entries(R,1,s,u):
        if reverse:a,b=b,a
        key=space_id(raw,z)
        assert key.count(None)==n and 0<=e<=8
        groups[b].append((a,16**(8-e),n,key))
    ids={a for g in groups.values() for a,w,n,k in g}
    v=dict.fromkeys(ids,1)
    limit=c*c*F('.84')**(8-t)*16**24
    for step in range(100):
        out=dict.fromkeys(ids,0)
        for g in groups.values():
            dims=defaultdict(int)
            same=defaultdict(int)
            for a,w,n,k in g:
                dims[n]+=w*v[a]
                same[k]+=w*v[a]
            total={n:sum(j*16**(8-(abs(n-m) if n!=m else 2))
                         for m,j in dims.items()) for n in dims}
            for a,w,n,k in g:
                out[a]+=w*(total[n]+same[k]*(16**8-16**6))
        if all(out[k]*limit.denominator<v[k]*limit.numerator for k in ids):
            print('PASS triple Gram bound, sector',s,u,'cap',c,'step',step,flush=True)
            return
        v=out
    raise ArithmeticError('No Gram witness')

def local(R):
    base.byte_bounds()
    pair_byte()
    for rev in (False,True):
        pair_gram(rev)
        gram_caps(R,2,rev,F('.0042'))
        gram_caps(R,3,rev,F('.111'))
    c=base.LOCAL.copy()
    c.update({(0,0):F('.000096'),(0,1):0,(0,2):F('.014'),(0,3):F('.177')})
    base.comparison(c,PAIR_BYTE,A)
    c=base.LOCAL.copy()
    c.update({(0,2):F('.0042'),(0,3):F('.111')})
    base.comparison(c,BYTE,A)


def schatten(w,h,caps,alpha):
    """Upper bound on ||D_col - J||_S8 ^ 4 by block expansion."""
    u=[comb(4,i)*w**(4-i)*h**i for i in range(5)]
    total=F(0)
    for i,j in product(range(5),repeat=2):
        c=caps.get(tuple(sorted((i,j))),F(1))
        op=c*alpha**(i+j)
        hs2=c*c*min(u[i]*alpha**(2*j),u[j]*alpha**(2*i))
        z=hs2*op**6
        # Round a fourth root upward to an exact dyadic rational.
        k=1+isqrt(isqrt((z.numerator<<320)//z.denominator))
        b=F(k,2**80)
        assert b**4>=z
        total+=b
    return total**2

def zero_zero(T):
    # Remove the coarse single-difference flags on ONE side.
    N=Q**4
    M=(N-1)*(N-2)
    f=[]
    for tags in product(range(5),repeat=4):
        z=sum(c*P[i] for i,c in enumerate(tags))
        h=sum((0,1,1,1,2)[x] for x in tags)
        n=Q**(8-h)
        a=tuple(Q**(tags.count(0)+tags.count(i))-1 for i in (1,2,3))
        f.append((z,h,a,n-1-sum(a),redundant(tags)))
    accum=[0]*17
    for x,h,a,b,drop in f:
        if drop:continue
        for y,k,c,e,_ in f:
            v=M*(256**(32-T[x+625*y])-1)-(N-2)*sum(i*j for i,j in zip(a,c))-b*e
            accum[h+k]+=v*v
    assert sum(F(a,M*M*Q**(16-i)) for i,a in enumerate(accum)) < F('5e-23')**2*base.frame(4,False)**8
    print('PASS restricted 00 block < 5e-23')

def mixed(T,s,t):
    # Any three or four raw coordinates of a single channel are independent.
    e0=4*(5-s-t)
    cap=F('4e-8') if s+t==4 else F('1e-12')
    z=Counter()
    for a,b,e,n,raw,u in entries(T,4,s,t):
        assert T[sum(P[i] for i in raw)]==4*(s+t)
        if e==e0: assert redundant([i for i in a+b if i!=5])
        else: assert e>=e0+4
        z[e]+=1
    lam=base.frame(4,False)
    eps=F('.00016')
    assert (1+F(3,65536)+F(1,Q))**3-1<eps
    # Leading and ordinary matrices act on different coefficient vectors.
    # Test the sum of the two norm bounds, with its cross term.
    low=F(z[e0],256**e0)*eps**4
    high=sum(F(v,256**e) for e,v in z.items() if e!=e0)
    gap=cap**2*lam**(8-s-t)-low-high
    assert gap>0 and gap**2>4*low*high
    print('PASS restricted mixed',s,t,'exponents',sorted(z.items()))

def four_stars(T,s,t):
    count=0
    for a,b,e,n,raw,z in entries(T,4,s,t):
        y=z+sum(4*P[i] for i in raw)
        for i in raw:
            assert T[z+4*P[i]]-T[z]==8 and T[y]==T[y-4*P[i]]
        count+=1
    assert count==536 and count<24**2*base.frame(4,False)**4
    print('PASS every site has uniform marginal and zero fiber',s,t,count)

def three_stars(T,s,t):
    # Remove one column by averaging its squared norm on a flat slice.
    H=Counter()
    for a,b,e,n,raw,z in entries(T,4,s,t):
        y=z+sum(4*P[i] for i in raw)
        ok=any(T[z+4*P[i]]-T[z]==8 and T[y]==T[y-4*P[i]] for i in raw)
        H[e,ok]+=1
    sq=sum(k*F(1,256**e)*(F(20,Q)/A if ok else 1)**2 for (e,ok),k in H.items())
    assert sq<F('1.36e-8')**2*base.frame(4,False)**5
    print('PASS three stars',s,t,sorted(H.items()))

def global_ops(T):
    zero_zero(T)
    for s,t in ((1,2),(2,1),(1,3),(3,1),(2,2)): mixed(T,s,t)
    for s,t in ((0,4),(4,0)): four_stars(T,s,t)
    allcaps=base.LOCAL.copy()
    allcaps.update({(0,2):F('.014'),(0,3):F('.177')})
    r=schatten(5,F(1045181,4096),allcaps,BYTE)
    p=schatten(2,F(8383,8192),allcaps,PAIR_BYTE)
    print('Schatten fourth powers (display only)',float(r),float(p))
    assert 14<4**2*(1-F(1,65536))**4
    c=base.GLOBAL.copy()
    c[0,4]=4*p/65536/A**4
    c[1,3]=F('.00037')
    c[2,2]=F('.0003')
    for s,t in ((1,3),(3,1),(2,2)):
        base.check_sector(T,4,s,t,c[min(s,t),max(s,t)])
    # Pair-only coarse row uses flags 0 and 1.
    energies=[comb(4,i)*2**(4-i)*F(8383,8192)**i for i in range(5)]
    hs2=sum(allcaps.get(tuple(sorted((i,j))),1)**2*
        min(energies[i]*PAIR_BYTE**(2*j),energies[j]*PAIR_BYTE**(2*i))
        for i,j in product(range(5),repeat=2))
    assert hs2<F('.032')**2
    for t in (2,3):
        # The second channel is unrestricted. Thus a rank increment 8
        # means a full single difference, and fiber 4 fixes that difference.
        for i,j in ((0,t),(t,0)):
            ss=F(0)
            for a,b,e,n,raw,z in entries(T,4,i,j,False):
                if not set(a+b)<={0,1,5}:continue
                y=z+sum(4*P[k] for k in raw)
                assert any(T[z+4*P[k]]-T[z]==8 and T[y]-T[y-4*P[k]]==4 for k in raw)
                ss+=F(1,256**e)
            cap=F('2e-11') if t==2 else F('4e-7')
            assert ss*hs2/Q<cap**2*A**2*(1-F(1,65536))**(8-t)
            c[0,t]=cap
    base.comparison(c,A,SIGMA)
    for s,t in ((0,3),(3,0)): three_stars(T,s,t)
    c=base.strengthen(T,4,base.GLOBAL,{(0,2):'2.5e-13'})
    c.update({(0,3):F('1.36e-8'),(1,2):F('1e-12')})
    c.update({(0,0):F('5e-23'), (1,3):F('4e-8'), (2,2):F('4e-8'),
              (0,4):24*r/Q/A**4})
    base.comparison(c,A,RHO)

RHO=F('1.61e-19')
SIGMA=F('3e-18')


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    sys.modules['refine']=sys.modules[__name__]
    import sources
    R=old.make_matrix()
    if '--full' in sys.argv:
        old.certify(1,R,BYTE,F('0.00058'))
        old.certify(4,R,F('0.00058'),F('1.4e-13'))
    local(R)
    global_ops(old.ranklist(R,4))
    sources.estimates()
