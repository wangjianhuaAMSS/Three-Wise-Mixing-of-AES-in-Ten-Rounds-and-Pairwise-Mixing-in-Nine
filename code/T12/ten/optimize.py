"""Exact finite inequalities for the 16-round three-point candidate.
Python 3.9+, no dependencies.  Use python3 -B optimize.py --full.
Without --full, the two earlier sector tables are taken as lemmas.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import comb
import sys
import certificate as old

Q = 2**32
BYTE = F(19,256)
PAIR_BYTE = F('0.072')
A = F('0.00039')
RHO = F('1.7e-17')
SIGMA = F('3.1e-14')
KEYS = [(0,0),(0,1),(0,2),(0,3),(1,1),(1,2)]
LOCAL = dict(zip(KEYS, map(F, ('0.00013','0.00001','0.05','1','0.005','0.15'))))
GLOBAL = dict(zip(KEYS, map(F, ('4e-19','1e-22','3e-9','2.1e-4','1e-13','1e-8'))))

def positive(H):
    # Eliminate a symmetric matrix by exact Schur complements.
    n=len(H)
    assert all(H[i][j]==H[j][i] for i,j in product(range(n),repeat=2))
    for k in range(n):
        assert H[k][k]>0
        for i,j in product(range(k+1,n),repeat=2):
            H[i][j] -= H[i][k]*H[k][j]/H[k][k]

def comparison(caps,a,b):
    positive([[(b if i==j else 0)-caps.get(tuple(sorted((i,j))),1)*a**(i+j)
               for j in range(5)] for i in range(5)])
    print('PASS comparison, local factor',a,'target',b,flush=True)

def byte_bounds():
    sums=[]
    for t in range(1,256):
        counts=Counter((old.inv[u]^old.inv[u^1],old.inv[u]^old.inv[u^t])
                       for u in range(256))
        sums.append(sum(v*v for v in counts.values()))
    assert sums[0]==520 and max(sums[1:])==268
    # Index F* by powers of 03. The inverse pair kernel is a normalized
    # reverse circulant, and its square is a circulant autocorrelation.
    exp=[1]
    for _ in range(254): exp.append(old.mt[3][exp[-1]])
    assert len(set(exp))==255 and old.mt[3][exp[-1]]==1
    cnt=Counter(old.inv[u]^old.inv[u^1] for u in range(256))
    assert 0 not in cnt and Counter(cnt.values())=={2:126,4:1}
    v=[255*cnt[x]-256 for x in exp]
    a=[sum(v[i]*v[(i+j)%255] for i in range(255)) for j in range(255)]
    for _ in range(7):
        a=[sum(a[i]*a[j-i] for i in range(255)) for j in range(255)]
    assert 0 < 255*a[0] < (255*256*PAIR_BYTE)**256
    print('PASS pair byte trace bound, triple column energy',max(sums[1:]),'/ 65536')
    # Sum squared Hilbert-Schmidt norms of the five by five sector blocks.
    h=3*(F(255*sums[0],256**2)-1)+F(255*sum(sums[1:]),256**2)-1
    e=[comb(4,s)*5**(4-s)*h**s for s in range(5)]
    total=sum(LOCAL.get(tuple(sorted((s,t))),1)**2
              *min(e[s]*BYTE**(2*t),e[t]*BYTE**(2*s))
              for s,t in product(range(5),repeat=2))
    assert total<20**2
    print('PASS word residual Hilbert-Schmidt norm < 20, byte residual squared =',h)

def mds(R):
    for d,T in [(1,R),(4,old.ranklist(R,4))]:
        for select in combinations(range(8),4):
            assert T[sum(5**i for i in select)] == 4*d
    print('PASS 2 x 70 MDS tests')

def frame(d,pair):
    if pair: return F(15,16)  # eigenvalues 1 +/- 1/16
    lam=F('.84') if d==1 else F('.99995')
    u=F(1,16**d)
    H=[[(1-lam if i==j else u if ((i in (0,4))!=(j in (0,4))) else u*u)
        for j in range(5)] for i in range(5)]
    positive(H)
    return lam

def schur(edges,sq):
    # Sparse integer matrix Z. Test (Z^T Z)v < sq v with a positive v.
    rows=sorted(set(i for i,j,w in edges))
    cols=sorted(set(j for i,j,w in edges))
    assert rows and cols
    v=dict.fromkeys(cols,1)
    for _ in range(64):
        a=dict.fromkeys(rows,0)
        b=dict.fromkeys(cols,0)
        for i,j,w in edges: a[i]+=w*v[j]
        for i,j,w in edges: b[j]+=w*a[i]
        if all(b[j]*sq.denominator < v[j]*sq.numerator for j in cols):
            return
        v=b
    raise ArithmeticError('Schur witness not found')

def check_sector(T,d,s,t,cap,pair=False):
    """Inclusive flags in W, arbitrary residual at a star. For a genuine
    three-point block, remove single-difference flags on the coarse side.
    Input sites are 0..3. Output sites are 4..7.
    """
    assert s+t and (not pair or d==1)
    lam=frame(d,pair)
    alphabet=range(2 if pair else 5)
    edges=[]
    removed=0
    for X in combinations(range(4),s):
        for Y in combinations(range(4,8),t):
            raw=X+Y
            pos=[i for i in range(8) if i not in raw]
            dx,dy=(sum(4*5**i for i in L) for L in (X,Y))
            for flags in product(alphabet,repeat=len(pos)):
                lab=[5]*8
                for i,c in zip(pos,flags): lab[i]=c
                if not pair and not s*t:
                    coarse=set(lab[:4] if not s else lab[4:])
                    if any(coarse<={0,j} or coarse<={j,4} for j in (1,2,3)):
                        removed+=1
                        continue
                z=sum(c*5**i for i,c in zip(pos,flags))
                fixed=z+dx+dy
                r=T[z]
                rms=False
                for site in raw:
                    u=5**site
                    fiber=T[fixed]-T[fixed-4*u]
                    image=T[z+4*u]-r
                    if (fiber==2*d or image==0 or
                        (fiber==d and any(T[z+j*u]==r for j in (1,2,3)))):
                        break
                    rms |= image==2*d and fiber==0
                else:
                    h=d*sum((0,1,1,1,2)[c] for c in flags)
                    e=T[z+dx]+T[z+dy]-h-2*d*(s+t)
                    assert 0<=e<=16*d
                    if (s,t) in ((0,4),(4,0)):
                        assert d==4 and rms and e==0
                    edges.append((tuple(lab[:4]),tuple(lab[4:]),16**(16*d-e)))
    sq=cap**2*lam**(8-s-t)*16**(32*d)
    if sum(w*w for i,j,w in edges)>=sq:
        schur(edges,sq)
    print('PASS', 'pair' if pair else 'genuine', 'd,s,t =',d,s,t,
          'entries',len(edges),'excluded',removed,'cap',cap,flush=True)

def strengthen(T,d,caps,changes,pair=False):
    ans=caps.copy()
    for (s,t),c in changes.items():
        for i,j in sorted({(s,t),(t,s)}):
            check_sector(T,d,i,j,F(c),pair)
        ans[s,t]=F(c)
    return ans

def operators(R,T):
    byte_bounds()
    c=strengthen(R,1,LOCAL,{(0,2):'.041',(0,3):'.59'},True)
    comparison(c,PAIR_BYTE,A)
    c=strengthen(R,1,LOCAL,{(0,2):'.013',(0,3):'.60'})
    comparison(c,BYTE,A)
    comparison(GLOBAL,A,SIGMA)
    c=strengthen(T,4,GLOBAL,{(0,2):'2.5e-13',(0,3):'2.4e-8',
                             (1,3):'.00037',(2,2):'.0003',(0,4):'24'})
    # On both (0,4) and (4,0) one residual can use the RMS factor.
    c[0,4]*=F(20,Q)/A
    comparison(c,A,RHO)


def pair_source(q,alpha,p,b):
    # p = maximum atom, b = squared l2 norm for one active input.
    return max(sum(comb(4,k)*comb(k,t)*alpha**(2*t)*F(1,q-1)**(k-t)
                   *p**(2*(4-k))*b**min(t,h+k-4)
                   for k in range(5-h,5) for t in range(k+1))
               for h in range(1,5))

def triples(q,alpha,p,b,d,min_active=1):
    # b,d are squared l2 upper bounds for pair and triple inputs.
    assert d<=b
    # Each exact type after mixing and each choice of raw coordinates.
    # Only counts matter, so group the equivalent summands.
    groups=Counter()
    for out in product(range(5),repeat=4):
        active=[x for x in out if x!=4]
        z=4-len(active)
        zeros=tuple(out.count(i)+z for i in (1,2,3))
        for t in range(len(active)+1):
            for indices in combinations(range(len(active)),t):
                sel=[active[i] for i in indices]
                a=sel.count(0)
                raw=tuple(t-sel.count(i) for i in (1,2,3))
                w=(q-1)**(len(active)-t)*(q-2)**(active.count(0)-a)
                groups[z,zeros,t,a,raw,w]+=1
    assert sum(groups.values())==9**4
    vals={}
    for h in range(min_active,5):
        for inp in combinations_with_replacement(range(4),h):
            c=tuple(h-inp.count(i) for i in (1,2,3))
            if 0 in c: continue
            total=F(0)
            for (z,zeros,t,a,raw,w),count in groups.items():
                if any(g>=l for g,l in zip(zeros,c)): continue
                n=h-z
                k=min(t,n)
                j=min(k,inp.count(0))
                joint=p**(2*z)*b**(k-j)*d**j
                marginal=min(p**(2*g)*b**min(m,l-g) for m,l,g in zip(raw,c,zeros))
                val=min(joint,marginal)*alpha**(2*t)
                if t>n:
                    u=min(a,t-n)
                    val=min(val,joint*alpha**(2*n)*d**u*b**(t-n-u))
                total+=count*val/w
            vals[inp]=total
    worst=max(vals,key=vals.get)
    print('triple source, q =',q,'input multisets',len(vals),'largest bound at',worst)
    return vals[worst]

def sources():
    # For 5 <= l <= 8 the moment bound interpolates between these endpoints.
    p=F(5056,256**5)
    assert p==126*F(2,256)**5+F(4,256)**5
    assert p>=F(520,256**2)**4
    b=F(19,2**20)**2
    d=F(7,2**42)
    pair=pair_source(256,BYTE,F(1,64),F(520,256**2))
    triple=triples(256,BYTE,F(1,64),F(520,256**2),F(268,256**2))
    assert pair<b and triple<d
    print('PASS word squared norms below',b,d)
    pair=pair_source(Q,A,p,b)
    triple=triples(Q,A,p,b,d)
    assert pair<F(1,2**122) and triple<F(1,2**179)
    print('PASS four-round squared norms, pair < 2^-122, triple < 2^-179')
    print('ratios (display only)',float(pair*2**122),float(triple*2**179))

def final():
    N=2**128
    M=(N-1)*(N-2)
    direct=F(1,2**179)*RHO**6
    pair=F(3,N-4)*F(1,2**122)*SIGMA**6
    ratio=F(M,4)*(direct+pair)*2**258
    print('squared TV / 2^-258 <',float(ratio),'(display only)')
    assert ratio<1
    print('PASS 16 rounds, TV < 2^-129')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    R=old.make_matrix()
    if '--full' in sys.argv:
        old.certify(1,R,BYTE,F('0.00058'))
        old.certify(4,R,F('0.00058'),F('1.4e-13'))
    mds(R)
    operators(R,old.ranklist(R,4))
    sources()
    final()

