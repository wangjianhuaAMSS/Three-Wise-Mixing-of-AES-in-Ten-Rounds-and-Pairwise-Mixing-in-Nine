"""Refine the genuine four-round blocks via the five adapted bases."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,product
from math import comb
import fourth as f
from fourth import A,B,Q,G,c,r,root,P
from axis_atoms import CAP

BP=B-F(1,Q)
assert CAP<BP<A*A
pairgain=root(BP)/A

def gram_error(n):
    return (1+F(3,65536)+F(1,Q))**n-1

def schur(rows,cols):
    return root(max(rows.values(),default=0)*max(cols.values(),default=0))

def zero(T):
    N=Q**4
    M=(N-1)*(N-2)
    flags=[]
    for tags in product(range(5),repeat=4):
        z=sum(x*P[i] for i,x in enumerate(tags))
        h=sum((0,1,1,1,2)[x] for x in tags)
        n=Q**(8-h)
        a=tuple(Q**(tags.count(0)+tags.count(i))-1 for i in (1,2,3))
        flags.append((z,h,a,n-1-sum(a),r.redundant(tags)))
    rows=[[0]*625 for j in range(2)]
    cols=[[0]*625 for j in range(2)]
    for x,h,a,b,drop in flags:
        if drop:continue
        for y,k,t,d,j in flags:
            v=abs(M*(256**(32-T[x+625*y])-1)-(N-2)*sum(i*u for i,u in zip(a,t))-b*d)
            w=v*65536**(h+k)
            rows[j][x]+=w
            cols[j][y]+=w
    return sum(root(F(max(rows[j])*max(cols[j]),M*M*Q**16))*gram_error(4)**j
               for j in range(2))/G**4

# Every adapted basis gives a support restriction even if the amplitudes
# in that basis have signs. Each rank table uses only homogeneous constraints.
def representations(T):
    # Full Walsh: annihilator flags and the dual graph.
    # For a dual constraint Z^perp, the dual rank is
    # dim(C) - codim(Z) + rank(primal constraints Z).
    def codes(a):
        ws=[]
        for b in (4,0,1,2,3):
            word=0
            for i,x in enumerate(a):
                if x==5:d=0
                elif b==4:d=x
                elif b==0:d=(4,2,1,3,0)[x]
                else:d=4 if b==x else (2 if x==0 else (1 if x==4 else 0))
                word+=P[i]*d
            ws.append(word)
        return ws
    @lru_cache(None)
    def dual(z):
        u=h=0
        for i in range(8):
            x=z%5
            z//=5
            j=(4,2,1,3,0)[x]
            u+=P[i]*j
            h+=4*(0,1,1,1,2)[j]
        return T[u]+32-h
    # in mixed bases, each channel is MDS and their equations decouple
    @lru_cache(None)
    def saved(tags,raw):
        if len(raw)<=1:return 0
        best=0
        for b,z in zip((4,0,1,2,3),codes(tags)):
            R=dual if b==0 else T.__getitem__
            full=R(z+sum(4*P[i] for i in raw))
            for l in range(1,len(raw)-best):
                if any(R(z+sum(4*P[i] for i in sub))==full for sub in combinations(raw,l)):
                    best=len(raw)-l
                    break
        return best
    return saved

def mixed(T,saved,s,t):
    m=s+t
    L=[Counter() for _ in range(2)]
    R=[Counter() for _ in range(2)]
    bins=Counter()
    for a,d,e,n,raw,z in r.entries(T,4,s,t):
        tags=a+d
        coarse=[x for x in tags if x!=5]
        small=m<=4 and e==4*(5-m)
        uniform=m==5 and len(set(coarse))==1
        if small:
            assert r.redundant(coarse)
            assert T[sum(P[i] for i in raw)]==m*4
            j=1
            val=F(1,16**e)
        elif uniform:
            assert e==0
            # Savings for the nondegenerate and degenerate common index.
            non=(root(CAP)/A)**3
            L[1][a]+=pairgain**3
            R[1][d]+=pairgain**3
            val=non
            j=0
        else:
            j=0
            k=saved(tags,raw[:s])+saved(tags,raw[s:])
            bins[e,k]+=1
            val=F(1,16**e)*pairgain**k
        L[j][a]+=val
        R[j][d]+=val
    lo=schur(L[1],R[1])*gram_error(4-s)*gram_error(4-t)
    hi=schur(L[0],R[0])
    print('mixed positions',s,t,'(exponent,saved)',sorted(bins.items()),flush=True)
    return min(A**m,(hi+lo)*A**m/f.root_down(G**(8-m)))

def partial(T,S,Sp,m,rev):
    s,t=(m,0) if rev else (0,m)
    hist=Counter()
    for a,d,e,n,raw,z in r.entries(T,4,s,t):
        y=z+sum(4*P[i] for i in raw)
        modes=set()
        for i in raw:
            dx=T[z+4*P[i]]-T[z]
            dy=T[y]-T[y-4*P[i]]
            if dx-dy==8:
                modes.add('all')
            elif dx==4 and dy==0 and any(T[z+j*P[i]]==T[z] for j in (1,2,3)):
                modes.add('pair')
            elif dx==8 and dy==4 and any(T[y-(4-j)*P[i]]==T[y]-dy for j in (1,2,3)):
                modes.add('pair')
            else:
                assert dx-dy>=4
                if m==3:assert (dx,dy,n) in [(4,0,4),(8,4,20)]
                modes.add('other')
        if m==4:
            assert modes=={'all'}
            u=sum(4*P[i] for i in raw[:2])
            ell=T[z+u]-T[z]-T[y]+T[y-u]
            assert ell>=8
            if ell==8:
                # In one of the adapted bases all four coordinates are
                # bijective functions of a single two-channel index.
                labels=a if not s else d
                assert diagonal(labels)
                hist[e,'diag']+=1
            else:hist[e,ell]+=1
        else:
            assert len(modes)==1 or m==2 and e>=16
            hist[e,'all' if modes=={'all'} else 'pair' if modes=={'pair'} else 'other']+=1
    print('one side',s,t,'squared weights',dict(hist),flush=True)
    v=F(0)
    for (e,mode),num in hist.items():
        if mode=='diag':
            cap=(CAP**2*S[2]**2+6*BP**2*Sp[2]**2)/Q**2
        elif isinstance(mode,int):
            cap=S[2]**4/256**mode
        elif mode=='all':
            cap=S[m]**2/Q**2
        elif mode=='pair':
            cap=Sp[m]**2/Q
        else:
            cap=S[m]**2/Q
            if m==3:cap=min(cap,(CAP*S[2]**2+3*BP*Sp[2]**2)/Q)
        v+=F(num,256**e)*cap
    return root(v/G**(8-m))

def diagonal(labels):
    if labels.count(4)==2 or labels.count(0)==2:
        # Each channel then has one free site, possibly with two
        # different nonzero line directions as input generators.
        l=sorted(x for x in labels if x in (1,2,3))
        if len(l)==2 and l[0]!=l[1]:return True
    for b in range(5):
        if labels.count(b)==3:
            return (b in (0,4))==(next(x for x in labels if x!=b) in (0,4))
        if b in (1,2,3) and labels.count(b)==2 and 0 in labels and 4 in labels:return True
    return False

def four_output(S,Sp,s):
    # One or two input stars, four output stars. Distinct coarse
    # flags have intersection/sum ratio <= 1/Q.
    n=4-s
    same=comb(4,s)*5
    adjacent=comb(4,s)*6*(2**n-2)
    other=comb(4,s)*5**n-same-adjacent
    flat=A**(2*s)*other*S[4]**2/Q**2
    if s==2:
        return root((same*A**8*BP**2+adjacent*A**4*S[4]**2/Q+flat)/G**n)
    # Separate the ordinary coefficient array and the error array.
    theta=(B+F('4e-9'))/2
    v=A**2*(CAP*S[2]**2+3*BP*Sp[2]**2)/Q
    good=same*A**4*CAP**3+adjacent*theta*v+flat
    bad=same*A**4*BP**3+adjacent*A**2*v
    return (root(good)+gram_error(3)*root(bad))/f.root_down(G**n)

def build(T,S,Sp):
    saved=representations(T)
    caps={(0,0):zero(T),(0,1):F('1e-22')*A,(1,1):f.mixed11(T)*A**2}
    for m in range(2,5):
        caps[0,m]=max(partial(T,S,Sp,m,i) for i in (False,True))
    for i,j in [(1,2),(1,3),(2,2),(2,3),(3,3)]:
        caps[i,j]=max(mixed(T,saved,s,t) for s,t in sorted({(i,j),(j,i)}))
    for s in (1,2):
        caps[s,4]=four_output(S,Sp,s)
    return caps

RHO=F('6.74e-24')

def certify(full=False,target=RHO):
    R=c.make_matrix()
    if full:
        import axis_atoms
        axis_atoms.certify(R)
        axis_atoms.slices()
        f.atom_checks(R)
        hs=f.fiber_hs(R)
        vals=[f.schatten(hs[i],i) for i in range(2)]
        assert all(vals[i][k]<bounds[i][k] for i in range(2) for k in (2,3,4))
    caps=build(c.ranklist(R,4),*bounds)
    return f.check_caps(caps,target)

bounds=[{2:F('1.366e-6'),3:F('1.602e-10'),4:F('2.731e-14')},
        {2:F('1.306e-7'),3:F('1.745e-11'),4:F('2.631e-15')}]
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    certify(True)
