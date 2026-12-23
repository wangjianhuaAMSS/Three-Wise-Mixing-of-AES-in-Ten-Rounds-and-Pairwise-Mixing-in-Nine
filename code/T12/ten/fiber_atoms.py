"""Column estimates for the first four rounds. Exact upper bounds on
the energy and the l2 norm of its single-difference marginal.
"""
from fractions import Fraction as F
from itertools import combinations, permutations
from functools import lru_cache
import support_ten as st
import repeated_atoms as ra
from support_ten import v, s, sqrt, P, PT, T0, p2, o, ms

q=256
d=v.t2
off=F(5,q*q)
fd=sqrt(F(760,q**4))

@lru_cache(None)
def regular_peak(l,lines):
    # l >= 6 active positions in the union of the input and output.
    # The first three joint inputs of an equation give the base term.
    triple=sqrt(F(8891,2048*q**2)*d)
    if not lines:
        pair=F(316,q**3)
        rest=F(1,64**3) if l==6 else F(508,q**4)
        return (triple+9*pair+54*rest)/q**3
    # Eliminate four positions including every occurrence of one line.
    # No mark, or a mark on the distinguished line alone: use p2.
    u=max(min(lines,l-5),4-(l-lines))
    assert 1<=u<=4
    return (2**(u+1)*p2+(4**4-2**(u+1))*F(1,64**2))/q**4

@lru_cache(None)
def short_numerators(h):
    # Per placement of the nonzero output support, bound the sums
    # of path multiplicities and their squares before the last S.
    if h==1:return [(256,268)]
    if h==2:
        # Only one of four rows can align the two fixed heavy atoms.
        return [(268,508)]+[(36,60)]*3
    if h==4:
        assert ra.heavy()==F(66,q**4)
        assert all(2*16**i<=2+255*i for i in range(3))
        return [(66,36+510)]*4
    assert h==3
    c=o.c
    def mul(x,y):return c.mt[x][y]
    def m(i,a):return (2,3,1,1)[(a-i)%4]
    def det(i,j,a,b):return mul(m(i,a),m(j,b))^mul(m(i,b),m(j,a))
    rows=[]
    for J in combinations(range(4),3):
        bounds=[]
        for i,j in combinations(range(4),2):
            a=[det(i,j,r,t) for r,t in combinations(J,2)]
            assert min(a)>0
            ratios={mul(x,c.inv[y]) for x,y in permutations(a,2)}
            if 7 in ratios:
                # Denominator q^3. The chosen pair has overlap at
                # most 13, so the pair cannot both have weight 4.
                bounds.append((13+3*4,4*13+15*16))
            elif ratios&{2,3,140}:
                bounds.append((36+3*16,16*36+15*256))
            else:bounds.append((252+4**3,252+4**6))
        rows.append(sorted(bounds))
    assert all(r==rows[0] for r in rows)
    return rows[0]

@lru_cache(None)
def short(h):
    k=5-h
    energy=fiber2=mass=F(0)
    for b,c in short_numerators(h):
        a=F(b,q**h)
        y=F(c,q**(2*h))
        mass+=a
        energy+=d**k*y+off**k*a**2
        fiber2+=(fd**k*y+off**k*a**2)**2
    if h==2:
        # Alternative envelope when the aligned row has unequal scalars.
        other=[(268,268+24),(36,36+240),(36,60),(36,60)]
        e2=r2=F(0)
        for b,c in other:
            a,y=F(b,q**h),F(c,q**(2*h))
            e2+=d**k*y+off**k*a**2
            r2+=(fd**k*y+off**k*a**2)**2
        energy,fiber2=max(energy,e2),max(fiber2,r2)
    print('short',h,short_numerators(h),'mass, energy, fiber2',
          *(float(x) for x in (mass,energy,fiber2)))
    return mass,energy,fiber2

def data():
    for l in range(6,9):
        caps=[regular_peak(l,k) for k in range(min(l,3*(l-5))+1)]
        print('regular joint peak x 2^32 l=',l,*(float(x*q**4) for x in caps))
        assert max(caps)<F('.31')/q**4<PT
    short_table={h:short(h) for h in range(1,5)}
    table=s.conditioned(v.BYTE,p2,d,F(1,64),Q=q,peak=F(1,64),
            fiber_energy=F(760,q**4),affine=True,by_profile=True)
    T,H={},{}
    for f,row in table.items():
        h=len(f)
        assert all(len(a)+h>=5 for a in row)
        cut=(0,)*(5-h)
        assert all(len(a)+h>5 or (a==cut and f==(0,)*h) for a in row)
        u=sum(x*regular_peak(h+len(a),h+len(a)-f.count(0)-a.count(0))
              for a,x in row.items() if a!=cut)
        w=F(0)
        if cut in row:
            mass,e,w=short_table[h]
            row[cut]=min(row[cut],e)
            w=min(w,P*PT*row[cut])
        T[f]=min(T0,sum(row.values()))
        H[f]=min(P*PT*T[f],(sqrt(w)+sqrt(P*u))**2)
    def envelope(t):return {h:max(x for a,x in t.items() if len(a)>=h) for h in range(1,5)}
    W=envelope(T)
    R=envelope(H)
    for h in range(1,5):
        print('energy x 2^40, fiber2 x 2^100 and relative, h >=',h,
               float(W[h]*2**40),float(R[h]*2**100),float(R[h]/(P*PT*W[h])))
    return table,T,H,W,R

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    data()
