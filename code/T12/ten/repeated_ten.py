"""Exact assembly of the endpoint and residual path tables for 10 rounds."""
import sys
from fractions import Fraction as F
from itertools import permutations
from collections import Counter
from math import log2
import support_ten as st
import repeated_atoms as ra
import repeated_bridge as rb
from support_ten import A,N,norms,sqrt,o,v

FPAIR=F(3*(N-2),N-4)
PAIRS=F('.0822')/2**128
DELTA=2*sqrt(F(12,v.Q))
SMALL=sqrt(F(6)*(F(12,v.Q))**2+F(4*36,v.D))

def extra_condition():
    # Two rows i,j of the common direction, one row k that sees
    # precisely columns a,b of the three active line inputs a,b,d.
    coeff=st.s.coeff
    mul=o.c.mt
    for lane in (0,1):
        assert all(coeff(lane,i,a)==coeff(lane+2,i,a)
                   for i in range(4) for a in range(4))
    counts=Counter()
    for a,b,d in permutations(range(4),3):
        for i,j,k in permutations(range(4),3):
            fixed=0
            for lane in range(4):
                def m(i,a):return coeff(lane,i,a)
                def det(a,b):
                    return mul[m(i,a)][m(j,b)]^mul[m(i,b)][m(j,a)]
                assert min(det(a,b),det(a,d),det(b,d))>0
                z=mul[m(k,a)][det(b,d)]^mul[m(k,b)][det(a,d)]
                fixed+=int(z!=0)
            counts[fixed]+=1
    assert counts=={2:128,4:448}
    assert st.P*max(st.m3,F(17,256)**4,st.P)<st.T0
    assert ra.p2/64<F(1,4096)
    print('PASS third equation, determined lanes',sorted(counts.items()))

def propagate(lengths,tables,columns):
    pre,post,End=tables
    def cost(u,before,after):
        eu=norms([End[u,t] for t in range(5)])
        paths=[sum(min(pre[i,t,u]*before[i],post[i,t,u]*after[i])
                   for t in range(5)) for i in range(5)]
        return min(sum(paths[i] for i in range(5) if mask>>i&1)
                   +eu*norms([after[i] for i in range(5) if not mask>>i&1])
                   for mask in range(32))
    return [F(N,2)*sum(cost(u,x,y) for x,y in lengths) for u in columns]

def run(rows,tables,fiber=False):
    six=max(F(N,2)*sum(norms(y) for x,y in vec)+rare*(1+FPAIR) for vec,rare in rows)
    print('six',float(six))
    pure=F(0)
    for i,(vec,rare) in enumerate(rows):
        print('group',i)
        full=propagate(vec,tables[0],range(1,5))
        rem=propagate(vec,tables[1],range(1,4))
        print('u=1..4 main x 2^108',*(float(x*2**108) for x in full))
        print('u=1..3 residual x 2^108',*(float(x*2**108*DELTA) for x in rem))
        retained=F(N,2)*sum(norms(y) for x,y in vec)
        direct=norms(full)
        leakage=min(DELTA*o.a.RHO*retained,SMALL*o.a.RHO*retained+DELTA*norms(rem))
        tail=rare*six
        val=direct+leakage+tail
        pure=max(pure,val)
        print('direct, leakage, tail, pure, total x 2^108',
              *(float(x*2**108) for x in (direct,leakage,tail,val,val+PAIRS)),flush=True)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319
    print('pure, total x 2^108',*(float(x*2**108) for x in (pure,total)))
    print('gap bits',log2(pure*2**128/F('.9178')))
    if fiber:
        assert len(rows)==6 and six<F('8.900e-8')
        assert total*2**114<F('.88631')
        assert total*2**110*17<F('.99238')
        assert 2**13949<(pure*2**128/F('.9178'))**1000<2**13950
        print('PASS pure and (assuming Ren-Yu) full TV < 0.88631 x 2^-114')
        print('PASS gap between 13.949 and 13.950 bits')
        return pure,total
    assert six<F('.000003315')
    assert total*2**110<F('.99238')
    assert total*2**108*29<F('.90544')*8
    assert 2**1811<(pure*2**128/F('.9178'))**100<2**1812
    print('PASS pure and (assuming Ren-Yu) full TV < 0.99238 x 2^-110')
    print('PASS gap to sufficient pure bound between 18.11 and 18.12 bits')
    return pure,total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    extra_condition()
    if '--full' in sys.argv:
        from axis_atoms import certify
        certify(tighter=True)
        o.confirm()
        st.d.byte_checks()
    ra.certify()
    run(st.prefix(*st.build(),refined=True),rb.tables())
