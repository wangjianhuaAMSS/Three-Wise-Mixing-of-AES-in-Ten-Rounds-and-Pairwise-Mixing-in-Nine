"""Use the column pure norm on eligible components of terminal tests."""
import sys
from math import comb,factorial,log2
from fractions import Fraction as F
import local_pure as lp
import pivot_ten as pt
import pivot_bridge as pb
from pivot_bridge import (short,A,bW,bD,bL,j,ONE,BP,cap_swap,low_peak,
                          AXIS,root,pairgain,Q,sb,remainder)
from pivot_ten import ft,at,FPAIR,PAIRS
from fourth import root_down

fraction=lp.PURE/A
loss=2*(root(F(3))+root(F(6)))/root_down(F(Q-6))

def one(s):
    if s==4:
        return 2*(short(1)*short(4)+fraction*A**5*bL**3)
    low=short(1)*root(4*255*254*ONE**3*low_peak())
    high=A**5*root(cap_swap(bL**3,bL**2,True)**2+
                   cap_swap(bD**3,bD**2)**2)
    return 2*(low+fraction*high)

def two(s):
    # At least two middle axes and common single-lane cases are retained.
    deg=6*(bW if s==4 else bL)**2*pairgain**2
    if s==4:
        many=root(F(6))*bL**2
        few=2*(AXIS*j*bW**2+AXIS**2*bW**3)
        def discount(r,other):return r
    else:
        many=root(12*cap_swap(bL**2,bL,True)**2+
                  4*cap_swap(bL**2,bL)**2)
        def low(k):
            count=comb(4,k)*factorial(3)//factorial(3-k)*256**(4-k)
            return count*ONE**(3-k)*BP**k
        few=4*AXIS**2*root(sum(low(k) for k in range(4))*sb.rb.peak_square(0))/A**4
        discount=cap_swap
    # Two different exterior axes. Any joint position determines all.
    axes=root(6*discount(bL**3,bL**2)**2+
              24*discount(bL**2*pairgain,bL*pairgain)**2)
    many=root((fraction*many)**2+axes**2)
    joined=root(many**2+deg**2) if s==4 else many+deg
    return root(F(6))*A**6*(joined+few)

def main_three(s):
    left=sb.left_gain(s,3)
    other=sb.left_gain(s,2)
    all_middle=54*pairgain**4*other
    # With three exterior axes any two middle positions determine all.
    two_joint=12*bW**2*other
    # If only one is joint, each direction occurs twice among the six
    # axes. A single exterior or middle index then determines all others.
    singleton=360*bW*pairgain**4
    joint=root((2*fraction*bW*left)**2+(two_joint+singleton)**2)
    return 2*A**7*(joint+all_middle)

def restrict(tables):
    pre,post,end=tables[0]
    cuts=pre.copy(),post.copy(),end
    for u,fun in enumerate([one,two,main_three],1):
        for s in range(5):
            v=fun(s)
            if s<4 and u<3:v*=root(F(4,4-s))
            for leg in cuts[:2]:
                leg[s,4,u]=min(leg[s,4,u],v)
    return cuts

def run(rows,data,g,tables):
    restart=ft.six(rows)
    pure=F(0)
    assert len(rows)==6 and restart<F('3.158e-8')
    cuts=restrict(tables)
    print('local fraction, terminal loss',float(fraction),float(loss))
    for i,row in enumerate(at.revised(rows,data,g)):
        _,old,e,t,*_=ft.components(row,tables,restart,pb)
        full=ft.propagate(row[0],cuts,True,sys.modules[__name__])
        main=ft.norms(full)
        residual=old*loss
        d=min(old,main+residual)
        val=d+e+t
        print('local group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('local direct, leakage, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
        pure=max(pure,val)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319
    gap=pure*2**128/F('.9178')
    print('local pure and total x 2^120, gap',float(pure*2**120),
          float(total*2**120),log2(gap),flush=True)
    assert pure*2**120<F('.55881') and total*2**120<F('.55913')
    assert 2**7284<gap**1000<2**7285
    assert F('.55913')**1000*2**838<1
    print('PASS pure < 0.55881 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.55913 x 2^-120')
    print('PASS gap to sufficient condition in (7.284,7.285) bits')
    return pure,total


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    lp.certify()
    args=pt.prepare('--full' in sys.argv)
    pt.run(*args)
    run(*args)
