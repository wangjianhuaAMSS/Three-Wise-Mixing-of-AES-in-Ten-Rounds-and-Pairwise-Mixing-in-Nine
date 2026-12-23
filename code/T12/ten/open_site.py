"""Count orthogonal cases at the middle index left untransferred.
Run without -O. --full also verifies the older Python certificates.
"""
import sys
from math import log2
from fractions import Fraction as F
import cross_ten as xt
from cross_ten import ft,lt,pb,PAIRS,FPAIR
from pivot_bridge import (A,Q,G,root,root_down,comb,short,bW,bL,AXIS,
                          THETA,THETA1,pairgain)

def right(u):
    if u==2:
        zero2=(short(2)*bW**2/A**2)**2+bL**6
        line2=sum(b*b*((theta/A**2)**2+2*pairgain**4)
                  for theta,b in ((THETA1,bW),(THETA,bL)))
    else:
        assert u==3
        # If all three exterior stars are axes, all three central
        # frequencies are long and joint in the multi-lane case.
        high=root((pairgain**2*bL)**2+3*(bL*bW)**2)
        low=max(AXIS**2*bW,AXIS*pairgain**2)
        zero2=(high+2*low*max(AXIS*bW,pairgain**2))**2
        line2=(THETA/A**2)**2
    ans=root(comb(4,u)*4*(zero2+3*line2/Q+F(1,Q**2))/G)
    assert ans<pb.mid_right(u)
    print('open u, new factor, ratio',u,float(ans),float(ans/pb.mid_right(u)))
    return ans

def restrict(tables):
    cuts=lt.restrict(tables)
    T=pb.o.c.ranklist(pb.o.c.make_matrix(),4)
    legs={s:[pb.mid_left(T,s,b) for b in (True,False)] for s in (2,3)}
    for u in (2,3):
        h=right(u)*A**(u+3)
        for s in legs:
            for f,tab in zip(legs[s],cuts[:2]):
                tab[s,3,u]=min(tab[s,3,u],f*h)
            cuts[0][s,3,u]=min(cuts[0][s,3,u],cuts[1][s,3,u])
    return cuts

def run(rows,tables):
    restart=ft.six(rows)
    assert len(rows)==6 and restart<F('1.818e-8')
    pure=F(0)
    cuts=restrict(tables)
    for i,row in enumerate(rows):
        _,old,e,t,*_=ft.components(row,tables,restart,pb)
        full=ft.propagate(row[0],cuts,True,lt)
        residual=lt.loss*old
        d=min(old,ft.norms(full)+residual)
        val=d+e+t
        pure=max(pure,val)
        print('open group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('open direct, leakage, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('open pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert pure*2**120<F('.19901') and total*2**120<F('.19933')
    assert F('.19933')**1000*2**2326<1
    assert 2**5794<gap**1000<2**5795
    assert F('.19933')*F('2.805')<F('.55913')
    print('PASS pure < 0.19901 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.19933 x 2^-120 < 2^-122.326')
    print('PASS gap to sufficient condition in (5.794,5.795) bits')
    return pure,total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    args=xt.prepare('--full' in sys.argv)
    xt.run(*args)
    run(*args)

