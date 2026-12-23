"""Ten-round certificate. Run the C++ checks and retain all assertions."""
import sys
from math import log2
from fractions import Fraction as F
import local_ten as lt
import cross_prefix as cp
from local_ten import lp,pt,pb,ft,FPAIR,PAIRS

def build(data,g,aux,three):
    joint,third=cp.ap.distinct_input_lines()
    a=cp.ap
    fixed=a.V2**2*joint+4*a.V2*a.p2**2*(third-joint)
    print('PASS distinct input lines incl. third direction',float(fixed))
    return cp.calculate(cp.tighten(data),aux,g,three,cp.powers)

def run(rows,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    print('cross six',float(restart))
    cuts=lt.restrict(tables)
    pure=F(0)
    for i,row in enumerate(rows):
        _,old,e,t,*_=ft.components(row,tables,restart,pb)
        full=ft.propagate(row[0],cuts,True,lt)
        residual=old*lt.loss
        d=min(old,ft.norms(full)+residual)
        val=d+e+t
        print('cross group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('cross direct, leakage, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
        pure=max(pure,val)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('cross pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert restart<F('1.818e-8')
    assert pure*2**120<F('.21836') and total*2**120<F('.21868')
    assert F('.21868')**1000*2**2193<1
    assert 2**5928<gap**1000<2**5929
    assert F('.21868')*F('2.556')<F('.55913')
    print('PASS pure < 0.21836 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.21868 x 2^-120 < 2^-122.193')
    print('PASS gap to sufficient condition in (5.928,5.929) bits')
    return pure,total

def prepare(full):
    lp.certify()
    old,data,g,tables=pt.prepare(full)
    pt.run(old,data,g,tables)
    lt.run(old,data,g,tables)
    aux=cp.st.ms.bounds(data[1],True,True)
    assert max(x for x,y in aux)<539
    _,three=cp.v.small_support()
    rows=build(data,g,aux,three)
    return rows,tables

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    run(*prepare('--full' in sys.argv))

