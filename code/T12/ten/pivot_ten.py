"""Certificate with repeated-byte Gram bounds and restricted pivots.
Run with assertions enabled. --full rechecks the inherited Python estimates.
"""
from fractions import Fraction as F
from math import log2
import sys
import pivot_atoms as pa
import pivot_bridge as pb
import adjacent_ten as at
from adjacent_ten import st,v,sb,fp,rt,PAIRS,FPAIR,DELTA,ft,ap


def run(rows,data,g,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    print('six before revision',float(restart))
    assert restart<F('3.158e-8')
    pure=F(0)
    for i,row in enumerate(at.revised(rows,data,g)):
        val,d,e,t,full,rem=ft.components(row,tables,restart,pb)
        print('group',i,'main u=1..4 x 2^120',*(float(x*2**120) for x in full))
        print('residual u=1..3 x 2^120',*(float(x*DELTA*2**120) for x in rem))
        print('direct, leakage, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
        pure=max(pure,val)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319
    gap=pure*2**128/F('.9178')
    print('pure, total x 2^120',float(pure*2**120),float(total*2**120))
    print('gap',log2(gap),'ratio to previous',float(F('.80372')/2**119/total))
    assert pure*2**120<F('.64082')
    assert total*2**120<F('.64114')
    assert 2**7481<gap**1000<2**7482
    assert total*2**119*F('2.507')<F('.80372')
    print('PASS pure < 0.64082 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.64114 x 2^-120')
    print('PASS gap to sufficient condition in (7.481,7.482) bits')
    return pure,total


def prepare(full=False):
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    pa.measure()
    pa.verify()
    import optimize as o
    assert o.triples(256,v.BYTE,F(1,64),v.p2,v.t2,4)<F('.150')/2**40
    rt.extra_condition()
    if full:
        from axis_atoms import certify,slices
        certify(tighter=True)
        slices()
        rt.o.confirm()
        st.d.byte_checks()
    rt.ra.certify()
    sb.verify_dense()
    data=fp.fa.data()
    _,three=v.small_support()
    aux=st.ms.bounds(data[1],True,True)
    assert max(x for x,y in aux)<539
    g=v.gram()
    rows=fp.prefix(data,aux,g,three,ap.estimates,rare_joint=True)
    return rows,data,g,pb.tables()


if __name__=='__main__':
    run(*prepare('--full' in sys.argv))
