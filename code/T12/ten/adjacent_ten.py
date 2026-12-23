"""Numerical certificate for ten independent-key rounds.
Use --full to check the inherited estimates. Additional byte checks and
their compiler commands are listed in the accompanying proof.
"""
from fractions import Fraction as F
from math import log2
import sys
import adjacent_prefix as ap
import split_ten as ft
from split_ten import st,v,sb,fp,rt,PAIRS,FPAIR,DELTA,sqrt,Q


def revised(rows,data,g,rare_fn=ap.rare):
    cases=[rare_fn(data,g,s) for s in (True,False)]
    out=[]
    for i,(vec,rare) in enumerate(rows):
        m,tail,pre,post=cases[int(i>0)]
        x,y=map(list,vec[0])
        assert x==y and tail<=rare
        x[0]=y[0]=sqrt(x[0]**2+126*m**2/((Q-1)**2*(Q-2)**2))
        x[1]=sqrt(x[1]**2+72*pre**2/(Q-1)**2)
        y[1]=sqrt(y[1]**2+72*post**2/(Q-1)**2)
        out.append(([(x,y)]+vec[1:],tail))
    return out


def run(rows,data,g,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    print('six before rare revision',float(restart))
    assert restart<F('8.900e-8')
    pure=F(0)
    for i,row in enumerate(revised(rows,data,g)):
        val,d,e,t,full,rem=ft.components(row,tables,restart)
        print('group',i,'main u=1..4 x 2^119',*(float(x*2**119) for x in full))
        print('residual u=1..3 x 2^119',*(float(x*DELTA*2**119) for x in rem))
        print('direct, leakage, tail, pure, total x 2^119',
              *(float(x*2**119) for x in (d,e,t,val,val+PAIRS)),flush=True)
        pure=max(pure,val)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319
    gap=pure*2**128/F('.9178')
    print('pure, total x 2^119',float(pure*2**119),float(total*2**119))
    print('gap',log2(gap),'ratio to previous',float(F('.69454')/2**117/total))
    assert pure*2**119<F('.80356')
    assert total*2**119<F('.80372')
    assert 2**8808<gap**1000<2**8809
    assert total*2**117*F('3.456')<F('.69454')
    print('PASS pure < 0.80356 x 2^-119')
    print('PASS full TV (assuming Ren-Yu) < 0.80372 x 2^-119')
    print('PASS gap to sufficient condition in (8.808,8.809) bits')
    return pure,total


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    rt.extra_condition()
    if '--full' in sys.argv:
        from axis_atoms import certify
        certify(tighter=True)
        rt.o.confirm()
        st.d.byte_checks()
    rt.ra.certify()
    sb.verify_dense()
    data=fp.fa.data()
    _,three=v.small_support()
    aux=st.ms.bounds(data[1],True,True)
    assert max(x for x,y in aux)<539
    g=v.gram()
    rows=fp.prefix(data,aux,g,three,ap.estimates)
    run(rows,data,g,sb.tables())
