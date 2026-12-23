"""Ten AES rounds, marked byte responses and conditional character moments."""
from fractions import Fraction as F
from math import log2
import sys
import axis_profile as spectrum
import marked_column as column
import profile_average as avg
import six_sites as six
import joined_ten as j
from joined_ten import prior,ft,lb,pb,ax,el,lt,PAIRS,FPAIR,cuts,coupled,restart_cost
from linked_ten import xt,cc,cp,v,st
def build(full):
    xt.lp.certify()
    old,m,g,z=xt.pt.prepare(full)
    xt.pt.run(old,m,g,z)
    xt.lt.run(old,m,g,z)
    cp.ap.distinct_input_lines()
    d=cc.data(m)
    aux=st.ms.bounds(d[1],True,True,cc.energy2())
    assert max(x for x,y in aux)<539
    _,three=v.small_support()
    return d,aux,g,three,z

def prepare(full):
    args=build(full)
    rows,energies=prior.build(*args[:-1])
    prior.run(rows,energies,args[-1])
    j.report()
    j.run(rows,energies,args[-1])
    return args,rows,energies

def refine(args,rows,energies):
    data,aux,g,three,tables=args
    print('marked calculation begins',flush=True)
    new,moments=column.revise(six.update(data))
    spec=spectrum.moments(new[1],aux)
    revised,en=avg.rebuild(new,spec,g,rows,moments,three)
    assert all(en[s][0]<=energies[s][0] for s in en)
    return run(revised,en,tables)

def run(rows,energies,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    multi=ft.six(rows[1:])
    print('marked six',float(restart),flush=True)
    assert multi<F('3.838e-9')
    print('marked multi-column six',float(multi))
    main,rem=cuts(tables)
    good=el.revise(rem)
    pure=F(0)
    for i,(vec,rare) in enumerate(rows):
        en=energies[i==0]
        old=ft.norms(ft.propagate(vec,tables[0],True,pb))
        full=lb.propagate(vec,main,True,en,ax)
        leakage=lb.propagate(vec,good,False,en,el)
        small=lb.propagate(vec,rem,False,en,lb)[0]*el.small
        residual=lt.loss*old
        previous=min(old,ft.norms(full)+residual)
        retained=F(ft.N,2)*sum(ft.norms(y) for x,y in vec)
        other=ft.SMALL*ft.rt.o.a.RHO*retained+small
        previous+=min(ft.DELTA*ft.rt.o.a.RHO*retained,
                      other+ft.DELTA*ft.norms(leakage))
        d,e,shift=coupled(full,leakage,residual,other)
        assert d+e<previous
        t=restart_cost(rare,restart,multi)
        assert (shift+e+t)*2**120<F('.003546')<F('.9178')/256
        val=d+e+t
        pure=max(pure,val)
        print('marked group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('marked rejected x 2^120',float(small*2**120))
        print('marked remaining u=1..3 x 2^120',
              *(float(x*2**120*ft.DELTA) for x in leakage))
        print('marked shifted norm, other, ungrouped tail x 2^120',
              *(float(x*2**120) for x in (shift,other,rare*restart)))
        print('marked coupled, remaining, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('marked pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert restart<F('1.20e-9') and multi<F('8.7e-10')
    assert pure*2**120<F('.009877') and total*2**120<F('.010198')
    assert F('.010198')**1000*2**6615<1
    assert F('.010198')*F('2.721')<F('.027749')
    assert 2**1461<gap**1000<2**1462
    print('PASS pure < 0.009877 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.010198 x 2^-120 < 2^-126.615')
    print('PASS sufficient-condition gap in (1.461,1.462) bits')
    return pure,total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    refine(*prepare('--full' in sys.argv))
