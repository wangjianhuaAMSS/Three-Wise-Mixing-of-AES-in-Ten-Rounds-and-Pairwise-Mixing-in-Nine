"""Ten rounds via joint restrictions on central and terminal types."""
from fractions import Fraction as F
from math import log2
import sys
import linked_ten as prior
import axis_join as ax
import edge_leak as el
import power_slices as ps
from linked_ten import lb,ft,pb,lt,FPAIR,PAIRS

def coupled(main,leakage,residual,other):
    # A single W can be reconstructed from its entries on the three
    # point lines and the zero-mean condition. The all-column mean is
    # also a component of the no-W test, so use the same norm budget.
    q=ps.Q
    c=ps.root(F(3,q-3))
    shift=[c*ps.root(4-u)*v for u,v in enumerate(leakage,1)]+[F(0)]
    d=ft.norms([x+y for x,y in zip(main,shift)])+residual
    e=other+2*c*ft.norms(leakage)
    return d,e,ft.norms(shift)

def restart_cost(rare,all_six,multi):
    # In the prior bound rare >= 6*mu_2. With just one nonzero
    # column after four rounds, any of four columns before U
    # determines all of them. Use the fourth moment, then Cauchy.
    assert prior.cp.PEAK==F(271,256**5)
    single=4*prior.cp.PEAK**2*ps.root(rare/6)
    assert 0<=single<=rare and multi<=all_six
    return rare*multi+single*(all_six-multi)

def cuts(tables):
    main,rem=lb.cuts(tables)
    a=ax.revise(main)
    return ps.revise(ax.tighten_ends((a[0],a[1],a[2].copy()))),ps.revise(rem)


def run(rows,energies,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    multi=ft.six(rows[1:])
    print('joined six',float(restart),flush=True)
    assert multi<F('3.838e-9')
    print('joined multi-column six',float(multi))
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
        print('joined group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('joined rejected x 2^120',float(small*2**120))
        print('joined remaining u=1..3 x 2^120',
              *(float(x*2**120*ft.DELTA) for x in leakage))
        print('joined shifted norm, other, ungrouped tail x 2^120',
              *(float(x*2**120) for x in (shift,other,rare*restart)))
        print('joined coupled, remaining, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('joined pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert restart<F('4.546e-9')
    assert pure*2**120<F('.027427') and total*2**120<F('.027749')
    assert F('.027749')**1000*2**5171<1
    assert F('.027749')*F('2.071')<F('.057491')
    assert 2**2935<gap**1000<2**2936
    print('PASS pure < 0.027427 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.027749 x 2^-120 < 2^-125.171')
    print('PASS sufficient-condition gap in (2.935,2.936) bits')
    return pure,total

def report():
    ps.report()
    for t,u in ((4,2),(3,3),(4,3)):
        for single in ([False,True] if t+u==6 else [False]):
            print('joined types t,u,single,edges,norm',t,u,single,
                  len(ax.patterns(t,u)),float(ax.high(t,u,single)))
    for s in (0,1,2,3,4):
        print('joined t=4 s, ratios u=2,3',s,float(ax.two(s)/lt.two(s)),
              float(ax.main_three(s)/lt.main_three(s)))
    print('joined open t=3 normalized',float(ax.right(2)),float(ax.right(3)))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    args=prior.prepare('--full' in sys.argv)
    prior.run(*args)
    report()
    run(*args)
