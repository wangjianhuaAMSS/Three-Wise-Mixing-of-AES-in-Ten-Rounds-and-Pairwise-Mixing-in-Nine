"""Split single-active-column inputs; bound the three-line event by planes."""
from fractions import Fraction as F
from math import log2
from copy import deepcopy
import sys
import marked_ten as base
import marked_weights as mw
import profile_average as w
import plane_bound as plane
from marked_ten import ft,lb,pb,ax,el,lt,j,PAIRS,FPAIR,cp,st
from profile_average import q,Q,L,D,A,B,v,P,PEAK,sqrt,mean_env,cc

def populations():
    z=[list(row) for row in w.populations(True)]
    z[0][1]=plane.equal()
    z[2][1]=max(v.p2/64,cc.joint4/q**2)
    return list(map(tuple,z))

def one(data,moments,spectrum,g,original,coarse,i,z):
    table,T,H,W,R=data
    U,_=moments
    sub={a:row for a,row in table.items() if max(0,len(a)-2)==i}
    # The column table may be restricted on its input only. T, H,
    # the transition itself, and all their output bounds are unchanged.
    en,stars,f0=mw.four((sub,T,H,W,R),g,U,spectrum)
    mu=mean_env(z,{h:sqrt(t**3) for h,t in W.items()})
    m=mean_env(z,{h:t*t for h,t in W.items()})
    a=mean_env(z,W)
    m4=mean_env(z,{h:max(x for f,x in U.items() if len(f)>=h) for h in W})
    tail=60*P**2*a+6*m+24*min(m,PEAK*mu)
    pre=min(A*m,A*sqrt(m*m4))
    t=pre**2/A**2
    post=sqrt(cp.PURE**2*t+(A**2-cp.PURE**2)*min(t,3*m*m/(Q-4)))
    acc,_=w.body(data,spectrum,z,original)
    d0=sqrt(acc[0]+126*m*m/D**2)+sqrt(F(46*12,Q))*original[0][0]
    acc[3]+=A**6*(4*PEAK**2*f0[True]+12*P**2*mu**2/(Q-1))
    def part(k,cost):
        vec=[d0,sqrt(acc[1]+72*cost**2/(Q-1)**2),sqrt(acc[2]),sqrt(acc[3])]
        return [min(t,u) for t,u in zip(coarse[k][:4],vec)]+[stars[True][k]]
    x=part(0,pre)
    y=[min(p,r) for p,r in zip(x,part(1,post))]
    print('plane input',i,'mass, tail x 2^100',float(m*2**100),float(tail*2**100))
    print('plane input',i,'pre x 2^154',*(float(t*2**154) for t in x))
    print('plane input',i,'post x 2^154',*(float(t*2**154) for t in y),flush=True)
    return ([(x,y)],tail),en[True]

def change(old,en,data,moments,spectrum,g,original):
    print('plane calculation begins',flush=True)
    mass=plane.planes()
    assert mass<F('1.755e-17')
    rows=deepcopy(old[1:])
    zrows=populations()
    one_rows=[one(data,moments,spectrum,g,original,old[0][0][0],i,z) for i,z in enumerate(zrows)]
    tables=cp.exceptions(data[3],g,moments[1])
    last=tables[1][0,1,2,3]
    vec=rows[3][0]
    assert len(vec)==7
    for k in range(2):
        for i,t in enumerate(last[k]):
            vec[6][k][i]=min(vec[6][k][i],24*mass*sqrt(t))
    print('plane three-line mass',float(mass))
    return [x for x,u in one_rows]+rows,[u for x,u in one_rows]+[en[False]]*5


def refine(args,rows,energies):
    data,aux,g,three,tables=args
    original=rows[0][0][0]
    data,pe=base.column.revise(base.six.update(data))
    data,pe=plane.tighten(data,pe)
    spec=base.spectrum.moments(data[1],aux)
    new,en=w.rebuild(data,spec,g,rows,pe,three)
    final,energy=change(new,en,data,pe,spec,g,original)
    return run(final,energy,tables)

def run(rows,energies,tables):
    assert len(rows)==8
    restart=ft.six(rows)
    multi=ft.six(rows[3:])
    print('plane six',float(restart),flush=True)
    assert multi<F('3.838e-9')
    print('plane multi-column six',float(multi))
    main,rem=j.cuts(tables)
    good=el.revise(rem)
    pure=F(0)
    for i,(vec,rare) in enumerate(rows):
        en=energies[i]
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
        d,e,shift=j.coupled(full,leakage,residual,other)
        assert d+e<previous
        t=j.restart_cost(rare,restart,multi)
        assert (shift+e+t)*2**120<F('.003546')<F('.9178')/256
        val=d+e+t
        pure=max(pure,val)
        print('plane group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('plane rejected x 2^120',float(small*2**120))
        print('plane remaining u=1..3 x 2^120',
              *(float(x*2**120*ft.DELTA) for x in leakage))
        print('plane shifted norm, other, ungrouped tail x 2^120',
              *(float(x*2**120) for x in (shift,other,rare*restart)))
        print('plane coupled, remaining, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
    total=pure+PAIRS

    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('plane pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert restart<F('9.725e-10') and multi<F('8.438e-10')
    assert pure*2**120<F('.006964') and total*2**120<F('.007285')
    assert F('.007285')**1000*2**7100<1
    assert F('.007285')*F('3.809')<F('.027749')
    assert 2**957<gap**1000<2**958 and gap<F('1.943')
    print('PASS pure < 0.006964 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.007285 x 2^-120 < 2^-127.100')
    print('PASS sufficient-condition gap in (0.957,0.958) bits')
    return pure,total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    refine(*base.prepare('--full' in sys.argv))
