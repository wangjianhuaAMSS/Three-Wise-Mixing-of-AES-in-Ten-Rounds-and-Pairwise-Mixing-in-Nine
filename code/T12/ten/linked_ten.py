"""Ten independent-key rounds, linked observations and local projections."""
import sys
from functools import lru_cache
from fractions import Fraction as F
from math import log2,comb
import cross_ten as xt
import coupled_column as cc
import linked_bridge as lb
from open_site import ft,lt,pb,PAIRS,FPAIR
from coupled_column import cp,v,st


@lru_cache(None)
def raw(h4):
    Q,B,beta=cp.Q,cp.B,v.beta
    b=Q*B-1
    q0=(1+beta**2*b)**2+(beta*b+4*beta**2)**2*b
    spectrum=q0+(Q*B)**2*(h4-1)
    mass=1-beta**2*b-Q*(3*B**2+8*h4/cp.L)
    assert mass>0
    return cp.A**2*(spectrum-mass**2)/(Q**4*v.D**2*(Q-1))

slope=cp.sqrt(F(656,65536))
mixed=(slope**4+4*v.t2*slope**3+6*st.m3*slope**2+4*st.m4*slope)**2

def improve(flag,t,V,h4,H,b4,cost):
    cost=cp.improve(flag,t,V,h4,H,b4,cost)
    if not t and sorted(flag)==[0,1,2,3]:
        size=v.D*(cp.Q-1)**3
        cost=min(cost,(V*mixed)**2/size+F(size,v.M**2))
    if t==1 and flag.count(0)==2 and 4 not in flag:
        cost=min(cost,raw(h4))
    if t==1 and flag.count(0)==flag.count(4)==0 and max(flag.count(i) for i in (1,2,3))==2:
        d=cp.low_order(V,h4,H,b4)[-1]
        cost=min(cost,d*v.D/(v.Q-1)**2)
    return cost

def rare(data,g,single,moment_fn,peak):
    # The sum of four squared masses is <=289/q^8, hence their
    # arithmetic mean is <=17/(2*q^4).
    m,tail,pre,post=cp.ap.rare(data,g,single,moment_fn,peak,F(17,2*256**4))
    # For these 72 configurations the observed input to the
    # star is joint. All three marginal l1 masses are at most m.
    t=pre**2/cp.A**2
    pair=min(t,3*m**2/(cp.Q-4))
    post=min(post,cp.sqrt(cp.PURE**2*t+(cp.A**2-cp.PURE**2)*pair))
    print('linked rare post/pre',single,float(post/pre))
    return m,tail,pre,min(pre,post)

def axis(level):
    if level>=3:return v.beta
    h=4-level
    a=st.ms.nonzero_moment(1,True)
    b=st.ms.nonzero_moment(2,True)
    def exact(n):
        peak1=cp.sqrt(st.ms.nonzero_moment(n,True)*v.p2)
        # Two mask variables, and n first-layer coefficients. At most
        # one argument vanishes. Any two different forms are independent.
        peak2=v.p2*({2:a,3:cp.sqrt(a*b),4:b}[n]+F(n,8**(n-1)))
        # Retain three out of >=3 active byte masks.
        peak3=F(1,512)+3*v.p2/64+3*st.m3/8+st.m4
        return max(peak1,peak2,peak3)
    return min(v.beta,max(exact(n) for n in range(h,5)))

peaks=tuple(axis(i) for i in range(8))
improve.axis=peaks.__getitem__

def exceptions(rows,tables,d):
    Q,B,P,T0,peak,sqrt=cp.Q,cp.B,cp.P,cp.T0,cp.PEAK,cp.sqrt
    V=max(cp.moments(d)[0].values())
    h=d[4][1]
    b4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    p0=18*(F(1,Q**2)+(P+F(2,Q))*(B-F(1,Q)))
    p1=144*max(P**3,P**2*st.m3,P**2*F(17,256)**4,
                  T0/Q+sqrt((B-F(1,Q))*h))
    severe=max(sqrt(T0*V),sqrt(T0**3*B),peak*P**2)
    assert 30*severe<p1<p0
    tab=tables[1]
    def count(f):return len(f)-max(f.count(i) for i in (1,2,3))
    few=[f for f in tab if count(f)==1 and f!=(0,)]
    two=[f for f in tab if count(f)==2 and f not in ((0,0),(1,2,3))]
    def component(i,k,j):
        def size(a,flags):return sqrt(max(tables[a][f][k][j] for f in flags))
        if i==1:
            return 4*V*size(1,[(0,)])+12*b4*size(1,few)
        def support(flags,p):
            ans=last=F(0)
            for a in (4,3,2,1):
                cap=p if a==4 else min(p,36*comb(4,a)*P**2*st.s.moment(5-a))
                y=max(last,size(a,flags))
                ans+=cap*(y-last)
                last=y
            return ans
        extra=support([(0,0)],6*severe)+24*severe*size(1,[(1,2,3)])
        return support([(0,0,1,1)],p0)+support(two,p1)+extra
    for i in (1,2):
        for k in range(2):
            for j in range(5):
                a=component(i,k,j)
                for vec,rare in rows[4:]:
                    vec[i][k][j]=min(vec[i][k][j],a)
    print('linked exceptional masses',*(float(x) for x in (4*V,12*b4,6*severe,24*severe)))

def build(data,aux,g,three):
    energies={}
    print("linked single-mask peaks",*(float(x) for x in peaks),"mixed",float(mixed))
    tables={}
    rows=cp.calculate(data,aux,g,three,cp.powers,improve,lb.record(energies),rare,tables.update)
    exceptions(rows,tables,data)
    for single,(x,pair) in energies.items():
        print('linked four stars',single,'b2/F3 and charge ratio',
              float(pair/x),float(lb.left(x,pair)/cp.sqrt(x)),flush=True)
    return rows,energies


def run(rows,energies,tables):
    assert len(rows)==6
    restart=ft.six(rows)
    print('linked six',float(restart),flush=True)
    main,rem=lb.cuts(tables)
    pure=F(0)
    for i,(vec,rare) in enumerate(rows):
        en=energies[i==0]
        old=ft.norms(ft.propagate(vec,tables[0],True,pb))
        full=lb.propagate(vec,main,True,en,lt)
        leakage=lb.propagate(vec,rem,False,en,lb)
        residual=lt.loss*old
        d=min(old,ft.norms(full)+residual)
        retained=F(ft.N,2)*sum(ft.norms(y) for x,y in vec)
        e=min(ft.DELTA*ft.rt.o.a.RHO*retained,
              ft.SMALL*ft.rt.o.a.RHO*retained+ft.DELTA*ft.norms(leakage))
        t=rare*restart
        val=d+e+t
        pure=max(pure,val)
        print('linked group',i,'main u=1..4 and local residual x 2^120',
              *(float(x*2**120) for x in full+[residual]))
        print('linked remaining u=1..3 x 2^120',
              *(float(x*2**120*ft.DELTA) for x in leakage))
        print('linked direct, leakage, tail, pure, total x 2^120',
              *(float(x*2**120) for x in (d,e,t,val,val+PAIRS)),flush=True)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319 and PAIRS*2**128==F('.0822')
    gap=pure*2**128/F('.9178')
    print('linked pure and total x 2^120, gap and factor',float(pure*2**120),
          float(total*2**120),log2(gap),float(gap),flush=True)
    assert restart<F('4.546e-9')
    assert pure*2**120<F('.057170') and total*2**120<F('.057491')
    assert F('.057491')**1000*2**4120<1
    assert F('.057491')*F('3.467')<F('.19933')
    assert 2**3995<gap**1000<2**3996
    print('PASS pure < 0.057170 x 2^-120')
    print('PASS full TV (assuming Ren-Yu) < 0.057491 x 2^-120 < 2^-124.120')
    print('PASS sufficient-condition gap in (3.995,3.996) bits')
    return pure,total

def prepare(full):
    xt.lp.certify()
    old,m,g,z=xt.pt.prepare(full)
    xt.pt.run(old,m,g,z)
    xt.lt.run(old,m,g,z)
    cp.ap.distinct_input_lines()
    d=cc.data(m)
    aux=st.ms.bounds(d[1],True,True,cc.energy2())
    assert max(x for x,y in aux)<539
    _,three=v.small_support()
    return *build(d,aux,g,three),z

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    run(*prepare('--full' in sys.argv))

