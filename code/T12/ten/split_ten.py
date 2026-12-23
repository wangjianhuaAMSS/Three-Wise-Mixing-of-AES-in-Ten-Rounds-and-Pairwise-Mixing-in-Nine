"""Ten-round candidate certificate with a shared coarse position.
Run with assertions enabled. --full also verifies inherited tables.
"""
from fractions import Fraction as F
from math import comb,log2
import sys
import fiber_prefix as fp
import repeated_ten as rt
import split_bridge as sb
from repeated_ten import A,N,DELTA,SMALL,FPAIR,PAIRS,norms,sqrt,v,st
from support_ten import P,PT,T0
Q=v.Q


def moments(W,single):
    z=st.zeros(single,True)
    def bound(power,prob):
        return sum(comb(4,i)*prob[i]*W[4-i]**power for i in range(4))
    m=bound(2,z)
    # The additional 24 exact patterns have three line variables,
    # with three independent kernels. Bound the fourth input by PT.
    moment3=sum(comb(4,i)*z[i]*W[4-i]*sqrt(W[4-i]) for i in range(4))
    return m,60*P**2*bound(1,z)+24*min(m,PT*moment3)


def revise(rows,W):
    result=[]
    both=[moments(W,single) for single in (True,False)]
    for i,(vec,rare) in enumerate(rows):
        m,tail=both[int(i>0)]
        x,y=map(list,vec[0])
        assert x==y
        cnt=126
        # Add missing coarse atoms. Their ideal squared lengths were
        # already included. The discarded cross term is nonpositive.
        x[0]=y[0]=sqrt(x[0]**2+cnt*m**2/((Q-1)**2*(Q-2)**2))
        x[1]=sqrt(x[1]**2+72*A**2*m**2/(Q-1)**2)
        y[1]=sqrt(y[1]**2+72*T0*m**2/(Q-1)**2)
        tail+=(132-cnt)*m
        assert tail<=rare
        result.append(([(x,y)]+vec[1:],tail))
    return result


def together(y,u,main,bridge=sb):
    # y contains the five norms immediately after D3.
    # Average over the 4-s eligible coarse sites for each s<4.
    h=2*sqrt(sum(y[s]**2/(4-s) for s in range(4)))
    if main:
        if u==1:return h*bridge.one(0)
        if u==2:
            # The term that does not need a left flag also permits h,
            # since h >= norm of the direct sum.
            return h*bridge.two(0)
        if u==3:return h*bridge.main_three(0)
    else:
        if u in (1,2):return h*bridge.remainder(0,u)
    return None


def propagate(lengths,tables,main,bridge=sb):
    pre,post,End=tables
    def cost(u,x,y):
        eu=norms([End[u,t] for t in range(5)])
        def part(s,t):return min(pre[s,t,u]*x[s],post[s,t,u]*y[s])
        paths=[sum(part(s,t) for t in range(5)) for s in range(5)]
        normal=min(sum(paths[s] for s in range(5) if mask>>s&1)
                   +eu*norms([y[s] for s in range(5) if not mask>>s&1])
                   for mask in range(32))
        joint=together(y,u,main,bridge)
        if joint is None:return normal
        return min(normal,paths[4]+joint+
                   sum(part(s,t) for s in range(4) for t in range(4)))
    return [F(N,2)*sum(cost(u,x,y) for x,y in lengths)
            for u in range(1,5 if main else 4)]


def six(rows):
    return max(F(N,2)*sum(norms(y) for x,y in vec)+rare*(1+FPAIR)
               for vec,rare in rows)


def components(row,tables,restart,bridge=sb):
    vec,rare=row
    full=propagate(vec,tables[0],True,bridge)
    rem=propagate(vec,tables[1],False,bridge)
    retained=F(N,2)*sum(norms(y) for x,y in vec)
    direct=norms(full)
    leakage=min(DELTA*rt.o.a.RHO*retained,
                SMALL*rt.o.a.RHO*retained+DELTA*norms(rem))
    tail=rare*restart
    return direct+leakage+tail,direct,leakage,tail,full,rem


def run(rows,W,tables):
    restart=six(rows)
    assert restart<F('8.900e-8')
    print('six from unmodified first six rounds',float(restart))
    pure=F(0)
    assert len(rows)==6
    for i,row in enumerate(revise(rows,W)):
        val,d,e,t,full,rem=components(row,tables,restart)
        print('group',i,'rare mass',float(row[1]))
        print('main u=1..4 x 2^116',*(float(z*2**116) for z in full))
        print('residual u=1..3 x 2^116',*(float(z*DELTA*2**116) for z in rem))
        print('direct, leakage, tail, pure, total x 2^116',
              *(float(z*2**116) for z in (d,e,t,val,val+PAIRS)),flush=True)
        pure=max(pure,val)
    total=pure+PAIRS
    assert (FPAIR/PAIRS)**100<2**13319
    gap=pure*2**128/F('.9178')
    print('pure, total x 2^116',float(pure*2**116),float(total*2**116))
    print('gap',log2(gap),'ratio to previous cap',float(F('.88631')/2**114/total))
    assert pure*2**117<F('.69450')
    assert total*2**117<F('.69454')
    assert total*2**114*F('10.208')<F('.88631')
    assert 2**10597<gap**1000<2**10598
    print('PASS pure < 0.69450 x 2^-117')
    print('PASS full TV (assuming Ren-Yu) < 0.69454 x 2^-117')
    print('PASS gap in (10.597,10.598) bits')
    return pure,total


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    rt.extra_condition()
    if '--full' in sys.argv:
        from axis_atoms import certify
        certify(tighter=True)
        rt.o.confirm()
        rt.st.d.byte_checks()
    rt.ra.certify()
    sb.verify_dense()
    data=fp.fa.data()
    _,three=v.small_support()
    aux=st.ms.bounds(data[1],True)
    assert max(x for x,y in aux)<539
    run(fp.prefix(data,aux,v.gram(),three),data[3],sb.tables())

