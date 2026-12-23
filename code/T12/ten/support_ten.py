"""Combining Walsh support, scaled overlaps and a split middle layer.
Run the two C++ certificates first. The --full switch also checks the
previous comparison table, nondegenerate atom bounds and byte moments.
"""
from fractions import Fraction as F
from itertools import product, permutations, combinations
from functools import lru_cache
from math import comb
import sys
import mask_support as ms
import support_bridge as sb
import bridge_ops as o
import column_overlap as v
from column_overlap import sqrt,T0,A,B,PT,P,L,N,d,s,p2,m3,m4,onezero,beta
from bridge_ten import norms

def zeros(single,refined=False):
    # Probability of specifying j full zero positions in one column of Z.
    # For refined=True use averages across position sets in symmetric
    # sums for j=1,2. The bound for a triple is valid at each placement.
    if single:
        z1,z2,z3=onezero,m3,F(508,256**4)
        if refined:
            from repeated_atoms import heavy
            z3=heavy()
            joint3=sqrt(F(8891,2048*65536)*v.t2)
            z1=max(F(268+3*36,4*65536),p2/64,joint3)
            h3=short_support()[0]/6
            line=m3/64
            joint=(joint3+3*F(316,256**3))/256
            z2=max(h3,line,joint)
            assert z1<onezero/3 and z2<m3/9 and z3<=F(66,256**4)
        return [1,z1,z2,z3]
    return [1]+[max(s.moment(j+1)**2,F(x,65536**j))
                for j,x in enumerate((9,400,107300),1)]

def rare_bounds(W,single,refined=False):
    z=zeros(single,refined)
    def moment(p):
        return sum(comb(4,i)*z[i]*W[4-i]**p for i in range(4))
    assert d.old.rare_mass()==12*d.old.B*P**2+156*d.old.T**2
    m=156*moment(2)+60*P**2*moment(1)
    print('rare mass',float(m))
    return m

@lru_cache(None)
def short_support():
    # Initial pattern (0,0,0); two zero bytes after the mixing matrix.
    # Cofactors parametrize the kernel of the two selected rows.
    f=o.c
    def mul(x,y):return f.mt[x][y]
    def m(i,j):return (2,3,1,1)[(j-i)%4]
    def det(i,j,a,b):
        return mul(m(i,a),m(j,b))^mul(m(i,b),m(j,a))
    costs=[]
    for J in combinations(range(4),3):
        c=0
        for i,j in combinations(range(4),2):
            u=[det(i,j,a,b) for a,b in combinations(J,2)]
            assert min(u)>0
            ratios={mul(a,f.inv[b]) for a,b in permutations(u,2)}
            top=min([316]+[x+48 for r,x in [(2,36),(3,36),(140,36),(7,13)]
                           if r in ratios])
            c+=top
        costs.append(c)
    mass=F(max(costs),256**3)
    # The second and third S layers have a byte permutation and
    # invertible scaling between them. The following S is unaltered.
    bt=F(1,255*254)+v.BYTE**2*v.t2
    observed=s.conditioned(v.BYTE,p2,bt,v.t2,Q=256,peak=p2,out_bt=v.t2)
    print('three active to two, multiplicity sums and collapsed column energy',
          costs,float(observed[0,0]))
    assert max(costs)==644 and observed[0,0]<F('8.001e-16')
    return mass,observed[0,0]

def power(T,W,g,j,refined=False):
    # Compute the two initial cases separately. "low" denotes one
    # active byte at the second two-round layer, "high" at least two.
    upper=s.conditioned(v.BYTE,p2,v.t2,F(1,64),Q=256,peak=F(1,64),
            fiber_energy=F(760,256**4),affine=True,
            output_weight={a:x**j if len(a)>1 else F(0) for a,x in T.items()})
    ans={}
    for single in (True,False):
        z=zeros(single,refined)
        def pw(x):return x if j==2 else sqrt(x**3)
        mean=sum(comb(4,i)*z[i]*pw(W[4-i]) for i in range(3))
        if single:
            low=4*z[3]**2*(F(1,255*254)+v.BYTE**2*v.t2)
            high=max(x for a,x in upper.items() if a!=(0,0,0))
        else:
            energy=F(539,L)
            assert B**2<=energy
            low=4*z[3]**2/(255*254)+v.BYTE**2*energy
            high=energy*W[2]**j
        ans[single]=(sqrt(g*low*T0**j)+sqrt(mean**2/v.D+A**2*high))**2
        if single:
            mass,energy=short_support()
            # No one-byte output for this initial pattern.
            rest=sqrt(mean**2/v.D+A**2*W[3]**j*T[0,0,0])
            ans[single]=max(ans[single],(rest+mass*pw(W[2])*sqrt(energy))**2)
        print('weighted',j,'single',single,'scaled by 2^'+str(80+40*j),
              float(ans[single]*2**(80+40*j)))
    return ans

def body(W,F2,F3,moments,single,refined=False,fibers=None,centered=False,improve=None):
    z=zeros(single,refined)
    n=1 if single else 4
    cat=[]
    for k in range(5):
        prob=F(1) if not k else 12*n*(p2+p2**2)/k
        if k==4:prob+=n*z[1]
        cat.append((W[4],*moments[k],prob))
    for h in (3,2,1):
        cat.append((W[h],*moments[8-h],n*comb(4,h)*z[4-h]))

    vec=[F(0)]*5
    last=[F(0)]*5
    Q=v.Q
    one=F(0)
    previous=F(0)
    c=1-L*(1-12*B)**2/v.D
    assert c>=0
    b4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    h4=c8=V=F(0)
    for level,(V1,h41,c81,prob) in enumerate(cat):
        V,h4,c8=max(V,V1),max(h4,h41),max(c8,c81)
        if fibers is not None:
            # The four different raw observations have the same
            # bound. Average the four columns before paying a union.
            if centered:
                # Compare the full observation with the contribution of
                # at most nine excluded events. H4 <= 539 for every level.
                error=(1+F('.084')*(Q*B-1))**3+(Q*B)**2*(539-1)
                assert h4<=539
                new=sqrt(c8)+9*sqrt(error)/Q
            else:new=sqrt(c8+c)
            one+=(prob if not level else prob/n)*(new-previous)
            previous=new
        sums=[F(0)]*5
        for flag in product(range(6),repeat=4):
            t=flag.count(5)
            beta_here=improve.axis(level) if hasattr(improve,"axis") else beta
            cost=d.cost(flag,V,c8,h4,beta_here)
            if fibers is not None:
                if t==1 and flag.count(0)==3:cost=F(0)
                if t==1 and flag.count(0)==2 and flag.count(4)==0:
                    assert F('.084')**3>=beta**2
                    spectrum=(1+F('.084')*(Q*B-1))**3+(Q*B)**2*(h4-1)
                    mass=1-beta**2*(Q*B-1)-Q*(3*B**2+8*h4/L)
                    assert mass>0
                    cost=min(cost,A**2*(spectrum-mass**2)/(Q**4*v.D**2*(Q-1)))
                if t==2 and flag.count(0)==2:
                    cost=min(cost,A**4*(h4**2-(1-12*B)**2)/(Q**4*v.D**2))
                    if centered:
                        spec=1+(h4-1)**2+4*sqrt((h4-1)*c8)
                        cost=min(cost,A**4*(spec-(1-12*B)**2)/(Q**4*v.D**2))
                if centered and t==3 and flag.count(0)==1:
                    spec=1+4*L*V*h4+(L*V)**2*(h4-1)
                    cost=min(cost,A**6*spec/(L**3*v.D))
                if t==2 and flag.count(4)==1 and flag.count(0)==0:
                    cost=min(cost,A**4*fibers[min(4,8-level)]**2/(Q-1))
            if t==flag.count(0)==1 and any(flag.count(i)==2 for i in (1,2,3)):
                cost=min(cost,A**2*(P*B)**2*V/(v.D*(Q-1)**2))
            if improve:
                cost=improve(flag,t,V,h4,fibers[min(4,8-level)],b4,cost)
            sums[t]+=cost
        # Two nonnegative observation bounds for the three equal
        # lines. All other star observations already allow these events.
        sums[0]+=12*b4**2/((Q-1)**3*v.D)
        sums[1]+=12*A**2*b4*P**3*PT/(Q-1)**3
        for j,x in enumerate(sums):
            val=max(last[j],sqrt(x))
            vec[j]+=prob*(val-last[j])
            last[j]=val
    if fibers is not None:
        # Apply AM-GM to sqrt(C8_i+c), where c is the cost of
        # subtracting the uniform component on the dense class.
        vec[1]=sqrt(vec[1]**2+4*A**2*one**2/(L*v.D**3))
    vec[3]=sqrt(vec[3]**2+12*A**6*P*PT*F2)
    vec[4]=sqrt(vec[4]**2+A**8*F3)
    return vec

def exceptions(tables,single,two,three,count,exact,refined=False,enhanced=False,fiber=None,rare_joint=False):
    out=[]
    for j in (() if exact else (1,2)):
        flags=[f for f in tables[1] if len(f)-max(f.count(i) for i in (1,2,3))==j]
        p=3*comb(4,j)*B*P**(3-j)
        def component(k,z):
            maximum=sqrt(max(tables[1][f][k][z] for f in flags))
            if not refined or j==1:return p*maximum
            # Two same-direction zeros, with or without an extra equation.
            assert P**3<=P*T0 and P**2*F(17,256)**4<=P*T0
            normal=sqrt(tables[1][0,0,1,1][k][z])
            extra=144*P*T0
            if fiber is not None:
                Q=v.Q
                extra=144*max(P**3,P**2*m3,P**2*F(17,256)**4,
                              T0/Q+sqrt((B-F(1,Q))*fiber))
                reduced=18*(F(1,Q**2)+(P+F(2,Q))*(B-F(1,Q)))
                assert extra<144*P*T0<reduced<p
                bound=(reduced-extra)*normal+extra*maximum
                def by_support(group,base):
                    prev=val=F(0)
                    for h in (4,3,2,1):
                        y=max(prev,sqrt(max(tables[h][f][k][z] for f in group)))
                        r=base if h==4 else min(base,36*comb(4,h)*P**2*s.moment(5-h))
                        val+=r*(y-prev)
                        prev=y
                    return val
                base=by_support([(0,0,1,1)],reduced)
                bound=min(bound,base+by_support(flags,extra))
                if rare_joint:
                    # Every direction has two zeros. Three joint
                    # initial columns or four columns, at most one
                    # occurrence of each line.
                    severe={(0,0),(1,2,3)}
                    weight=30*max(sqrt(T0*fiber),sqrt(T0**3*B),PT*P**2)
                    groups=[f for f in flags if f not in severe]
                    assert weight<extra
                    bound=min(bound,base+by_support(groups,extra)+
                              by_support(severe,weight))
                return bound
            assert extra<p
            return (p-extra)*normal+extra*maximum
        out.append([[component(k,z) for z in range(5)] for k in range(2)])
    for n,mass,cols,flag in [
            (12,[B]*5,3,(0,0,0,1)), (4,single,3,(0,0,0)),
            (count,two,2,(0,0,1,2)),(24,three if isinstance(three,list) else [three]*5,1,(0,1,2,3))]:
        ans=[]
        for k in range(2):
            row=[]
            for j in range(5):
                prev=val=F(0)
                for h in (4,3,2,1):
                    y=max(prev,sqrt(tables[h][flag][k][j]))
                    p=mass[h] if h==4 else min(mass[h],cols*comb(4,h)*P*s.moment(5-h))
                    if enhanced and not exact and h<4 and cols in (2,3) and len(flag)-flag.count(0)!=1:
                        p=min(p,cols*comb(4,h)*T0*s.moment(5-h))
                    val+=p*(y-prev)
                    prev=y
                row.append(n*val)
            ans.append(row)
        out.append(ans)
    return out


def special_events(W):
    for a,b in permutations(range(4),2):
        for i in range(4):
            assert sum(s.coeff(k,i,a)==s.coeff(k,i,b) for k in range(4))<=2
    h1=max(F(36,65536)**4,F(36,65536)**2*v.t2*(5+263*v.t2)/65536)

    one={}
    two={}
    for h in range(1,5):
        bound=W[max(2,5-h)]
        one[h]=max(bound,h1 if h==4 else 0)
        two[h]=max(bound,F(23,65536)**4 if h==4 else 0)
        print('exception scaled by 2^40, h <=',h,float(one[h]*2**40),float(two[h]*2**40))
        assert one[h]<T0 and two[h]<T0
    return one,two

def prefix(T,W,moments,g,three,refined=False):
    F2=power(T,W,g,2,refined)
    F3=power(T,W,g,3,refined)
    one,two=special_events(W)
    tables={h:s.conditioned(A,B,x,PT,out_bt=T0,split=True,zero_peak=True)
            for h,x in W.items()}
    # If at least two initially distinct columns have another active
    # column, both the all-zero and the two-line case are smaller.
    slope=(sqrt(F(656,65536))+F(1,64))**8
    assert max(B**2,B*slope)<F(539,L)
    multi=sqrt(T0*539/L)
    assert P**2<multi
    small=max(P**2,P*F(14,256)**4)
    rows=[]
    for single in (True,False):
        main=body(W,F2[single],F3[single],moments,single,refined)
        rare=rare_bounds(W,single,refined)
        def add(*args):
            extra=exceptions(tables,*args,refined=refined) if args else []
            rows.append(([(main,main)]+extra,rare))
        if single:
            add()
        else:
            add(one,two,three,36,True)
            add([multi]*5,[multi]*5,min(three,multi),36,False)
            add([0]*5,[small]*5,0,12,False)
    return rows

def run(rows,tables):
    factor=F(3*(N-2),N-4)
    six=max(F(N,2)*sum(norms(y) for x,y in vec)+rare*(1+factor) for vec,rare in rows)
    print('uniform six rounds',float(six))
    values=[]
    for i,(vec,rare) in enumerate(rows):
        print('initial group',i)
        values.append(final(vec,rare,six,*tables))
    total=max(values)
    pure=total-F('.0822')/2**128
    assert six<F('.000003323')
    assert total*2**105<F('.90544')
    assert 2**2298<(pure*2**128/F('.9178'))**100<2**2299
    assert F('.837')*2**7>118*(total*2**105)
    print('PASS pure x 2^105 < 0.90544 (display)',float(pure*2**105))
    print('PASS full TV x 2^105 < 0.90544 conditional on Ren-Yu (display)',float(total*2**105))
    print('PASS gap to sufficient pure bound between 22.98 and 22.99 bits')
    return total


def final(lengths,rare,six,pre,post,End):
    def report(tag,vec):
        print(tag,'x 2^127',*(float(x*2**127) for x in vec))
    report('body',lengths[0][0])
    for i,(before,after) in enumerate(lengths[1:]):
        report('exception '+str(i)+' pre',before)
        report('exception '+str(i)+' post',after)
    def cost(before,after):
        ans=[]
        for u in range(1,5):
            eu=norms([End[u,t] for t in range(5)])
            paths=[sum(min(pre[i,t,u]*before[i],post[i,t,u]*after[i])
                       for t in range(5)) for i in range(5)]
            ans.append(min(
              sum(paths[i] for i in range(5) if mask>>i&1)
              +eu*norms([after[i] for i in range(5) if not mask>>i&1])
              for mask in range(32)))
        return ans
    terms=[cost(*x) for x in lengths]
    # Only remove global pair frequencies, after the L split.
    delta=2*sqrt(F(12,v.Q))
    units=[sum(row[j] for row in terms)*F(N,2) for j in range(4)]
    direct=norms(units)
    retained=F(N,2)*sum(norms(y) for x,y in lengths)
    factor=F(3*(N-2),N-4)
    assert retained+rare*(1+factor)<=six
    leakage=delta*o.a.RHO*retained
    tail=rare*six
    pure=direct+leakage+tail
    paircap=F('.0822')/2**128
    assert (factor/paircap)**100<2**13319
    total=pure+paircap
    print('terms x 2^105')
    for row in terms:print(*(float(x*2**232) for x in row))
    print('projected, leakage, tail, total x 2^105',
          *(float(x*2**105) for x in (direct,leakage,tail,total)),flush=True)
    return total

def build():
    T={a:min(w,T0) for a,w in s.conditioned(v.BYTE,p2,v.t2,F(1,64),
              Q=256,peak=F(1,64),fiber_energy=F(760,256**4),affine=True).items()}
    W={h:max(w for a,w in T.items() if len(a)>=h) for h in range(1,5)}
    _,three=v.small_support()
    moments=ms.bounds(T)
    for h in range(1,5):
        print('max T x 2^40 for h >=',h,float(W[h]*2**40))
    assert max(y for y,z in moments)<539
    assert moments[0][0]<F('1.787') and moments[0][1]<F('.00001413')
    for h,cap in enumerate(('1.0875','.07619','.003756','.00024153'),1):
        assert W[h]*2**40<=F(cap)
    return T,W,moments,v.gram(),three

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    if '--full' in sys.argv:
        from axis_atoms import certify
        certify(tighter=True)
        o.confirm()
        d.byte_checks()
    run(prefix(*build()),sb.tables())
