"""Improved first four rounds for independent-round-key AES."""
from fractions import Fraction as F
from itertools import permutations
from functools import lru_cache
from math import comb
import support_ten as st
import affine_cover as ac
import fiber_atoms as fa
from support_ten import A,B,P,PT,T0,v,s,sqrt,L,N

@lru_cache(None)
def affine(a,z,g,p,V):
    table=ac.dimensions()
    b=ac.out(z,g)
    best=F(1)
    for order in permutations(i for i,n in enumerate(a) if n):
        left=list(a)
        c=F(1)
        for i in order:
            free=[]
            for _ in range(a[i]):
                d=table[tuple(left),b]
                pair=any(u>=sum(left)-left[j] for j,u in enumerate(g,1))
                left[i]-=1
                e=table[tuple(left),b]
                inc=min(1 if i else 2,(1 if d is None else d)-(e or 0))
                assert inc>=0
                if inc:free.append(0 if not i and pair else 1)
            peak=P if i else PT
            energy=B if i else V
            def score(k,n):
                if k==0:return F(1) if n==0 else 10**100
                def value(j):
                    mass=F(1) if free[k-1] else P
                    if j==1:return mass
                    return min(energy,mass*peak)*peak**(j-2)
                return min(value(j)*score(k-1,n-j) for j in range(1,n-k+2))
            c*=score(len(free),a[i]*p) if free else peak**(a[i]*p)
        best=min(best,c)
    return best

@lru_cache(None)
def cover(inp,z,g,t,raw,V):
    a=tuple(inp.count(i) for i in range(4))
    table=ac.dimensions()
    if table[a,ac.out(z,g)]==0:return F(0)
    y=tuple(i+j for i,j in zip(g,raw))
    if table[a,ac.out(z+t,y)]==0:return affine(a,z,g,2,V)
    return affine(a,z,g,1,V)*affine(a,z+t,y,1,V)

def exceptions(W,observation=cover,paired=None,peak=PT):
    tables={h:s.conditioned(A,B,x,peak,out_bt=T0,split=True,zero_peak=True,
                 observation=observation,paired=paired) for h,x in W.items()}
    for h,tab in tables.items():
        for f,(pre,post) in tab.items():
            joint=f.count(0)
            cost=A**8*W[h]**joint*B**(len(f)-joint)
            pre[4]=min(pre[4],cost)
            post[4]=min(post[4],cost)
            pre[0]-=F(1,v.M)
            post[0]-=F(1,v.M)
            assert pre[0]==post[0]>=0
    return tables

def power(table,T,weight,g):
    # 'weight' is the square of the multiplier applied to the Z_i mass.
    W={h:max(x for a,x in weight.items() if len(a)>=h) for h in range(1,5)}
    ans={}
    for single in (True,False):
        z=st.zeros(single,True)
        mean=sum(comb(4,i)*z[i]*sqrt(W[4-i]) for i in range(3))
        if single:
            low=4*z[3]**2*(F(1,255*254)+v.BYTE**2*v.t2)
            high=max(sum(x*weight[a] for a,x in row.items() if len(a)>1)
                  for f,row in table.items() if f!=(0,0,0))
        else:
            energy=F(539,L)
            assert B**2<=energy
            low=4*z[3]**2/(255*254)+v.BYTE**2*energy
            high=energy*W[2]
        ans[single]=(sqrt(g*low*W[1])+sqrt(mean**2/v.D+A**2*high))**2
        if single:
            _,energy=st.short_support()
            mass=fa.short(3)[0]
            rest=sqrt(mean**2/v.D+A**2*W[3]*T[0,0,0])
            ans[single]=max(ans[single],(rest+mass*sqrt(W[2]*energy))**2)
    return ans

def prefix(data,moments,g,three,estimates=None,rare_joint=False,exception_fn=exceptions,improve=None):
    table,T,H,W,R=data
    if estimates is None:
        F2=power(table,T,{a:H[a]*x/(P*PT) for a,x in T.items()},g)
        F3=power(table,T,{a:x**3 for a,x in T.items()},g)
    else:F2,F3=estimates(data,g)
    one,two=st.special_events(W)
    tables=exception_fn(W)
    slope=(sqrt(F(656,65536))+F(1,64))**8
    assert max(B**2,B*slope)<F(539,L)
    multi=sqrt(T0*539/L)
    assert P**2<multi
    small=max(P**2,P*F(14,256)**4)
    rows=[]
    th=three if isinstance(three,tuple) else (three,)*4
    for single in (True,False):
        print('single',single,'weighted fiber (normalized) x 2^160 and fourth x 2^200',
              float(F2[single]*2**160),float(F3[single]*2**200))
        main=st.body(W,F2[single],F3[single],moments,single,True,R,centered=estimates is not None,improve=improve)
        rare=st.rare_bounds(W,single,True)
        def add(*args,enhanced=False):
            extra=st.exceptions(tables,*args,refined=True,enhanced=enhanced,fiber=R[1],rare_joint=rare_joint) if args else []
            rows.append(([(main,main)]+extra,rare))
        if single:
            add()
        else:
            # Split by the smaller of the two initial active byte counts.
            # Keep the estimates for each class separate to the very end.
            add([0,0,0,0,one[4]],[0,0,0,0,F(23,65536)**4],th[0],36,True)
            add([0,0,0,W[2],W[2]],[0,0,0,W[2],W[2]],th[1],36,True)
            low=[0,W[4],W[3],W[3],W[3]]
            add(low,low,th[2],36,True)
            add([multi]*5,[multi]*5,min(th[3],multi),36,False,enhanced=True)
            add([0]*5,[small]*5,0,12,False)
    return rows

def build():
    data=fa.data()
    _,three=v.small_support()
    moments=st.ms.bounds(data[1],True)
    assert max(y for y,z in moments)<539
    return prefix(data,moments,v.gram(),three)
