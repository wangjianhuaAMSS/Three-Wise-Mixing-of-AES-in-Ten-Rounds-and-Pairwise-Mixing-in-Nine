"""Opposite S-box supports, high moments, and conditional column observations.
Requires the finite counts in opposite_bytes.cpp, adjacent_bytes.cpp and
scaled_gram.cpp, and the local norm in local_pure.py.
"""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import adjacent_ten as at
import local_pure as lp
from adjacent_ten import ap,fp,st,v,Q,sqrt
from adjacent_prefix import PT,A,B,P,L,T0,q,fa

PEAK=F(271,q**5)
PURE=lp.PURE
angle=sqrt(F(6,Q))

def peak(a,b):
    h,k=len(a),len(b)
    ell=h+k
    if ell>5:
        t=fa.regular_peak(ell,ell-a.count(0)-b.count(0))
        assert t<=F(80,q**5)
        return t
    assert ell==5 and not any(a+b)
    forward=30 if h==4 else 4**h-1
    return F(13+forward+4**k-1,q**5)

def moments(data):
    table,T,H,W,R=data
    fourth={}
    sixth={}
    for a,t in T.items():
        acc=0
        for b,energy in table[a].items():
            x=peak(a,b)
            assert x<=PEAK<PT
            if len(a)>1:assert x<=F(91,q**5)
            d=energy*x*x
            if len(a+b)==5:d=min(d,ap.short_four(len(a)))
            acc+=d
            j=(a,len(b))
            sixth[j]=sixth.get(j,0)+d*x*x
        fourth[a]=min(acc,t*PEAK**2,H[a])
    old=ap.fourth_moments(data)
    assert all(x<=old[a] for a,x in fourth.items())
    V={(h,b):max(sixth.get((a,b),0) for a in T if len(a)>=h)
        for h in W for b in W}
    return fourth,V

def distinct(three):
    # The exact-two-column event: the two supports coincide in every
    # byte lane. Bound its mass separately for each possible size k.
    slope=F(10,q)
    assert three==max(P**2,PT*F(14,q)**4)
    general=max(P**2,PEAK*F(14,q)**4)
    def per(m,n,h):
        ans=0
        for k in range(max(5-m,h),5):
            cap=peak((0,)*n,(0,)*k) if n+k==5 else F(80,q**5)
            if n+k<5:continue
            # Fix a support of size k in the first output.
            z=4-k
            mass=F(1,64**z)
            if z and k+m==5:
                # Only joint inputs can realize equality in branch number.
                full=fa.short(m)[0]
            else:
                if z:mass=min(mass,v.p2*F(1,64**(z-1)))
                full=comb(4,k)*mass
            a=cap*full*slope**k
            # There are at most (q-1)^k solutions per support.
            c=peak((0,)*m,(0,)*k) if m+k==5 else F(80,q**5)
            ans+=min(a,comb(4,k)*(q-1)**k*cap*c)
        return min(general,ans)
    # For the support increments, a branch with min(m,n)=j has k>=5-j.
    # Use the total branch mass for every eligible increment.
    def group(js):
        r=[0]+[max([0]+[min(per(m,n,1),per(n,m,1)) for m in js
                        for n in range(m,5) if 5-m<=h]) for h in range(1,5)]
        print('three distinct lines x 2^50',*(float(x*2**50) for x in r))
        return r
    return group([1]),group([2]),group([3,4]),general

@lru_cache(None)
def observe(inp,z,g,t,raw,V):
    u=fp.cover(inp,z,g,t,raw,V)
    if len(inp)==4 and z==0 and t==3 and sum(g)+sum(raw)==10:
        # One line in the non-star position. Its direction is i+1.
        axes=[i+1 for i in range(3) if g[i]+raw[i]==4]
        assert len(axes)==1
        n=inp.count(0)
        if any(a and a!=axes[0] for a in inp):
            u=min(u,P**2*V**n*B**(3-n))
        elif n>=2:
            u=min(u,P**2*V**(n-1)*B**(4-n))
    return u

def paired(W,g,V):
    def improve(inp,z,zeros,t,a,raw,before,after,w):
        if inp!=(0,0,0) or z!=2 or t!=2:return before,after
        assert zeros==(2,2,2) and a==2 and raw==(2,2,2)
        h=next(i for i in W if W[i]==w)
        before=min(before,A**4*sum(V[h,b] for b in W))
        def schur(b):
            x=PURE**2*W[b]+A**2*3*B/(Q-4)
            if b==1:x=min(x,g*W[b])
            return x
        post=sum(sqrt(V[h,b]*schur(b)) for b in W)**2
        return before,min(before,after,post)
    return improve

def discount(energy,point,axis):
    # Average over the four columns using the chord of the exponential.
    bad=3*(point+axis)/(1-angle)
    return PURE**8*energy+(A**8-PURE**8)*min(energy,bad)

def exceptions(W,g,V):
    tables=fp.exceptions(W,observe,paired(W,g,V),PEAK)
    for h,tab in tables.items():
        for f,(x,y) in tab.items():
            n=f.count(0)
            if n==0:continue
            raw=W[h]**n*B**(len(f)-n)
            axis=raw*B/(Q*W[h])
            point=raw*P*PEAK/W[h]
            if len(set(f)-{0})>=2:point=min(point,raw*P**2/B)
            y[4]=min(y[4],discount(raw,point,axis))
    return tables

def calculate(data,aux,g,three,powers=ap.powers,improve_fn=None,record=None,rare_bound=ap.rare,exception_hook=None):
    if improve_fn is None:improve_fn=improve
    _,T,H,W,R=data
    fourth,V=moments(data)
    def moment_fn(_):return fourth
    def estimate(data,g):
        nonlocal F3
        F2,F3=ap.estimates(data,g,moment_fn,powers)
        return F2,F3
    def rare(data,g,s):return rare_bound(data,g,s,moment_fn,PEAK)
    F3={}
    def collect(w):
        t=exceptions(w,g,V)
        if exception_hook is not None:exception_hook(t)
        return t
    rows=fp.prefix(data,aux,g,distinct(three),estimate,True,collect,improve_fn)
    zrev=at.revised(rows,data,g,rare)
    points=powers(data,g,{a:t*H[a] for a,t in T.items()},ap.two_bytes())
    for single in (True,False):
        z=st.zeros(single,True)
        h4={h:max(a[0] for a in (aux[:5] if h==4 else [aux[8-h]])) for h in W}
        def mean(weight):
            return sum(comb(4,i)*z[i]*W[4-i]*weight[4-i] for i in range(4))
        same=(Q*B*mean({h:1 for h in W}))**2/L**2
        different=mean({h:sqrt(x) for h,x in h4.items()})**2/L**2
        d=two_axes(F3[single],points[single],same,different)
        if record is not None:record(single,F3[single],points[single],same,different)
        print('four stars',single,'point, same, distinct and norm ratio',
              *(float(x/F3[single]) for x in (points[single],same,different)),
              float(sqrt(d/F3[single])/A**4))
        for i,(vec,tail) in enumerate(zrev):
            if (i==0)==single:
                x,y=vec[0]
                assert y[4]**2>=A**8*F3[single]
                y[4]=sqrt(y[4]**2-A**8*F3[single]+d)
    return zrev


def marked():
    return F(289,q**8)

def powers(data,g,weight,two):
    d=v.t2
    off=fa.off
    z=list(two)
    # n=1, exactly one or two lines among four output positions.
    schur1=v.p2*(d**3+off*ap.R2)
    schur2=v.p2**2*(d**2+(q-2)*off**2)
    x=ap.U2*ap.V2*ap.R2**2
    x+=8*schur1*sqrt(ap.US*ap.V2*v.p2**2)
    x+=12*schur2*ap.UP**2*ap.V2
    z[1]=min(x,z[1])
    return ap.powers(data,g,weight,z,short_mass=marked,pure=PURE)

def tighten(data):
    table0,T0c,H0,W0,R0=data
    table={a:t.copy() for a,t in table0.items()}
    s0,s1=ap.distinct_input_lines()
    d,p=v.t2,v.p2
    off=fa.off
    for a,row in table.items():
        h=len(a)
        if a==(0,0,0,0):
            row[0,]=min(row[0,],d*marked())
        if h!=2:continue
        n=a.count(0)
        for b,t in row.items():
            if len(b)<4:continue
            lines=4-b.count(0)
            if n==0:
                assert lines<=1
                if lines:val=4*v.m4*s1
                else:val=p*p*s0
            elif lines==0:
                val=d**4*d**n*p**(2-n)+4*d*off**3*d+off**4
            elif n==1 and lines==1:
                val=4*p*(d**3+off*ap.R2)*sqrt(F(760,q**4)*v.m4)
            elif n==1 and lines==2:
                val=12*p**2*(d**2+(q-2)*off**2)*sqrt(F(508,q**4)*v.m4)
            else:continue
            row[b]=min(t,val)
    T={a:min(T0c[a],sum(row.values())) for a,row in table.items()}
    H={a:min(H0[a],P*PEAK*t) for a,t in T.items()}
    def env(values):
        return {h:max(x for a,x in values.items() if len(a)>=h) for h in W0}
    W,R=env(T),env(H)
    print('tighter energy x 2^40',*(float(W[h]*2**40) for h in range(1,5)))
    return table,T,H,W,R


@lru_cache(None)
def low_order(V,h4,H,b4):
    # Coarse types with two equations. Subtract the ideal mass.
    w=v.D**2*(Q-1)**2
    a=Q*B-1
    assert a>0
    error=(a**2+4*v.beta*a)/L+2*b4+6*V*B
    equal=(error+abs(F(w,v.M)-F(1,L)))**2/w
    mixed=(sqrt(F(656,65536))+F(1,64))**8
    assert mixed>B
    def distinct(size,missing):
        e=(h4-1)/L+missing+abs(F(size,v.M)-F(1,L))
        return e**2/size
    different=distinct(w,8*V*mixed)
    origin=distinct(v.D**3,9*V*B)
    # One raw column with one origin, one line and one unrestricted.
    # Split before the nested square roots for accurate rounding.
    u=sqrt(sqrt(P**2*B**3))*sqrt(sqrt(H*V**2))**3
    one=A**2*u/((Q-1)*v.D)
    return equal,different,origin,one

def improve(flag,t,V,h4,H,b4,cost):
    if t>1:return cost
    n=flag.count(0)
    z=flag.count(4)
    if (t,n,z) not in ((0,2,0),(0,3,1),(1,1,1)):return cost
    a,b,c,d=low_order(V,h4,H,b4)
    if t:return min(cost,d)
    if z:return min(cost,c)
    return min(cost,a if any(flag.count(i)==2 for i in (1,2,3)) else b)


def two_axes(energy,point,same,different):
    # The non-pure projection consists of the single-difference
    # frequency axes and their orthogonal complement on the star.
    residual=(sqrt(3*point)+angle*sqrt(energy))**2/(1-F(6,Q))
    pair=min(energy,2*residual+3*same+6*different)
    c=(PURE/A)**6
    for j in range(5):
        assert (PURE/A)**(8-2*j)<=c+(1-c)*F(comb(j,2),6)
    return A**8*(c*energy+(1-c)*pair)

