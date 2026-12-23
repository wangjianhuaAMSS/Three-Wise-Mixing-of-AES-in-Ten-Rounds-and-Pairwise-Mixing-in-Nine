"""APAP f4: one-step and combined two-step bounds. All arrays use raw lengths."""
from high import types,multiplicity
from basic import *
from multiple import terminal2,Mhigh,allnorm

@lru_cache(None)
def step_terms(i,t,j,v):
    """Tuples of mean choices, dimension, orientation and common coefficient."""
    assert i+j>0 and j<=2
    n=i+j
    m=t-i+v-j
    pos=multiplicity[i,t]*multiplicity[j,v]
    terms=[]
    for a,b in product(range(t-i+1),range(v-j+1)):
        d=n+a+b-4
        if not 0<d<n:continue
        s=min(d,n-d)
        f=int(2*d>n)
        mult=comb(t-i,a)*comb(v-j,b)
        scale=2**41*up(pos*sigma**m)*mult*F(rootq)**(n-4-min(i,j,s)-m+a+b)
        terms.append(((a,b,s,f),scale))
    return tuple(terms)

@lru_cache(None)
def step(index,i,t,j,v):
    # Input length in the three slots: r=1 physical, r=1 dual, unrestricted.
    assert j<=2
    pos=multiplicity[i,t]*multiplicity[j,v]
    out=[F(0)]*3
    if not i+j:
        a=t+v
        cnt=sum((-1)**h*comb(a,h)*q**max(0,a-h-4) for h in range(a+1))
        assert cnt>=0
        out[2]=2**41*up(F(pos,Q**a))*abs(cnt-F(Q**a,q**4-1))
        return tuple(out)
    for (_,_,s,f),scale in step_terms(i,t,j,v):
        I=min(s,i)
        nu0=E.nu(index)/rootq
        bound=nu0**I*ed**(i-I)
        if i and s==1:bound=min(bound,outer(i,f,index)[2]/rootq**i)
        if j<s<i:
            h=i-s
            assert h in (1,2,3)
            moment=F(H,q**2) if h==1 else F(31,q**3)*(delta/q)**(h-2)
            bound=min(bound,nu0**s*up(moment))
        if s==2 and i>=3:
            z=LINE[2]+tensor(2,f,0)**2
            if f:z=min(z,E.u(index,2)+Mhigh(index)**2)
            bound=min(bound,(z if i==4 else E.nu(index)*up(z))/rootq**i)
        if not j:
            assert i>=2*s
            bound=min(bound,tau**s*ed**(i-2*s)/rootq**s)
        out[f if s==1 else 2]+=scale*bound
    return tuple(out)

@lru_cache(None)
def middle(i,index,f,r,d):
    # left s=1 and both outer supports have a mark.
    x,y,h=outer(i,f,index)
    if r==2:
        lo,hi=(up(back2),up(F('.088250'))) if f else (up(LINE[2]),tensor(2,0,1))
        v=min(h*up(lo*lo+hi*hi),x*lo+y*hi)
        if f:
            m,g=two_outer(i,index)
            v=min(v,x*lo+m*hi+g*up(power[2]))
        return v
    assert r==1
    v=h*delta
    if f==d==0:
        v=min(v,h*up(delta2**2+F(2*1020*13**2,q)*delta))
    if f==d==1:
        lo,t,u,z=two_cuts
        lo=min(lo,up(F(1020,q)*F('.11402')))
        m,g=two_outer(i,index)
        v=min(v,h*up(two_by_two),x*lo+min(y*z,m*t+g*u))
    return v
from multiple import back,two_by_two
back2=back[4]
two_cuts=tuple(map(F,data('cuts2')))
@lru_cache(None)
def two_outer(i,index):
    if i>=2:
        m,g=terminal2(index)
        return m*up(F('.003821')**(i-2)),g*up(F('.000702')**(i-2))
    assert i==1
    return up(E.lam(*E.pair(index))),E.nu(index)
@lru_cache(None)
def combined(index,args):
    # No exterior multiplicities or source lengths here.
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    assert max(i,j)<=2 and min(s,r)>0 and l==2
    fac=F(rootq)**(i+j-4-s-r)
    if not i:
        assert s==1
        if not j:return fac*H/q
        return fac*(up(31)/q if r==1 else tau)
    if not j:
        assert r==1
        if s==1:return fac*outer(i,f,index)[2]*up(31)/rootq**(i+2)
        return fac*E.nu(index)**i*tau/rootq**i
    assert s<=i and r<=j
    v=tau**s*ed**(i+l-2*s)
    if s==1:v=min(v,middle(i,index,f,r,d)/rootq**(i+l))
    if s==2:
        assert i==2
        right=(up(LINE[2]+tensor(2,d,0)**2) if r==1 else allnorm**2)
        v=min(v,right*E.nu(index)**i/rootq**(i+l))
    return fac*v

@lru_cache(None)
def joint_terms(i,t,j,v,v0):
    assert max(i,j)<=2 and v0>=2
    terms=[]
    pos=multiplicity[i,t]*multiplicity[j,v]
    h0=v0-2
    n=t-i+v-j
    base=2**82*up(pos*sigma**n)*6*comb(2,h0)*sigma**h0
    for a,b in product(range(t-i+1),range(v-j+1)):
        f0=base*comb(t-i,a)*comb(v-j,b)/rootq**(n-a-b)
        for m,h in product(range(h0+1),repeat=2):
            args=i,j,a,b,2,m,h
            s,r,f,d=pars(*args)
            if min(s,r)<=0:continue
            c=f0*comb(h0,m)*comb(h0,h)/rootq**(2*h0-m-h)
            terms.append(((a,b,m,h,s,r,f,d),c))
    return tuple(terms)

@lru_cache(None)
def joint(index,i,t,j,v,v0):
    out=[F(0)]*3
    for (a,b,m,h,s,r,f,d),c in joint_terms(i,t,j,v,v0):
        args=i,j,a,b,2,m,h
        out[d if r==1 else 2]+=c*combined(index,args)
    return tuple(out)

def weight(scheme,i,t):
    return 8 if t<4 else 2*scheme+int(i>=2)
@lru_cache(None)
def meanline(w):
    # |mean| on the ordinary two-coordinate graph. Retain all four support slots.
    assert w==1
    return up(F(6*q**5,Q**2))*F('13.25')*H/q**2/rootq
def low(w,n,scheme,trace=None):
    out={a:F(0) for a in types}
    for j,v in types:
        z=read(w,n,j,v)
        if j>2 or not z:continue
        vals=[read(w,n,j,v,1,d) for d in (0,1)]+[z]
        def use(row):return sum(x*y for x,y in zip(row,vals))
        for p,v0 in types:
            if p>2:continue
            first=use(step(8,p,v0,j,v))
            if (w,p,j,v)==(1,0,2,4):
                a,b,c=step(8,p,v0,j,v)
                assert not b+c
                first=min(first,a*meanline(w))
            if not first:continue
            for i,t in types:
                idx=weight(scheme,i,t)
                c=first*sum(step(idx,i,t,p,v0))
                if p==2 and i<=2:
                    c=min(c,use(joint(idx,i,t,j,v,v0)))
                out[i,t]+=c
                if trace is not None and c:trace(i,t,p,v0,j,v,c)
    return out
