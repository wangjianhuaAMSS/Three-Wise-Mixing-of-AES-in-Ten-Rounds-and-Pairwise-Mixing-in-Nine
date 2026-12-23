"""First return. Bounds up to the last p residuals of the six-round vector."""
from low import *
from multiple import size
v2=delta+F(1,Q)
PS=F(53,4*q)
rho=(1+v2)/q
fx4=F(490**2*2,15*q)
fm=data('firstmom')
first3={int(k):F(y) for k,y in data('first3').items()}
first4={int(k):tuple(map(F,y)) for k,y in data('first4').items()}
@lru_cache(None)
def moments(n,f):return tuple(tuple(map(F,row)) for row in fm[f'm{n}{f}'])
@lru_cache(None)
def flat(n,f,l):return tuple(map(F,fm[f'l{n}{f}{l}']))

@lru_cache(None)
def base6(w,n,p,a,l,m,h):
    """Returns (bound before p residuals, full length, label, label).
    Common factors b^5 and b^(p+l-4-I) not yet applied.
    """
    z=4-l-h
    t=w-z
    s,r,f,d=pars(p,w,a,0,l,m,h)
    assert t>0 and s>0 and r>0
    I=min(p,s)
    A=s-I
    full=F(1)
    partial=F(1)
    fp=up(F('.000019245'))/rootq
    e4=F('2.15' if n==1 else '2.81')/q**3
    whole=tau**s*ed**(p+l-2*s)/rootq**A
    op=(outer(p,f,8)[2] if p and s==1 else E.nu(8)**p)/rootq**p
    def lower(x,tag,y=None):
        nonlocal full,partial,tf,tp
        if x<partial:partial,tp=x,tag
        u=x*op
        if y is not None:u=min(u,y)
        if u<full:full,tf=u,tag
    tf=tp='init'
    def emit(r,d,y,B=0):
        a=over(l,s,r,A,B,f,d)
        if s==1 and f and r==l:
            a=min(a,up(unit[l]+F(sharper[1,1][l-2]))/rootq**l)
        return a*y,whole*y
    # Each input source retained on an ordinary graph, optionally shortened at zero.
    u0=F(rootq)**(w+l-4-min(w,r))*PS**z*up(rho**t)
    x,y=emit(r,d,u0,r-min(w,r))
    lower(x,'direct',y)
    # Split into J and C; every position of C gives two choices.
    x=y=F(0)
    for j in range(w+1):
        scale=comb(w,j)*ed**j*up(F(sigma,Q)**(w-j))
        for b in range(w-j+1):
            _,r1,_,d1=pars(p,j,a,b,l,m,h)
            if r1<=0:continue
            J=min(j,r1)
            y0=scale*comb(w-j,b)*F(rootq)**(j+l-4-J-w+j+b)
            v,vw=emit(r1,d1,y0,r1-J)
            x+=v;y+=vw
    lower(x,'split',y)
    if not z:
        x=y=F(0)
        for j in range(w+1):
            r1=l-w+j
            if r1<=0:continue
            k=max(0,j-r1)
            assert j>=2*k
            y0=comb(w,j)*up(q**max(0,r1-j)*v2**(j-2*k)*fx4**k)/q**2
            v,vw=emit(r1,1,y0)
            x+=v;y+=vw
        lower(x,'mask',y)
    if s+t>=l and t<=l:
        k=min(t,l-t)
        e=t-k
        W=min(PS**(2*(w-e))*rho**e,
              (rho**(2*e-w)*e4**(w-e) if 2*e>=w else PS**(2*(w-2*e))*e4**e))
        cap=ed**(l-s-A)*(eh/rootq)**A*nu**(s+t-l)*eh**k*ed**(l-t-k)*up(W)/rootq**h
        lower(cap,'columns')
    if s==t==2 and l==4:
        assert w==2 and not z
        lower(PS**2*31/q**2,'two')
    if t==1:
        unit0=PS**w/rootq**h
        c=F(13 if not f else (10 if n==1 else 455),q)
        if s==1:
            if not f or n==1:
                lower(unit0*c**(l-2)*up(31)/q,'line')
            lower(unit0*ed*eh*c*(F(490,q) if f and n!=1 else c)**(l-3),'one')
        elif s<l:
            assert 2*s>=l
            lower(unit0*eh**2*c**(l-s)*ed**(s-2),'power')
        if s==l-1:
            assert A<=1
            lower(unit0*(ed if A==0 else eh/rootq)*eh*(fp if n==1 else ed)**(s-1),'short')
    # The four-round projection can be used before the normalized left sum.
    if l==4:
        c=read(w,n,4,4,s,f)
    else:
        c=read(w,n,3,3,s,f)
        if h:c=(c+up(Q)*read(w,n,3,4,s,f))/rootq
        c/=2
    lower(c/rootq**5,'four')
    if w==1:
        assert h==4-l
        mt=moments(n,f)
        if s==1:
            if p:cost=up(sum(x*x for x in flat(n,f,l)))
            elif l==4:cost=sum(v for x,y,v in mt)/rootq
            else:cost=sum(up(x*v) for x,y,v in mt)/rootq
            lower(cost/q**l/rootq**h,'flat')
        if l==4 and s==2:
            if not p:cost=sum(y for x,y,v in mt)
            if p==1:cost=sum(up(y*v) for x,y,v in mt)
            if p==2:cost=sum(v for x,y,v in mt)
            lower(cost/q**l,'axis')
        if (l,s,p)==(3,2,1):
            lower(sum(up(x*y) for x,y,v in mt)/q**3/rootq,'tri')
        if (l,s,p)==(4,3,2):
            lower(sum(y for x,y,v in mt)/q**3/rootq,'cube')
            assert f==0 and a==1
            lower(first4[n][0]/rootq**7,'schatten')
    assert 0<partial<1 and 0<full<1
    return partial,full,tp,tf

def layout(w,p,u):
    """All nonzero six-round terms, including both common factors."""
    for l in (3,4):
        for m,h,a in product(range(5-l),range(5-l),range(u-p+1)):
            if w<=4-l-h:continue
            s,_,f,_=pars(p,w,a,0,l,m,h)
            if s<=0:continue
            I=min(p,s)
            coeff=2**41*up(multiplicity[p,u]*sigma**(u-p))*comb(4,l)*sigma**(4-l)*comb(u-p,a)
            coeff*=F(rootq)**(5+p+l-4-I-abs(m-h)-(u-p-a))
            yield (p,a,l,m,h,s,f),coeff

