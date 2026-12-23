"""Mixed norms of a free physical byte after an exact frequency projection."""
from intersect import *
import meanback as mb
from math import prod

def radical(x,r):
    if r in (2,3,4):return root(x,r)
    assert r==9
    return root(root(x,3),3)

@lru_cache(None)
def plain(n,h,r):
    # r=0 means the kernel majorized termwise in absolute value.
    assert h in (2,3) and r in (0,2,3,4)
    p,t,f,lp,om,ps,pc,tc,lam,scale=caps(n)
    A=plus
    def phi(L,Z):
        if not r:return L
        return min(L,root(F(b,k)*Z*L**(r-1),r))
    def calc(same):
        v=scale if same else F(1)
        a=v*(e**h*phi(F(1),rho)+h*A*e**(h-1)*phi(lam,D))
        if same:a+=A**h*lp
        else:
            a+=comb(h,2)*A**2*e**(h-2)*phi(rho**2,k*D**2)
            if h==3:a+=A**3*rho*D
        p0=ps if same else p
        x=2*h*p0*(e**(h-1)*phi(F(1),rho)+(h-1)*A*e**(h-2)*phi(rho,D))
        if h==3 and not same:x+=2*h*p*A**2*D
        g=phi(pc if same else p*p,p0*D)
        y=h*(h-1)*g*e**(h-2)+h*k*g*e**(h-1)
        if h==3:y+=6*A*(tc if same else t)
        if same:y+=k*A**(h-1)*(lines(n,3) if h==3 else 2*lines(n,1))
        else:y+=h*k*(h-1)*A*e**(h-2)*phi(t,D**2)
        return a+x+y
    return fourth(calc(True)**4+calc(False)**4)

@lru_cache(None)
def fixed(n,h):
    p,t,f,lp,om,ps,pc,tc,lam,scale=caps(n)
    both=up(6)*om
    u=(e**h+h*d*e**(h-1)*rho+comb(h,2)*e**(h-2)*d**2*D)*rho
    u+=h*f*(e**(h-1)+(h-1)*e**(h-2)*d*rho+(d*d*D if h==3 else 0))
    u+=h*(p*(e**(h-1)*rho+(h-1)*e**(h-2)*d*D)+(d*d*D*D if h==3 else 0))
    u+=h*(h-1)*(f*p*e**(h-2)+(d*both if h==3 else 0))
    u+=k*h*(f*p*e**(h-1)+(h-1)*d*both*e**(h-2))
    if h==3:u+=d**3*(D*up(lam*rho)+D**2)+k*d*d*h*om
    return u

@lru_cache(None)
def mixed(n,h,r):
    assert r in (2,3,4)
    L=plain(n,h,0)
    R=fixed(n,h)
    # log-convexity for L^s of the exceptional symbol
    a=[0,L/k,min(R,radical(L*R**2/k,3)),min(R,radical(L*R**8/k,9)),R]
    z=plain(n,h,r)
    v=root(z**r+sum(comb(r,s)*L**(r-s)*(8*a[s])**s for s in range(1,r+1)),r)
    X=min(v,z+8*a[r])+F(6*k,Q)+F(k**h,Q**2)
    return X if r==4 else min(X,mixed(n,h,r+1))

@lru_cache(None)
def zero(n,h):
    p,t=caps(n)[:2]
    Z=e**h*p*p+h*d*e**(h-1)*t+plus**h*lines(n,1)
    correction=F(2*k,Q)*(1+k*rho+h*k*rho)+F(k**(h+2),Q**2)
    return (b*up(Z)+up(plain(n,h,0)))**2+correction

@lru_cache(None)
def means(H,t):
    # Nonzero physical values on each fixed output support are equidistributed
    # in the inner product of two mean columns, by common scaling.
    P=mb.projected(1)
    out=0
    for cross in (0,1):
        r=[F(1)]
        for h in H:
            x=P[h,1,1,cross];y=P[h,1,1,cross,'positive']
            r=[u*x+v*y for u,v in zip(r+[0],[0]+r)]
        out+=(5 if cross else 1)*(r[0] if not t else sum(w*mb.counts(4,i,t) for i,w in enumerate(r) if i))
    return out

@lru_cache(None)
def free(n,a,t):
    assert a in (0,1,2,3) and t in (0,1,2)
    U,S,_=sizes(n)
    H=(3,)*(4-a)+(2,)*a
    def cost(r):return prod(mixed(n,h,r) for h in H)
    if t==0:X=prod(zero(n,h) for h in H)
    if t==1:X=4*k*cost(4)
    if t==2:
        whole=min((k-4)*cost(4),k*cost(2))
        lines0=sum(zero(n,h)*prod(mixed(n,g,3) for j,g in enumerate(H) if i!=j) for i,h in enumerate(H))
        X=6*k*(whole+lines0)
    return (S*up(X/b**4)+up(U*means(H,t)))**2

# At least three zero physical lanes. At most one other active frequency remains.
@lru_cache(None)
def joint_zero(z,h):
    assert 3<=z<=4 and 0<=h<=4-z
    if not h:t=max(1,z*b*rho-1)
    else:
        L=e+d*check()[-1]+2*rho+k*rho**2
        add=z**2*(e*rho**2+d*D*rho)
        t=up(L)+b*up(add)
    return (t+k**z*up(k**h)/Q)**2/b**z

@lru_cache(None)
def excess(n,a):
    m=1 if not a else 4*comb(4,a)
    w=4 if not a else 3
    H=(1,)*(4-a)+(0,)*a
    y=[w*free(n,a,t) for t in (1,2,0)]
    S=sizes(n)[1]
    y.append(4*S*S*comb(w,3)*prod(joint_zero(3,h) for h in H))
    return [m*v for v in y]
if __name__=='__main__':
    for n in (3,4):
        for h in (2,3):
            print('h',n,h,*map(float,[plain(n,h,0),fixed(n,h),*(mixed(n,h,r) for r in (2,3,4)),zero(n,h)]),flush=True)
        for a in (0,1,2,3):
            print('excess',n,a,*map(float,excess(n,a)),flush=True)
