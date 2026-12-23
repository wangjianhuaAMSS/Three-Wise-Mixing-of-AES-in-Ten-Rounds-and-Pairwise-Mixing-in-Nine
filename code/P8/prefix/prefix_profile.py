"""General four-round estimates compared with the rational targets in target.json."""
from local import q,Q,F,up,comb
from pathlib import Path
from functools import lru_cache
from itertools import product
types=[(i,t) for i,t in product(range(5),range(1,5)) if i<=t]
groups=[(1,n) for n in (1,2,3,4)]+list(product((2,3,4),(0,1)))
root=65536
nu=F('9.514')/root
tau=F(278,q)
delta=F('.1283')/q
v=F('.1283')+F(1,Q)
peak=F(1456,65536)
f4=F(490**2*2,15*q)
p=F(53,4)
d=F('.00882')+F(1,Q)

def src(single,center):
    if not center:return 1+v,F('2.15' if single else '2.81'),p
    L=F('1.126737')
    h=F('2.15')-4*L**2+6*L-3
    if not single:h=max(h,(p-1)**2*d)
    return v,h,p-1

def moment(m,h,stats):
    u,v,z=stats
    if h>=m:return u**m
    if 2*h>=m:return u**(2*h-m)*v**(m-h)
    return v**h*z**(2*m-4*h)

def physical(w,i,z,m,A):
    l=w-z
    r=min(i,l)
    u=nu**(2*r)*delta**(i-r)*moment(m,l,A)*F(q)**(l-2*w+max(l-i,0))
    for j in range(1,min(i,2*l)+1):
        h=2*l-j
        u=min(u,tau**j*delta**(i-j)*moment(m,h,A)*F(q)**(h-2*w))
    return up(u)

def freq(w,i,z,m):
    l=i+z-w+m
    if l<=0:return F(0)
    c=max(0,l-i)
    j=min(l+c,m)
    h=min(l,max(0,m-c-l))
    u=(nu**(2*(l-c))*delta**(i-l+c)
       *peak**(2*(m-j-h))*f4**h*v**(j-h)*q**(l+c-j))
    if not z:
        for r in range(2,min(i,2*l)+1):
            h=2*l-r
            if h<=m:
                u=min(u,tau**r*delta**(i-r)*moment(m,h,(v,f4,peak)))
    return up(u)/q**z/root**i

@lru_cache(None)
def short(w,i,z,single):
    if z>=w:
        return F(0) if i else F(q**(4-z)-1,q**4-1)
    if not i:
        if z==0:return F(0)
        # Difference from the projected uniform law before inclusion-exclusion.
        return sum(comb(w,m)*freq(w,0,z,m) for m in range(1,w+1))+F(1,q**4-1)
    a=physical(w,i,z,w,src(single,False))
    r=sum(comb(w,m)*min(physical(w,i,z,m,src(single,True)),freq(w,i,z,m)) for m in range(w+1))
    return min(a,r)

def bound(w,n,i,t):
    z=4-t
    S=F(comb(4,t)*comb(t,i)*q**5,Q**(t-i))
    prob=F(Q**t,q**4-1)
    if z>=w:return F(0) if i else up(S*prob**2)
    one=n==1
    l=w-z
    h=up(S)*sum(comb(t-i,j)*short(w,i,z+j,one) for j in range(t-i+1))
    if i:
        h=min(h,up(S)*physical(w,i,z,w,src(one,False)))
        if w==2 and t==3 and i==1:
            c=F(q,Q)
            b=src(one,False)[1]
            h=min(h,up(S*nu**2*(q*b-c*q*(c-F('.1283'))**2)/q**4))
        if w==1 and i==1:
            h=min(h,up(S*nu**2*(F('.1283') if one else F('.00882'))/q))
        if w==1 and i>=2:
            h=min(h,up(S*(p/q)**2*tau**2*delta**(i-2)))
    else:
        h=min(h,up(S)*max(prob,up(moment(w,2*l,src(one,False)))/q**z))
        if w==1:h=min(h,up(S*(1-prob)**2))
        if z:h=min(h,up(S)*max(prob,(1+v)*p**(z-1)/q**z))
    return h

def compare():
    import json
    data=json.loads(Path(__file__).with_name('target.json').read_text())
    count=0
    for w,n in groups:
        targets=list(map(F,data[f'{w},{n}']))
        assert len(targets)==len(types)==14
        out=[]
        for j,(i,t) in enumerate(types):
            x,y=bound(w,n,i,t),targets[j]
            if x<=y: count+=1
            else: out.append(f'{i}{t} x {float(x/y):.6g}')
        print('group',w,n,'missing',', '.join(out) or '-')
    print('verified',count,'of',14*len(groups))
if __name__=='__main__':compare()
