"""Joint contractions on [6,2] and [7,3] with three dual middle words."""
from mask_moments import W as price,moments
from fhigh import *
import pairweight as pw,sparse,physical as ph
import one_high as oh
from math import prod
def weighted(n,i):
    # sum p d, sum p E(qR)^4
    h,V,p,m,f=stats(n,i)
    z=w=F(0)
    for t in supp:
        g,r,D,c,T,O=ph.block(i,t)
        a=min(g*c,T)
        z+=min(g*m,D*p,sig*D+up(h*g*D))
        w+=min(T*p,m*a,sig*T+up(h*a*T))
    return min(z,m*cols[i]),w
def absent(n,j):
    v=F(0)
    for i in range(5-n,5):
        z,w=weighted(n,i)
        v+=w if j==4 else up(z*w)
    return (98 if j==4 else 56)*sig**3*up(1020)*v/65536**(j-1)
@lru_cache(None)
def masks(i):
    H=oh.check.three(oh.check.events3(),True) if i==3 else oh.fullparts()
    d={(b+1,j):x for b,L in enumerate(H) for j,x in enumerate(L)}
    return [cols[i]]+[min(cols[i],transformed(d,b),narrow(i) if b==1 else 1) for b in supp]
from math import factorial
def multi(v):return factorial(len(v))//prod(factorial(v.count(x)) for x in set(v))
@lru_cache(None)
def numbers(n,i,j):
    # sum p^2 and sum p, per weight.
    d=masks(i)
    z=weighted(n,i)[0]
    h,V,p,m,f=stats(n,i)
    r=scales()[i]
    g=[0]+[r[b][0] for b in supp]
    def S(b):
        t=g[b]
        y=d[b]*m
        if b:y=min(y,ph.total[b]*t*p)
        z0=min(z,y)
        return [min(f*d[b]**(j-1),p*z0*d[b]**(j-2)),z0*d[b]**(j-2)]
    return g,[S(b) for b in range(5)]
def high(n,i,j,H):
    g,s=numbers(n,i,j)
    h,V,p,m,f=stats(n,i)
    E=F(0)
    a=j-1
    def rt(x):
        if a==2:return up(x)
        from decimal import Decimal,localcontext
        with localcontext() as c:
            c.prec=30
            b0=Decimal(x.numerator)/Decimal(x.denominator)
            z=F(int((b0**(1/Decimal(a)))*10**20)+1,10**20)
            assert z**a>=x
            return z
    for v in pw.multisets(supp,a):
        costs=[]
        for l in range(2):
            b0=max((g[b]*H[sum(v)+b]/(v.count(b)+1) for b in range(v[-1],5) if sum(v)+b in H),default=F(0))
            costs.append(b0*(p if l else 1)*rt(prod(s[z][l] for z in v)))
        E+=j*multi(v)*min(costs)
    return up(E)
def weights(i,j):
    return ({3:(2680,0,6464,0,856),4:(1667,1830,1984,1592,2786,0,0,140,1)},
            {3:(1842,0,6481,0,1677),4:(2242,2208,1994,0,3407,0,0,142,6)},
            {3:(5000,0,5000),4:(27,31,32,0,10)})[min(i,3)-1][j]
def joint(n,i,j):
    H=price(j,weights(i,j))
    if i==1:return up(sum(x*H[sum(t)] for (a,t),x in sparse.detail(j).items() if a==4))
    if i==2:return pw.simple(pw.costs(j)[n],pw.rate,H)
    return high(n,i,j,H)
goal={3:(13842331161,48465821812,33978525031,24005606282),
      4:(2752260,34537077,32441413,24820270)}
@lru_cache(None)
def value(n,j):
    return absent(n,j)+sum(joint(n,i,j) for i in range(5-n,5))
def test():
    for j in (4,3):
        for n in supp:
            v=[absent(n,j)]+[joint(n,i,j) for i in range(5-n,5)]
            print('dual',n,j,*['%.7g'%x for x in v],'ratio',float(sum(v)*10**12/goal[j][n-1]),flush=True)
            assert 0<sum(v)<F(goal[j][n-1],10**12)
    print('PASS eight joint inequalities for the Fourier codes [6,2] and [7,3]')
if __name__=='__main__':test()

