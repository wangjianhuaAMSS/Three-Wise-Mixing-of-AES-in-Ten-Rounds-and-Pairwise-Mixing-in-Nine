"""Rank-two left graph, four unconstrained intermediate words."""
from multiple import *
prices={k0:tuple(map(F,row)) for k0,row in data('pairpowers').items()}
@lru_cache(None)
def priced(p,t):
    x,a,y,b=prices['p'+str(p)]
    assert t>=1 and 0<=a<=x and 0<=b<=y
    u=x+(t-1)*a
    return u,max(u,b+(y-b)/t)
@lru_cache(None)
def pairprice(index,t):
    # All four middle labels have weight two.
    U,Z,K=E.pair(index)
    d,L=E.peak(index),E.u(index,1)
    beta,one,three=prices[str(index)]
    a,e=priced(2,t)
    av=a*a+F(4,k)*(e*e-a*a)
    x=min(av,e*e/2)
    def section(h):
        u=min(U,one if h==2 else three)
        w=L*a*a+(8 if h==2 else 12)*d*(e*e-a*a)
        v=Z*e*e+max(0,u-Z)*av+2*K*up(x*(e*e-x))
        for j in (1,2,4,6,8,10,14,18,22,28,40):
            r=F(j,10)
            p=u+r*K
            c=Z+K/r
            if p>=c:
                s=F(4,k)
                v=min(v,E.lam(a*a*(p*(1-s)+c*s),e*e*(c*(1-s)+p*s),a*e*(p-c)*up(s*(1-s))))
        return E.lam(w,v,beta*e*e)
    v1,v2=section(1),section(2)
    return up(E.lam(L*v1,E.lam(U,Z,K)*v2,beta*up(v1*v2)))
@lru_cache(None)
def classes():
    rows=[]
    for h in range(1,5):
        row=Counter()
        for t in range(max(h,3),5):
            for a in product(range(t-1),repeat=4):
                z=sum(a)
                if z>h:continue
                count=comb(4-h,t-h)*factorial(h)//(factorial(h-z)*prod(factorial(x) for x in a))
                m=a.count(t-2)
                for b in range(h-z+1):
                    if b==t:continue
                    mult=count*comb(h-z,b)*k**(t-h)*(k-4)**(h-z-b)
                    row[m,t-b,int(t>z+b)]+=mult
        assert sum(row.values())<q and max(m for m,s,f in row)<=3
        rows.append(row)
    return rows
@lru_cache(None)
def excess(t,r):
    assert 0<r<1
    D=[[up((x/r)**m*(power[2]/(1-r))**(4-m)) for x in priced(2,t)] for m in range(4)]
    costs=sorted(set(sum(D,[])))
    dy=(0,delta,F('.003821'),F('.000702'),F('.00009772'))
    # Excess after taking out a constant baseline.
    def point(row,c):
        trace=[F(0)]*5
        norm=[F(0)]*5
        for (m,s,f),count in row.items():
            a,b=[max(F(0),x-c) for x in D[m]]
            def avg(v):
                return (a**v+F(4,k-4)*(b**v-a**v)) if f else b**v
            trace[s]+=count*dy[s]*avg(1)
            norm[s]+=count*avg(2)
        return (c,*[z for u in [(1,),(2,),(3,4)] for z in (sum(trace[i] for i in u),up(sum(norm[i] for i in u)))])
    return [[point(row,c) for c in costs] for row in classes()]
@lru_cache(None)
def dense(index,t,r):
    nn=E.nu(index)**2
    u,v=terminal2(index)
    h=up(E.u(index,2))
    def point(p):
        c,a,b,d,e,f,g=p
        return nn*c+min(a,h*b)+min(d,u*e)+min(f,v*g)
    return up(nn*max(min(map(point,row)) for row in excess(t,r)))
@lru_cache(None)
def full(index):
    T,G=terminal2(index)
    low=(lane(index,2)*lane(None,4))
    a,b=priced(3,F(1))
    p1=4*T*up(back[2]*2*k*(a+F(4,k)*(b-a)))
    mid3=min(priced(3,F(t))[1] for t in range(1,80))
    heavy=power[3]
    mixed=nth(mid3*heavy**2,3)
    p2=4*Mhigh(index)*up(back[2])*(up(4*k*heavy)+3*up(4*mixed))
    p3=16*E.nu(index)*up(back[0]*mid3*E.peak(index))
    m0,m1=F('.002688'),F('.007934')
    p4=12*T*up(back[2]*(back[2]*m0**2+12*back[0]*(m1**2-m0**2)))
    pair=min(pairprice(index,F(t,10)) for t in (10,11,12,13,14,16,18,20,24,30,40,60,100))
    high=min(dense(index,F(t,10),F(r,100)) for t in (10,13,16,20,30) for r in (22,30,38,46,54,62))
    plain=E.nu(index)**2*(power[2]+min(priced(2,F(t,10))[1] for t in range(10,101)))
    return low,min(plain,pair+high),p1,p2,p3,p4
def six(w,n,index,args,z):
    i,j,a,b,l,m,h=args
    if (i,j,l)!=(2,4,4) or pars(*args)!=(2,4,1,0):return None
    x,*rest=full(index)
    lo=x*z
    if w==1:lo=min(lo,lane(index,2)*up(251)*J[f'f{n}4']/rootq)
    return 'six',scalar((lo+z*sum(rest))/q**3)
if __name__=='__main__':
    for j in (1,3,5,7,8):
        row=full(j)
        print(j,'full',*map(float,row),'without one lane',float(sum(row[1:])),flush=True)

