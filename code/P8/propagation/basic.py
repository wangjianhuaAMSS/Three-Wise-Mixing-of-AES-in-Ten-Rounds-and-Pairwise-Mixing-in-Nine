"""Direct two-graph candidates. Bounds on individual R factors include 1/sqrt(q)."""
from caps8 import *
from itertools import permutations,combinations_with_replacement
from math import prod,factorial
from collections import Counter
N=F('9.514')
H=4157
G=F('76800')
delta=F('.1283')
delta2=F('.01125')
ed=up(delta)/rootq
eh=up(H)/rootq
nu=N/rootq
tau=up(G)/q
LINE=list(map(F,('0','28.27','1.216','.0685','.00431')))
sharper={(0,0):('.228677','.000361275','.000000722'),
         (0,1):('.149338','.000235384','.000000762'),
         (1,0):('.092806','.000059114','.000000041'),
         (1,1):('.088250','.000192389','.000000737')}
@lru_cache(None)
def tensor(l,f,adj):
    if l==1:return N
    return up(F(sharper[f,adj][l-2]))
@lru_cache(None)
def outer(i,f,index):
    # A single common label of weight one / higher weight / all.
    assert i
    e=E.nu(index)
    low=min(e**i,up(LINE[i]))
    if f:low=min(low,up(E.u(index,i)))
    high=min(e*up(delta2**(i-1)),tensor(i,f,0))
    all0=min(e**i,e*up(delta**(i-1)),up(low*low+high*high))
    return low,high,all0

@lru_cache(None)
def over(l,s,r,A,B,f,d):
    # Two incidence graphs, with A and B free coordinates.
    assert 0<=A<=l-s and 0<=B<=l-r and min(s,r)>=1
    opts=[]
    if s+r>=l:
        opts.append(nu**(s+r-l)*ed**(2*l-s-r-A-B)*(eh/rootq)**(A+B))
    u,v=max(s,r),min(s,r)
    entry=F((26 if f else 13) if f==d else 1457,q)
    opts.append(entry**(l-u)*ed**(u-v)*eh**v)
    if v==1 and u>=2:
        opts.append(entry**(l-u)*ed**(u-2)*up(31)/q)
    p,p0=(entry,entry) if f==d else (F(490,q),F(455,q))
    if s==r==1:
        val=ed**(2-A-B)*eh**(A+B)/rootq**(A+B)
        if A==B:val*=(p if A==0 else p0)**(l-2)
        elif l==4:val*=p*p0
        else:
            assert l==3
            val*=up(p*p0)
        opts.append(val)
    if l==4 and (u,v)==(2,1):
        a,b=(A,B) if s==1 else (B,A)
        opts.append(ed**(2-a)*eh**a*(ed*p,eh*p0,ed*eh)[b]/rootq**(a+b))
    return min(opts)
@lru_cache(None)
def cap(h,r):
    left=h-r
    if not left:mag=F(1456,65536) if h==1 else F(350,65536*8**(h-2))
    else:
        a=F(33,32)**left*F(520,65536)+F(1,64)**left
        a=min(a,F(324,256)*F(33,32)**(left-1)*F(520,65536))
        mag=up(a/64**r)
    return (mag+up(k**left)/Q)**2

@lru_cache(None)
def mixone(l,r):
    c=l-r
    def val(seq):
        count=[0]*4
        ans=F(1)
        for m in seq:
            a=0
            for j in range(4):
                if (m>>j)&1:
                    if count[j]<c:a+=1
                    count[j]+=1
            ans*=cap(m.bit_count(),a)
        return ans
    v=F(0)
    for row in combinations_with_replacement(range(1,16),l):
        if any(0<sum((m>>j)&1 for m in row)<=c for j in range(4)):continue
        mult=factorial(l)//prod(factorial(n) for n in Counter(row).values())
        v+=mult*min(val(seq) for seq in set(permutations(row)))
    return up(1020*v)

@lru_cache(None)
def inside(l,r,b,f,d):
    # The middle line in units of sqrt(q)^(-l).
    a=up(unit[l] if f else LINE[l])
    e=tensor(l,f,1)
    if r<l:
        if f!=d:a=min(a,mixone(l,r))
        else:
            m=min(r,l-r)
            W=col4 if f else delta*13**2
            p=F(26 if f else 13)
            v=(W/q)**m*delta**(r-m)*(p**2/q)**(l-r-m)
            a=min(a,up(1020*v))
            e=min(e,(p/rootq)**(l-r)*up(H if r==1 else F('14.3')*delta2**(r-2)))
    if r>=l-1:
        # Same overlap inequality with the (l-1) row lengths restricted to D2+.
        e=min(e,N**(r+1-l)*up(delta2**(l-1)*delta**(l-r-b)*F(H,q)**b))
    return a,e

@lru_cache(None)
def basic(index,args):
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    assert l in (3,4)
    if min(s,r)<=0:return F(0)
    I,J=min(s,i),min(r,j)
    A,B=s-I,r-J
    coeff=F(rootq)**(i+j+2*l-8-I-J)
    whole=coeff/F(rootq)**A*tau**s*ed**(i+l-2*s)
    e=E.nu(index)
    x=(e/rootq)**I*ed**(i-I)
    if s==1 and i:
        lo,hi,tot=outer(i,f,index)
        x=min(x,tot/rootq**i)
    t=coeff*x*over(l,s,r,A,B,f,d)
    ans=min(whole,t)
    if s==1 and i:
        y0,y1=inside(l,r,B,f,d)
        ans=min(ans,coeff*(lo*y0+hi*y1)/rootq**(l+i))
    if s==i==2 and l==4 and r>=2 and not B:
        # Two middle row energies. Either at least one weight is high, or both are one.
        aa=up(LINE[1])
        if f:aa=min(aa,up(E.u(index,1)))
        t=(aa**4+12*k*k*delta2**2)*delta**2+e**4*delta*delta2
        v=up(t*delta**(l-r))*N**(s+r-l)
        ans=min(ans,coeff*v/rootq**(l+i))
    return ans

