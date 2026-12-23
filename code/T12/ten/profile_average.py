"""Column-by-column averaging and deletion of pair-only test functions."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from marked_column import cp,PEAK,P,st,sqrt,v,cc,fa
from cross_prefix import Q,A,B,L,q,ap
from linked_ten import improve,peaks
D=v.D

@lru_cache(None)
def populations(single):
    if isinstance(single,tuple):return [single]
    z=st.zeros(single,True)
    if not single:return [z]
    t=cc.triple
    return [[1,z[1],0,0],[1,t,fa.short(3)[0]/6,0],
            [1,max(v.p2/64,t),max((t+3*F(316,q**3))/q,st.m3/64),F(17,2*q**4)]]

def mean_env(single,t):
    return max(sum(comb(4,i)*z[i]*t[4-i] for i in range(4)) for z in populations(single))

def levels(single,z):
    n=1 if single else 4
    # At least three specified zeros on one axis. For a prescribed
    # affine target only its nonzero coordinates need final S peaks.
    prob=st.m4 if single else max(st.s.moment(j+1)/64**(3-j) for j in range(4))
    return [F(1),12*n*(v.p2+v.p2**2),6*n*(v.p2+v.p2**2),
            n*(12*prob+4*z[1])]+[n*comb(4,i)*z[i] for i in range(1,4)]

def average(single,values,union):
    def total(z):
        last=ans=F(0)
        for i,(a,p) in enumerate(zip(values,levels(single,z))):
            if not union and i and not single:p/=4
            b=max(last,a)
            ans+=p*(b-last)
            last=b
        return ans
    return max(total(z) for z in populations(single))

def sources(W,R,spectrum):
    def level(h,l,r):
        if h<4:return 7-h
        if r==1:return 3
        return min(2,l)
    ans=[]
    for lev in range(7):
        k=min(4,7-lev)
        values=[v for a,v in spectrum.items() if level(*a)<=lev]
        h,c=map(max,zip(*values))
        ans.append((W[k],h,c,R[k],peaks[min(lev,3)]))
    return ans

def discarded(f):
    return 5 not in f and 4 not in f and len(set(f)-{0})<=1

@lru_cache(None)
def energy(f,V,h4,c8,H,beta):
    # Per exact coarse type, before acting with the global projection.
    t,z,n=(f.count(i) for i in (5,4,0))
    b4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    if discarded(f) or t==4 or (t==3 and not n):return F(0)
    if (t,n)==(1,3) or t==2 and not z and n in (1,2) or t==3:return F(0)
    cost=st.d.cost(f,V,c8,h4,beta)
    if (t,z,n)==(2,1,0):return F(0)
    if t==n==1 and any(f.count(i)==2 for i in (1,2,3)):
        cost=min(cost,A**2*(P*B)**2*V/(D*(Q-1)**2))
    if t==2 and z==n==0 and any(f.count(i)==2 for i in (1,2,3)):
        cost=min(cost,A**4*V**2*P**4/(Q-1)**2)
    return improve(f,t,V,h4,H,b4,cost)

def fresh(single,list0):
    # Symmetric sums, valid for a fixed column rather than the worst
    # of four simultaneous columns. Average lengths before adding squares.
    def avg(fn):return average(single,[fn(t,h-1,c,r) for t,h,c,r,b in list0],False)
    one=avg(lambda t,h,c,r:sqrt(c)+9*sqrt((1+F('.084')*(Q*B-1))**3+
                                  (Q*B)**2*(539-1))/Q)
    simple=4*A**2*one**2/(L*D**3)
    # Two raw observations. Split out one exactly zero frequency.
    free=avg(lambda t,h,c,r:h)+2*avg(lambda t,h,c,r:sqrt(sqrt(h*c)))+sqrt(24*B)
    means=avg(lambda t,h,c,r:t)
    two=6*A**4*free**2/(L*D)**2
    two+=36*A**4*(B*means)**2/((Q-1)*D)
    two+=36*A**4*avg(lambda t,h,c,r:r)**2/(Q-1)
    # Three raw observations. Separate 0,2,3,4 nonzero inputs.
    complete=avg(lambda t,h,c,r:L*t*sqrt(h))
    three_one=2*avg(lambda t,h,c,r:sqrt(L*t*h))
    three_two=sqrt(6)*avg(lambda t,h,c,r:sqrt(h))
    # The constant is cancelled against the subtracted mass.
    three=4*A**6*(complete+three_one+three_two+sqrt(24*B))**2/(L**3*D)
    return simple,two,three

def body(data,aux,single,previous):
    table,T,H,W,R=data
    cats=sources(W,R,aux)
    assert all(h<=539 for t,h,c,r,b in cats)
    factors=Counter(tuple(sorted(f)) for f in product(range(6),repeat=4))
    assert sum(n for f,n in factors.items() if discarded(f))==46
    acc=[F(0)]*4
    details=Counter()
    for f,n in factors.items():
        t=f.count(5)
        if t==4:continue
        cap=average(single,[sqrt(energy(f,*args)) for args in cats],True)
        if t==2 and st.s.collision(4,f) and not (not f.count(0) and f.count(4)):
            size=D**f.count(0)*(Q-1)**sum(f.count(i) for i in (1,2,3))
            cap=min(cap,A**2*mean_env(single,{h:w*w for h,w in W.items()})/sqrt_floor(size))
        details[f]+=n*cap**2
        acc[t]+=n*cap**2
    b4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    acc[1]+=12*A**2*b4*P**3*PEAK/(Q-1)**3
    before=acc.copy()
    for t,x in enumerate(fresh(single,cats),1):acc[t]+=x
    print('marked profile',single,'nonfree x 2^154',*(float(sqrt(x)*2**154) for x in before))
    print('marked profile',single,'raw x 2^154',*(float(sqrt(x)*2**154) for x in acc))
    return acc,details

def sqrt_floor(x):
    v=sqrt(F(x))-F(1,2**200)
    assert v>0 and v*v<=x
    return v


def rebuild(data,aux,g,rows,moments,three):
    import marked_weights as mw
    import linked_ten as prior
    U,V6=moments
    table,T,H,W,R=data
    en,stars,f0=mw.four(data,g,U,aux)
    mw.exceptions(data,three,g,V6,rows)
    tails=[]
    new=[]
    for single in (True,False):
        previous=rows[int(not single)][0][0]
        acc,_=body(data,aux,single,previous)
        m,tail,pre,post=prior.rare(data,g,single,lambda _:U,PEAK)
        assert tail<=rows[int(not single)][1]
        tails.append(tail)
        # Orthogonal exact coarse type flags. K kills their approximants
        # on a single pair of words, including the all-constant direction.
        d0=sqrt(acc[0]+126*m**2/D**2)
        d0+=sqrt(F(46*12,Q))*previous[0][0]
        mu=mean_env(single,{h:sqrt(w**3) for h,w in W.items()})
        acc[3]+=A**6*(4*PEAK**2*f0[single]+12*P**2*mu**2/(Q-1))
        def estimate(x,t):
            vec=[d0,sqrt(acc[1]+72*t**2/(Q-1)**2),sqrt(acc[2]),sqrt(acc[3]),x[4]]
            return [min(t,u) for t,u in zip(x,vec)]
        x=estimate(previous[0],pre)
        y=estimate(previous[1],post)
        y=[min(b,a) for b,a in zip(y,x)]
        x[4],y[4]=stars[single]
        print('marked input',single,'pre x 2^154',*(float(z*2**154) for z in x))
        print('marked input',single,'post x 2^154',*(float(z*2**154) for z in y))
        new.append((x,y))
    return [([new[int(i!=0)]]+vec[1:],tails[int(i!=0)]) for i,(vec,t) in enumerate(rows)],en
