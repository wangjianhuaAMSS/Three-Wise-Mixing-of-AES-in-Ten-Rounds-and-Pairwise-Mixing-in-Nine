"""Several weighted output coordinates. All middle matrices carry sqrt(q)."""
from basic import *
from math import isqrt
from itertools import combinations
two_by_two,rev3,rev4,rev42,shortrow,*back=map(F,data('reversecut'))
allnorm=min(E.nu(8),N)
def size(t):return comb(4,t)*k**t
def nth(x,n):
    if n==2:return up(x)
    if n==4:return up(up(x))
    assert n==3 and x>=0
    if not x:return F(0)
    v=(x.numerator<<384)//x.denominator
    t=1<<((v.bit_length()+2)//3)
    while True:
        a=(2*t+v//(t*t))//3
        if a>=t:break
        t=a
    assert t**3<=v<(t+1)**3
    return F(t+1,2**128)
@lru_cache(None)
def terminal2(index):
    u,v,c=E.pair(index)
    def coeff(t):
        b=v+c/t
        p=max(F(0),u+c*t-b)
        return b*(F('.003821')+p/(k*k)),p*p/(k*k)
    T=min(sum(coeff(F(t,4))) for t in range(1,321))
    G=min(F('.000702')*E.nu(index)**2,F('.092806'))
    return up(T),up(G)
@lru_cache(None)
def Mhigh(index):
    t,g=terminal2(index)
    return min(up(F('.092806')),up(t*t+g*g))
@lru_cache(None)
def triline(w,n,index,args,z):
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    assert i==2 and s==f==1 and l==3 and r<=j
    if not (d or r==l):return None
    _,(x,y,v,g)=factors(w,n,j,l,r,d,z)
    t,hg=terminal2(index)
    L=up(E.u(index,2))*x
    if r==l:
        a0,y0,_=readpair[f'2,3,0,{index}']
        M=z*min(a0,t*y0)
    else:M=y*t
    if w==1 and d and j in (3,4) and r==j-1:
        hs=min(z,J[f'h{n}{j}']*(up(F(4,Q)) if j==3 else F(1,rootq)))
        err=z*6*k*sigma**3*256**r/rootq**3
        M=min(M,(M/z)*hs+t*err)
    return L+M+g*hg
@lru_cache(None)
def planar(l):
    # Dimension two against a hyperplane, with repeated sparse labels.
    sparse=F(0)
    mom=[0,sphere[l],pair[l][0],heavy[l],heavy[l]]
    test=1
    for a in range(1,5):
        for positions in product(range(l+1),repeat=a):
            wt=tuple(a-positions.count(i) for i in range(l))
            h=positions.count(l)
            cnt=comb(4,a)*k**a*(257-l)**h
            test+=cnt
            if not min(wt) or sum(i>=3 for i in wt)>=l-2:continue
            sparse+=F(cnt,q)*nth(prod(mom[i]/size(i) for i in wt),l)
    assert test==q*q
    d=F('.000333')
    e=F('.003821')
    B=allnorm**2*d**(l-2)
    mixed=F(l*(l-1),2)*B*shortrow
    tiny=(F(4*k*k,q)*row4*delta+F(3*1020**2,q)*row4*e if l==3 else F(4*1020**3,q*q)*row4**2)
    dense=F(l,2)*B*e+tiny
    return up(sparse+mixed+dense)
@lru_cache(None)
def hist(s):
    T=Counter({((0,)*4,0):1})
    for _ in range(4):
        Z=Counter()
        for (w,m),cnt in T.items():
            Z[w,m]+=cnt
            for h in range(5-s,5):
                n=sum((-1)**b*comb(h,b)*256**max(0,h+s-4-b) for b in range(h+1))
                for S in combinations(range(4),h):
                    a=tuple(w[j]+int(j in S) for j in range(4))
                    Z[tuple(sorted(a)),m+1]+=n*cnt
        T=Z
    assert sum(T.values())==q**s
    return [(w,m,c) for (w,m),c in T.items() if min(w)]
@lru_cache(None)
def rank3(r):
    d=(None,delta,F('.007934'),F('.000333'),F('.00003164'))
    e=(None,delta,F('.003821'),F('.000702'),F('.00009772'))
    def few(s,L,h):
        u,g=(d,col4) if L else (e,row4)
        v=0
        for w,m,n in hist(s):
            if s==3 and sum(t>1 for t in w)>=h:continue
            if s==2 and m>h:continue
            v+=F(n,q)*g*u[w[2]]*u[w[3]]
        return v
    if r==2:
        assert all(w[2]>=2 and w[3]>=min(m,3) for w,m,n in hist(2) if m>=2)
        return up(min(few(2,False,h)+6*allnorm**2*delta*e[2]*e[h+1] for h in (1,2)))
    assert r==3
    return up(min(few(3,True,a)+few(3,False,b)+F(12,a*(b-1))*allnorm**4*d[2]*e[2]
                  for a in range(1,5) for b in range(2,5)))
def lane(index,p):
    a,b=(back[1],back[3]) if index is None else (E.v(index,1),E.v(index,2))
    return (a,up(a*b),b)[p-2]
def norms(index):
    A=allnorm,up(back[2]),up(back[4]),up(F('.088250'))
    C=E.nu(index),up(E.u(index,1)),up(E.u(index,2)),Mhigh(index)
    return A,C
@lru_cache(None)
def tri(index,i):
    A,C=norms(index)
    def single(row,h):
        d,L,l,g=row
        return (d*g,L*g,L*up(l*g),L*l)[h]
    def left(b):
        return C[0]**(2-b)*C[1]**b if i==2 else single(C,b)
    u=sum(comb(3,a)*comb(i,b)*single(A,a)*left(b) for a in range(3) for b in range(3-a))
    v=up(sum(comb(3,a)*single(A,a)**2 for a in range(3)))
    w=C[0]**2 if i==2 else C[0]*up(C[2]**2+C[3]**2)
    return lane(None,3)*lane(index,i)+min(u,v*w)
@lru_cache(None)
def four(index):
    (n,L,l,g),C=norms(index)
    rows=[n*n*g,L*n*g,L*L*g,L*L*up(l*g),L*L*l]
    return C[0]**3*up(sum(comb(4,i)*x*x for i,x in enumerate(rows)))
def many(w,n,index,args,z):
    i,j,a,b,l,m,h=args
    if i not in (2,3):return None
    s,r,f,d=pars(*args)
    if not f or i<s or j<r or not r:return None
    fac=F(rootq)**(j+l-8-s-r)
    if s==1:
        assert i==2 and l==3
        y=triline(w,n,index,args,z)
        if y is None:return None
        return 'triline',scalar(fac*y)
    if s==2 and l==4 and r==4 and i==2:
        return None
    if l==r==3 and s==2:v=tri(index,i)
    elif l==r==4 and s==3:v=four(index)
    elif d:
        if r==1 and s<l:v={(2,3):rev3,(3,4):rev4,(2,4):rev42}[s,l]
        elif s==2 and l==4 and r==2:v=two_by_two
        elif s==2 and r==l-1:v=planar(l)
        elif s==3 and l==4 and r in (2,3):v=rank3(r)
        else:return None
        _,C=norms(index)
        v*=C[0]*up(C[2]**2+C[3]**2) if (s,i)==(2,3) else C[0]**i
    else:return None
    return 'several',scalar(fac*z*v)
if __name__=='__main__':
    for j in (1,3,5,7,8): print('index',j,'post',*map(float,terminal2(j)),'tri',float(tri(j,2)),float(tri(j,3)),'four',float(four(j)))
    print('two dim',float(planar(3)),float(planar(4)),float(rank3(2)),float(rank3(3)))

