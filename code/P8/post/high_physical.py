"""D3 and D4 positive weighted estimates on a single physical equation."""
from physical import *
import row32,row24
from quad import d0,e0
from functools import lru_cache
@lru_cache(None)
def limits(n,i,b):
    g,r,z,c,T,O=block(i,b)
    if (i,b)==(4,2):
        g=min(g,6*individual42())
    if (i,b)==(3,2):assert O<F('316.996')
    return g,r,z,c,T,O
def individual42():
    alpha=F(18,256)
    mass=F(k*k*2**28,Q)
    delta=max(abs(h-mass) for h in (3770,4346))
    p4=F(4**4+126*2**4,256**4)
    return F(1,2**24)*(delta**2/k**2+2*alpha**2*(101*4346-F(3770**2,k))/k)+q*alpha**4*p4**2
def individual41():
    mass=F(k*2**28,Q)
    return F(1,2**24)*(max(mass**2,(45-mass)**2)/k+d0*375+e0*45**2)
def specific(i,b):
    if b+i<5:return G[i][b]/comb(4,b)
    if (i,b)==(4,2):return individual42()
    if (i,b)==(4,1):return individual41()
    return G[i][b]

def penalty(z,t,P):
    v=min(P,t*s/(t-z)) if t>z else P
    return z*v*v-t*(v-s)**2
@lru_cache(None)
def scores32(n):
    E,N,P,m,f=stats(n,3)
    R=Y[3][2]
    H,Z=row32.table()
    c=F(445,2**27)
    j,h,t,tt={2:(349,110,26,12),3:(107,96,160,100),4:(64,94,304,200)}[n]
    # Single-mask diagonal fourth moment and whole weight-two column second moment.
    T=F(t,10**19)
    U=F(tt,10**10)
    v=6*T*E
    z=U*E
    for x,b1,b2,d in Z:
        w=F(x,2**27)
        if d:z+=4*d*penalty(w*w,U,P)
        for i,o,e in zip((b1,b2),H,(10000*j,10000*h)):
            if i:
                a=(R+o*e)*w**3/(1+e*max(0,w-c))
                v+=4*i*penalty(a,T,P)
    return up(v*q),z
@lru_cache(None)
def moments(n,i,b):
    g,r,z,c,T,O=limits(n,i,b)
    E,N,p,m,f=stats(n,i)
    # Upper bounds for sum p d_b and sum p^2 d_b^2
    m1=min(g*m,p*z,s*z+up(E*g*z))
    m2=min(f*g*g,p*g*m1,(s*up(g*z)+g*up(E))**2)
    if (i,b)==(3,2):m2=min(m2,scores32(n)[1])
    return m1,m2

@lru_cache(None)
def height(n,i,b):
    g,r,z,c,T,O=limits(n,i,b)
    h,N,p,m,f=stats(n,i)
    v=norms(n,i,b)[0]*65536
    if (i,b)==(3,2):
        M=F(msum(physical(1)[1]),q)
        Z=physical(1)[1]
        S=F(4*sum(int(x)**2 for x in Z[0].flat)+2*sum(int(x)**2 for x in Z[1].flat),q*q)
        v=min(v,s*up(q*S)+up(O*h))
    if (i,b)==(4,2):
        Z=physical(1)[2]
        S=F(4*sum(int(x)**2 for x in Z[0].flat)+2*sum(int(x)**2 for x in Z[1].flat),q*q)
        v=min(v,s*up(q*S)+up(O*h))
    return v
@lru_cache(None)
def both(n,i,b,c):
    # sqrt(q) || M_c diag(d_b) p ||
    u,v=moments(n,i,b)
    r=limits(n,i,b)[0]
    h,t,z,e,g,o=limits(n,i,c)
    val=min(height(n,i,c)*r,up(o*v))
    if i+c<5:val=min(val,s*up(h)*u)
    return val
@lru_cache(None)
def diag(n,i,b):
    x=min(specific(i,b)*height(n,i,b),both(n,i,b,b))
    if (i,b)==(3,2):x=min(x,scores32(n)[0])
    return x
def gram(n,i,b):return norms(n,i,b)[1]

@lru_cache(None)
def mono(n,i,b):
    u=both(n,i,b,b)
    d=diag(n,i,b)
    if b in (1,2):
        v=gram(n,i,b)
        a=3 if b==1 else 9*k
        u=min(u,up(d*d+F(a,q)*v*v))
    return u
@lru_cache(None)
def coeff(n,i,l,b,c):
    if b==c:return up(mono(n,i,b)*mono(n,l,b))
    return min(up(both(n,i,b,c)*both(n,l,b,c)),up(both(n,i,c,b)*both(n,l,c,b)),
               up(up(mono(n,i,b)*mono(n,l,b)*mono(n,i,c)*mono(n,l,c))))
@lru_cache(None)
def four(n,i,l):
    v={(b,c):coeff(n,i,l,b,c) for b,c in product(supp,repeat=2)}
    def cubic(h,g):
        t=comb(4,h)
        def distinct(i):
            z=up(F(k**(h-1),q))*gram(n,i,h) if h<3 else both(n,i,3,3)
            return z,up(diag(n,i,h)**2+z*z)
        y,r=distinct(i);x,s=distinct(l)
        return up(t*(t-1)*x*y)*v[h,g]+up((t-1)*x*y*up(r*s)*v[g,g])
    def price(a,b,c,d):
        z=min(v[a,b]*v[c,d],v[a,c]*v[b,d],v[a,d]*v[b,c])
        s=sorted((a,b,c,d))
        if s[0]==s[2]<s[3]:z=min(z,cubic(s[0],s[3]))
        return z
    return up(sum(price(*z) for z in product(supp,repeat=4)))
