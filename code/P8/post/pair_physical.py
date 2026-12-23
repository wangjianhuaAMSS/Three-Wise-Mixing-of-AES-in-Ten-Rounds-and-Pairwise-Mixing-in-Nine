"""Weighted character estimates, D2 source, physical hyperplane."""
from gram23 import *
from physical import Y,pairmass,sig as s,norms
import row24,quartic,pairweight as pw
def missing(n,j):
    v=F(0)
    for i in range(5):
        p=sum(comb(i,r)*(-1)**r*comb(4-i,h-r)*k**(h-r)
              for h in (1,2) for r in range(min(i,h)+1))
        v+=comb(4,i)*k**i*abs(F(p,q))**j
    return pairmass(n)*s**j*up(v)
@lru_cache(None)
def whole(n):
    m,x,y=pw.params(n)
    J,R=row24.limits()
    d=maxval(physical()[2])
    return up(q*m)*J+up(q*d*R*(x+y))
def full(n,j):return whole(n)*up(maxval(physical()[2])**(j-2))
def actual(t):
    for u,v in combinations(range(4),2):
        values=[]
        for i in range(4):
            r,h=(i-u)%4,(i-v)%4
            g=(h-r)%4
            x,y=mt[M[r,u],1:]-1,mt[M[h,v],1:]-1
            A=t[1] if g==2 else t[0] if g==1 else t[0].T
            values.append(A[np.ix_(x,y)])
        yield values
def charge(n,t,grid,count=4):
    assert int(t.min())>=0 and int(t.max())*k*k*count<2**63
    base=pw.weight(n,pw.stats(t))/grid
    if count==1:return base
    blocks=list(actual(t))
    return min(base,max(pw.weight(n,pw.stats([sum(g[i] for i in sel) for g in blocks]))/(grid*count)
                        for sel in combinations(range(4),count)))
# qM^T M on each exact D3 output support.
@lru_cache(None)
def kernels():
    d,L=slice_data()
    H=marginal()
    u,v=actions()
    E=64*q
    w=(d+2**18-1)//2**18
    assert E==P0*2**18 and d.max()<2**31
    T=H.sum(0)-H
    assert int(H.max())*4<2**63
    # Bound d including the correction by (d+1)/E.  Compare the
    # positive Gram at centre 1 to the one at centre s=q/Q.
    assert 64*k**3*(s*s-1)<1
    S0=2**41
    A=(d.astype(object)+1)**2*v.astype(object)*P0*S0
    den=E**2*R0*w.astype(object)
    A=np.array((A+den-1)//den,dtype=np.int64)
    # The second weight is the sum of the squared marginal bounds on
    # the other three masks, independently of the chosen missing lane.
    C=T.astype(object)*u.astype(object)*S0
    U=np.array((C+E**2*R0-1)//(E**2*R0),dtype=np.int64)
    # These are also used when a weight covers all four masks together.
    assert min(A.min(),U.min())>0 and max(A.max(),U.max())<2**40
    return A.sum(0),U.sum(0),u.sum(0)
def delta(n):
    return up(F(4*k**3,q))*pairmass(n)*(s*s-1)
@lru_cache(None)
def parts(n,count=4):
    D,T,H=kernels()
    d=up(charge(n,D,2**41,count))+delta(n)
    t=up(charge(n,T,2**41,count))+delta(n)
    l=up(charge(n,(H+1023)//1024,R0//1024,count))+delta(n)
    return d,t,l
def coefficient(n):
    d,t,l=parts(n)
    return d,t,full(n,4),missing(n,4)
def pure(n,count=4):
    d,t,l=parts(n,count)
    return up(quartic.verify(4,2,[d,t,full(n,4),missing(n,4)],quartic.cert[n]))
def three(n):
    l=parts(n,3)[2]
    a=pure(n,3)
    b=up(l*l+whole(n)**2+missing(n,2)**2)
    return up(a*b)
def check():
    for n in (3,4):
        print(n,'D T U V',*map(float,coefficient(n)),'l2',float(parts(n)[2]),flush=True)
        print(n,'j4,3',float(pure(n)),float(three(n)),flush=True)
    print('PASS two active bytes, physical projection')
if __name__=='__main__':check()
