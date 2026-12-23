"""Proper projections for the four marked outputs of two input words."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'four'))
from conv import *
from functools import lru_cache
R=31
sig=F(q,Q)

@lru_cache(None)
def grid():
    A=blocks()
    for i,row in A.items():
        assert all(z>=F('0.00006')*Z*N for z,h in row)
        if abs(i)==2:assert all(z>=F('.002')*Z*N for z,h in row)
        cap=ceil(N*F('.000262')*Z)
        if i==3:A[i]=[(min(z,cap),h) for z,h in row]
    return A
@lru_cache(None)
def dot(i,j,r,c):
    A=grid()
    X=A[-2 if i==2 and r==1 else i]
    Y=A[-2 if j==2 and r==1 else j]
    s=t=0
    x,u=X[0];y,v=Y[0]
    w=k**r;z=0
    while w>0 and min(x,y)>c:
        l=min(u,v,w)
        z+=l*(x-c)*(y-c)
        w-=l;u-=l;v-=l
        if not w:break
        if not u:s+=1;x,u=X[s]
        if not v:t+=1;y,v=Y[t]
    return F(z,Z**2)

@lru_cache(None)
def density(d,t):
    if d:theta=[F('.1283')/N]*4
    else:
        theta=[0]
        for i,v,l in [(1,'.000264','.1283'),(2,'.000694','.002'),(3,'.010193','.00006')]:
            extra=F(q,Q**2)*min(4157,sum(comb(4,j)*k**j*F('.1283') for j in range(1,5-i)))
            theta.append((F(v)+extra/F(l))/N)
    d4=N*F('.00001925')
    def bound(rate):
        c=ceil(rate*Z)
        R0=R if d else F('29.34')
        h=2*F(c,Z)*R0
        if c<d4*Z:
            if d:return F(10**20)
            # Each character separately uniform, no independence assumed.
            # Count the full-full pairs once, the mixed pairs both ways.
            Rsmall=13+4*k*F('.1283')*(Q-k**4)*q/Q**2
            h+=(d4-F(c,Z))*(R0+Rsmall)
        for g in range(t,5):
            for i,j in product(range(1,min(g,3)+1),repeat=2):
                r=i+j-g
                if r<0:continue
                h+=min(theta[i],theta[j])*comb(4-t,g-t)*comb(g,i)*comb(i,r)*dot(i,j,r,c)
        return h*q/(S*R)
    return min(bound(u) for u in [F(0),d4,F('.005'),F('.01'),F('.02')])

def compute():
    result={}
    for d in (0,1):
        L=[0]+[density(d,t) for t in range(1,5)]
        print('density',d,*map(float,L))
        m3=F(3138584439992,2**41)
        j1=F('2.15')-4*m3+6*F('1.1283')-3
        small3=two.mass4()[0]/q+sig**4*6*k*k/q
        small4=F('13.25')**2*(up(F('.00000125'))+sig*up(F(4*k,q)))**2+sig**4*4*k/q
        dense={2:[j23(),F('.001790')],3:[small3,F('.000061'),F('.000022')],
               4:[small4,F('.0000064'),F('.0000111'),F('.0000008')]}
        prices=[(1+root4(L[4]*j1))**4]
        for n,seq in dense.items():
            p=[1,F('9.169')-1,F('4.819')-1,F('2.499')-1]
            h=sum(L[5-n+i]*x*p[i]**2 for i,x in enumerate(seq))
            prices.append((sig+root4(h))**4)
        print('four prices',*map(float,prices))
        for n in (0,1):
            v=S*R*(prices[0] if n else max(prices))
            target=F([['188.88','169.11'],['765.22','351.15']][d][n])*283**2*31
            lim=F([["7.560e-11","6.386e-11"],["1.395e-10","9.529e-11"]][d][n])
            assert v<lim**2*q**3<target
            result[n,d]=lim
            print(d,n,float(up(v)/65536**3),float(v/target))
    print("PASS all proper projections of the two-source four-marked component")
    return result
if __name__=='__main__':compute()
