"""Factorial moments of zero bytes for the common weight-one output."""
from backone import *
from math import prod
@lru_cache(None)
def moments(j,r):
    # Three middle words, [j+3,r] code. Every axis present.
    assert (j,r) in [(4,3),(3,2),(3,3)]
    h0=F('.06646') if r==3 else support(3,4)
    W=fourth()
    V=one()[6]
    t=one()[3]
    Z,M2=two()
    Zp=Z-F(511,65536)*(sig**2*(1-F(1,256**2)))**2
    gs=[0,V,M2,F(26)**2,F(26)**2]
    ms=[0,one()[7],Zp,W,W]
    if r==2:
        v=[0,V*W,low_pair(),gs[3]*W,gs[4]*W]
        return [h0]+[F(1020*comb(4,h)*j**h,256**h)*v[h] for h in range(1,5)]
    out=[h0]
    for h in range(1,9):
        v=F(0)
        for a0 in range(5):
            for m in range(5-a0):
                if a0+2*m!=h:continue
                u=a0+m
                # m axes with two zero constraints, a0 with one.
                if m==0:
                    z=support(3,u)
                elif a0==0 and m==1:z=t
                elif a0==1 and m==1:z=t+1020*peaks()[3]*(Zp+sig**4/256)
                else:
                    small=ms[u] if not a0 else (Z if u==2 else W)
                    z=1020*gs[m]*small
                v+=comb(4,u)*comb(u,m)*j**a0*comb(j,2)**m*z
        out.append(v/256**h)
    return out
def W(j,t,r=None):
    if r is None:r=j-1
    c=moments(j,r)
    assert len(t)<=len(c) and min(t)>=0 and t[0]>0 and min(c)>0
    return {4*j-z:sum(t)/sum(comb(z,i)*F(x,c[i]) for i,x in enumerate(t)) for z in range(len(c))}
if __name__=='__main__':
    for j,r in [(3,2),(4,3),(3,3)]:print(j,r,*map(float,moments(j,r)))

