"""Dual mask prices with three or four middle words, all of them free."""
from mask_moments import *
from itertools import permutations
from supportline import root3
from math import prod,factorial
@lru_cache(None)
def table(l):
    assert l==3 or l==4
    v={():F('.06646' if l==3 else '.004136')}
    for h in range(1,5):v[(1,)*h]=support(l,h)
    R={i:4*x[1] for i,x in enumerate(same(),2)}
    delta=F(1,256**3)
    tau=sig**4*(1-F(k*k,b*b))
    r4,B4,r3,t3,t4,_=one()[:6]
    U=up(1020*B4)
    V=U+same()[0][0]/6
    T=peaks()[4]
    c=peaks()[3]
    Z=two()[0]
    if l==4:
        v[3,]=t4
        v[2,]=t4+4*sig**2*t3/b
        v[2,1]=v[2,]+T*V
        v[3,1]=t4+c**2*V
        a2,a3,a4=peaks()[:3]
        L=a2*a2+k*a3*a3
        v[2,1,1]=v[2,]+2*T*V+L*same()[1][0]/4
        v[2,1,1,1]=v[2,]+3*T*V+3*L*same()[1][0]/4+(a3*a3+k*a4*a4)*same()[2][0]
        v[2,2]=R[2]*Z
        for u in (3,4):
            for i in range(2,u+1):v[(2,)*i+(1,)*(u-i)]=R[u]*fourth()
    else:
        v[2,]=t3
        v[2,1]=t3+c*V
        v[2,2]=two()[1]*R[2]
        for u in (3,4):
            for i in range(1,u+1):
                peak=[0,one()[6],two()[1],26**2,26**2][i]
                v[(2,)*i+(1,)*(u-i)]=peak*R[u]
    w={}
    for a,g in v.items():
        key=(0,)*(4-len(a))+tuple(sorted(a))
        w[key]=g*len(set(permutations(key)))*prod(comb(l,t) for t in a)/b**sum(a)
    return w

@lru_cache(None)
def pat(l):
    return list(combinations_with_replacement(range(l),4))
@lru_cache(None)
def contains(r,s):
    return sum(prod(comb(a,c) for a,c in zip(s,y)) for y in set(permutations(r)))
def price(l,c):
    C=table(l)
    assert len(c)==len(C) and min(c)>=0 and c[0]>0
    E=[(r,F(v,sum(c))/g) for (r,g),v in zip(C.items(),c) if v]
    return {s:sum(x*contains(r,s) for r,x in E) for s in pat(l)}
def claim(l,c):
    u=price(l,c)
    return [min(v for s,v in u.items() if sum(s)==z) for z in range(4*(l-1)+1)]
if __name__=='__main__':
    for l in (3,4):
        print(l,[(r,float(v)) for r,v in table(l).items()])

