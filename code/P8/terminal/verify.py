"""Exact conversion from three sets of 140 lengths to P8 and nine rounds."""
from fractions import Fraction as F
from math import comb, isqrt
from pathlib import Path
import json, sys
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'post'))
from plan import general,thin,cases,types,weights

q=2**32
pi=[F(comb(4,h)*255**h,q-1) for h in range(1,5)]
# Strict upper limits in units of 2^-128, using the same weights for all inputs.
limits={(1,1):'28.35',(1,2):'34.74',(1,3):'43.16',(1,4):'51.96',
        (2,0):'12.99',(2,1):'10',(3,0):'.340',(3,1):'.300',
        (4,0):'.00387',(4,1):'.00372'}

def ceil(x,scale):
    return F(-((-x.numerator*scale)//x.denominator),scale)

def upper_sqrt(x):
    assert x>=0
    d=10**20
    z=F(isqrt(x.numerator*d*d//x.denominator),d)
    if z*z<x:z+=F(1,d)
    assert z*z>=x and z>=0
    return z

def summary(rows):
    assert len(rows)==3 and all(len(v)==len(types)==14 for v in rows)
    assert all(F(z)>=0 for v in rows for z in v)
    x={tp:sum(F(v[j]) for v in rows) for j,tp in enumerate(types)}
    R=sum(upper_sqrt(sum(x[i,t]**2 for i in range(t+1))) for t in range(1,4))
    H=sum(x[0,t] for t in range(1,4))
    Y=upper_sqrt(sum(x[i,4]**2 for i in range(2,5)))
    return R,H,x[1,4],Y

def minimum(c0,c1,c2):
    v=min(c0,c0+c1+c2)
    if c2>0 and 0 < -c1 < 2*c2:v=min(v,c0-c1*c1/(4*c2))
    return v

def check(data,o,u,target):
    R,H,B,Y=data
    assert all(z>=0 for z in data) and target>R+H
    assert sum(pi)==1 and all(0<x<=1 for x in o+u) and o[-1]==u[-1]==1
    b=[1/x-1 for x in o]
    c=[1/x-1 for x in u]
    p=sum(a*x for a,x in zip(pi,b))
    r=sum(a*x for a,x in zip(pi,c))
    assert 0<r<1
    a=1/(1-r)
    assert all(x>=a*(3+9*r)*y for x,y in zip(b,c))
    c0=1+3*a*r+a*(57*r*r+256*r**3+256*r**4)+4*p
    c1=6*p+36*a*r*r
    c2=-(1+3*a*r)+(1+p)/4+3*a*r*r+2*p
    den=B*B+Y*Y/a
    t=target-R
    margin=minimum(t*t-den*c0,-2*t*H-den*c1,H*H-den*c2)
    assert margin>0
    return margin

def decimal(x):
    y,s=x,0
    while y.denominator!=1:
        y*=10
        s+=1
        assert s<=80
    v=str(y.numerator).zfill(s+1)
    return v[:-s]+'.'+v[-s:] if s else v

def nine():
    for (w,n),t in limits.items():
        assert F(t)<(thin if n==1 else general)[w-1]
    assert all(x<=y for x,y in zip(thin,general))
    for m,row in [(1,thin),(2,general)]:
        b1,b2=F(130,128**2),F(134,128**3)
        a,b,c,d=row
        assert d>0 and c>=d and b-2*c+d>=0 and 3*b-3*c+d>=a
        t=d+(c-d)*4*b1**m+(b-2*c+d)*6*b2**m
        print('m = 1' if m==1 else 'm >= 2','upper',t,'=',decimal(t))
        assert t<F(1,32)

def main():
    if not __debug__:raise RuntimeError('Run without -O.')
    obj=json.loads((base/'propagation'/'bounds.json').read_text())
    assert len(obj)==10 and set(obj)=={f'{w},{n}' for w,n in cases}
    assert limits.keys()==cases.keys() and set(cases.values())=={2}
    o,u=weights[4:6]
    print('w n R H B Y target lower_bound_on_quadratic_margin')
    for key,t in limits.items():
        data=summary(obj['%s,%s'%key])
        step=10**{1:4,2:4,3:6,4:8}[key[0]]
        data=[ceil(z,step) for z in data]
        margin=check(data,o,u,F(t))
        m=F((margin*10**13).__floor__(),10**13)
        assert m>0
        print(*key,*map(decimal,data),t,decimal(m))
    nine()
    print('PASS 10 exact quadratic tests, both P8 rows and the nine-round bound.')
if __name__=='__main__':main()
