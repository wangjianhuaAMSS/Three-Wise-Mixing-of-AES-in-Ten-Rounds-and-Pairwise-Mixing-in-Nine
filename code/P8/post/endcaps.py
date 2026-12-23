"""Use only the checked terminal profile. Indices 0..7 alternate one and many. 8 is unweighted."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from math import isqrt
import json
file=Path(__file__).resolve().parent/'end.json'
records=tuple(tuple(map(F,x)) for x in json.loads(file.read_text()))
assert len(records)==9 and all(len(x)==(13 if j%2 else 20) and min(x)>0 for j,x in enumerate(records))
def sqrt(x):
    a=F(x);d=2**230
    n=isqrt(a.numerator*d*d//a.denominator)
    return F(n+int(n*n*a.denominator<a.numerator*d*d),d)
def nu(j):return records[j][0]
def peak(j):return records[j][1]
def v(j,m):return records[j][2*m]
def u(j,m):return records[j][2*m+1]
def pair(j):return records[j][10:13]
def lam(a,b,c):
    # norm of a symmetric comparison matrix [[a,c],[c,b]]
    return (a+b+sqrt((a-b)**2+4*c*c))/2
def post(j,Y,V):
    assert 0<=V<=Y
    a,b,c=pair(j)
    t=min(Y*Y/2,V*V)
    return sqrt(min(lam(a,b,c)*Y*Y,b*Y*Y+max(a-b,0)*V*V+2*c*sqrt(t*(Y*Y-t))))
def joint(a,b,Y,V):
    assert 0<=V<=Y and a>=0 and b>=0
    if a*a*Y*Y<=(a*a+b*b)*V*V:return sqrt(a*a+b*b)*Y
    return a*V+b*sqrt(Y*Y-V*V)
def combine(j,L,M,X,Y,G,J,V):
    assert j%2==0 and 0<=V<=Y and min(L,M,X,Y,G,J,V)>=0
    w,m,c,s,g,r,h=records[j][13:]
    xy=min(L*M,w*X*Y,X*joint(m,c,Y,V))
    xj=min(L*G,s*X*J)
    yj=min(M*G,h*Y*J,J*joint(g,r,Y,V))
    s0=L*L+M*M+G*G+2*(xy+xj+yj)
    return sqrt(s0)

