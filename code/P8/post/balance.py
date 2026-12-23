"""One common Cauchy inequality on the complete and shortened frequency patterns."""
import fullpair as fp
import fullprice as pr
import laneevent as le
from laneevent import F,up,lru_cache,comb,mb,here
from collections import Counter
import json
def singled(s,d):return not s[-2] and s[-1]<d

@lru_cache(None)
def table(a):
    R=({r:v[()] for r,v in mb.bounds(4).items()} if not a else mb.estimates(4)[a])
    out=Counter()
    for r,v in R.items():
        key=(r.count(1),r.count(2),r.count(0),comb(r.count(0),3))
        out[key]+=v
    return out

def total(n,V,Y,Z):
    # V and Y are the reciprocal coefficient choices for the back and the front;
    # Z has the same scaling as Y. The verification uses no floating point.
    assert n in [3,4]
    d=len(Z)
    assert 1<=d<=4
    H=pr.table(4)
    assert len(V)==len(H) and len(Y)==13 and all(len(row)==4 for row in Z)
    assert all(type(x) is int and x>=0 for x in V+Y+sum(Z,[])) and min(Y)>0
    v=[F(x,2**36) for x in V]
    y=[F(x,2**80) for x in Y]
    z=[[F(x,2**80) for x in a] for a in Z]
    p=sum(x*h for x,h in zip(v,H.values()))
    for s in pr.pat(4):
        if singled(s,d):continue
        u=sum(x*pr.contains(r,s) for r,x in zip(H,v))
        assert u>0
        y[sum(s)]=max(y[sum(s)],1/u)
    q=sum(x*w for x,w in zip(y,fp.polynomial(n,4)))
    for a,row in enumerate(z):
        p+=sum(h/(y[a]+sum(x*b for x,b in zip(r,row))) for r,h in table(a).items())
        q+=sum(x*b for x,b in zip(row,le.excess(n,a)))
    return up(p*q)
def bound(n,l):
    sol=json.loads((here/'pair.json').read_text())
    if l==3:return fp.cost(n,l,sol[str(n)+'3'])
    assert l==4
    return total(n,*sol[str(n)+'4'])
if __name__=='__main__':
    for n in (3,4):
        for l in (3,4):print(n,l,float(bound(n,l)))
