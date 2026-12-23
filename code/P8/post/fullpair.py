"""Residual after removing the tensor products of the support means."""
import gradstats as gs
from gradstats import sg,dg,mean,summaries,root,weight,dev,F,up,comb,lru_cache
from fullprice import claim
from functools import reduce
from itertools import product
import numpy as np
def conv(*xs):return reduce(np.convolve,xs)
def power(x,d):return conv(*([x]*d)) if d else np.array([F(1)],dtype=object)
def cols(f):
    return np.array([f(h) for h in (4,3,2,1)],dtype=object)
@lru_cache(None)
def parts(n,l):
    U,E=weight(n)
    m=cols(lambda h:max(mean(i,h) for i in sg))
    c=cols(lambda h:max(abs(mean(i,h)) for i in dg))
    v=cols(lambda h:summaries(h)[1])
    assert min(m)>=0
    B=cols(lambda h:root(gs.value(n,'b',h,l),l))
    W=cols(gs.hs)
    R=l*E*conv(power(m,l-1),W)
    out=[R]
    for d in range(2,l+1):
        z=cols(lambda h:root(gs.value(n,'c',h,d),d))
        y=cols(lambda h:root(dev(h,n,d),d))
        out.append(comb(l,d)*conv(power(m,l-d),power(z,d)+2*power(y,d)))
    out.append(5*(power(B,l)+2*U*power(v,l)+U*power(c,l)))
    return out
@lru_cache(None)
def polynomial(n,l):
    return sum(parts(n,l))
def cost(n,l,shares):
    price=claim(l,shares)
    H=polynomial(n,l)[:len(price)]
    assert len(H)==len(price) and min(price)>0 and min(H)>=0
    return up(sum(x/y for x,y in zip(H,price)))

