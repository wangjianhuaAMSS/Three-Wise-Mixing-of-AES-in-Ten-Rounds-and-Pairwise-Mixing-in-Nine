"""D1 labels on the graph with four middle words and three free outer words."""
from fullprice import F,comb,b,k,permutations,prod,lru_cache,up,pat,contains
import backone as bk, fullabs as fa, fullhigh as fh, fullpair as fp, meanfront as mf, shortfront as sf
from collections import Counter
from pathlib import Path
import json
here=Path(__file__).parent
@lru_cache(None)
def caps():
    W=4*bk.same()[2][1]
    p,q=bk.one()[6:]
    r,s=bk.two()
    v={():bk.support(4,4)}
    for h,z in enumerate((q,r,bk.fourth(),bk.fourth()),1):v[(1,)*h]=z*W
    v[2,]=p*p*W
    v[2,2]=s*s*W
    return {(0,)*(4-len(r))+r:x*len(set(permutations((0,)*(4-len(r))+r)))*prod(comb(3,z) for z in r)/b**sum(r) for r,x in v.items()}
@lru_cache(None)
def one():
    s=(3,)*4
    A=sf.batch(3,[s])[s]
    assert A.min()>=0 and sum(A.diagonal())==A.sum()
    out=Counter()
    for row,t in zip(sf.expansion(3),A.diagonal()):
        out[tuple(sorted(map(int,row)))]+=F(256*int(t),sf.scl**3*sf.W0)
    return out
@lru_cache(None)
def missing(n):
    *main,x=fa.pieces(n,3)
    return fa.sig*(sum(main)+x*F(10,6))
@lru_cache(None)
def moments(n,t):
    return sum(fh.term(n,h,3,t) for h in range(max(5-n,3),5))
def cost(w):
    assert len(w)==len(caps()) and min(w)>=0 and w[0] and all(type(x) is int for x in w)
    return {s:sum(F(x,sum(w))*contains(r,s)/c for (r,c),x in zip(caps().items(),w)) for s in pat(3)}
def groups(n):
    param=json.loads((here/'low43.json').read_text())
    keys=pat(3)
    short=mean=rest=0
    if n==4:
        C=cost(param['0'])
        short=up(sum(one()[s]/C[s] for s in keys))
    if n>=3:
        C=cost(param['m'+str(n)])
        mean=up(fp.weight(n)[0]*sum(mf.raw(3)[s]/C[s] for s in keys))
        C=cost(param['r'+str(n)])
        rest=up(sum(x/min(C[s] for s in keys if sum(s)==i) for i,x in enumerate(fp.polynomial(n,3)[:9])))
    w,d=param[str(n)]
    C=cost(w)
    assert d and all(0<int(t)<=64 and type(x) is int and x>0 for t,x in d.items())
    z=[(F(int(t),64),F(x,sum(d.values()))) for t,x in d.items()]
    H=up(1/min(C[s]*sum(x*t**sum(s)/moments(n,t)**2 for t,x in z) for s in keys))
    return missing(n),short,mean,rest,H
limit=[None,F('.042831'),F('.111127'),F('.256818'),F('.387103')]
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    for n in range(1,5):
        c=groups(n)
        print(n,'missing short mean remainder high total',*map(float,c),float(sum(c)),flush=True)
        assert min(c)>=0 and sum(c)<limit[n]
    print('PASS four joint lengths on the [7,3] hyperplane')
