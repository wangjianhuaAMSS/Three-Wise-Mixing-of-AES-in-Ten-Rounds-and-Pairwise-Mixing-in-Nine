"""Complete joint estimates after summing over a label supported on one byte."""
import json
import fullabs,fullhigh,shortproof,balance,meanback
from cosets import F,lru_cache,here,ceil
@lru_cache(None)
def components(n,l):
    assert l in (3,4) and n in range(1,5)
    return (fullabs.missing(n,l),shortproof.limit(l) if n==4 else F(0),
            meanback.bound(n,l) if n>=3 else F(0),balance.bound(n,l) if n>=3 else F(0),
            fullhigh.bound(n,l))
def total(n,l):return sum(components(n,l))
def rounded(n,l):
    return F(ceil(total(n,l)*10**12),10**12)
def results():return {str(n)+str(l):str(rounded(n,l)) for l in (3,4) for n in (1,2,3,4)}
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    meanback.check()
    for l in (3,4):
        for n in range(1,5):
            t=components(n,l)
            assert min(t)>=0
            print('n,l',n,l,'absent D1 mean residual high total',*(float(x) for x in t),float(rounded(n,l)),flush=True)
    assert results()==json.loads((here/'joint-full.json').read_text())
    print('PASS all eight full dimension joint bounds')
