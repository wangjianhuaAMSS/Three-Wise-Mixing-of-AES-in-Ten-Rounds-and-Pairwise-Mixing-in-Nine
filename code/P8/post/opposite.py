"""Fourth centered moment in the dual forward orientation with a weight-one input."""
from events import *
def inputs():
    P,L=at(1,0)
    assert np.array_equal(at(1,1)[0],P.T)
    # For any common nonzero scaling of column indices, the rows are permuted.
    rows=sorted(map(bytes,P))
    assert len(set(rows))==k
    for j in range(1,b):assert sorted(map(bytes,P[:,mt[j,1:]-1]))==rows
    assert L.min()>0
    I=np.tile(np.arange(k),(3,1))
    H=mt[np.array(inv)[1:,None],np.arange(1,b)]-1
    return ' '.join(map(str,np.concatenate([t.ravel() for t in [P,I,H,P.T]])))
out=here/'opposite.txt'
@lru_cache(None)
def cap():
    s=F(q,Q)
    Y=[list(map(int,x.split())) for x in out.read_text().splitlines()]
    assert len(Y)==k and all(len(r)==2 and min(r)>0 for r in Y)
    return max(F(x-4*s*y,2**60) for x,y in Y)+6*s*s*(s+F('.1283'))-3*s**3
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    v=inputs()
    if '--generate' in sys.argv:out.write_text(run('back_four',v))
    if '--full' in sys.argv:assert run('back_four',v)==out.read_text()
    print('dual forward centered fourth',float(cap()))
    assert cap()<F('.18362')
    print('PASS dual forward single input')

