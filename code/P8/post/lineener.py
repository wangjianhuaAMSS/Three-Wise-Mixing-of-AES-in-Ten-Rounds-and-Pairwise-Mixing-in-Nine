"""Reverse two-byte column lengths, with the three-byte part separated."""
from hyperslice import *
import json
raw=here/'lineener.json'
def rebuild():
    assert B**2*4*66**4+4*64**2*16320*66**3<2**53
    T=backpair.rebuild(0).reshape(2,k,k,5)
    assert T.min()>=0 and T.max()<2**44
    X=T[:,:,:,1:].sum(3)
    assert np.array_equal(X[1],X[1].T)
    d=(X<<14)
    y,z=masses(0)
    m=(4*k+6*k*k)*2**26
    x=d-z[:2].sum(1)-m
    assert z.min()>0 and x.min()>0
    return [int(d.max()),int(y.sum(1).max()),int(x.max())]
def get():
    v=json.loads(raw.read_text())
    assert len(v)==3 and all(0<x<A for x in v)
    return [F(x,A) for x in v]
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    if '--generate' in sys.argv:raw.write_text(json.dumps(rebuild())+'\n')
    if '--full' in sys.argv:assert rebuild()==json.loads(raw.read_text())
    print('D2 column, D3 and D4',*map(float,get()))
    print('PASS dual forward two-byte column energies')

