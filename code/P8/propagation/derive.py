"""Sum the three nonnegative estimates from scratch. Each cell has TV units 2^-128."""
from first import first
from high import high,types,multiplicity,shapes
from low import low
from caps8 import base,q,F,Path,sys,json,T,Z,J
import plan, check_sums
from math import ceil

file=base/'propagation'/'bounds.json'
def rounded(v):
    assert v>=0 and isinstance(v,F)
    d=2**88
    u=F(ceil(v*d),d)
    assert v<=u<v+F(1,d)
    return str(u)

def run():
    check_sums.check()
    assert tuple(types)==plan.types
    assert len(T)==140 and len(Z)==164 and len(J)==28
    assert all(z>=0 for z in (*T.values(),*Z.values(),*J.values()))
    for (i,t),num in multiplicity.items():
        assert plan.gamma[t]**2*q**4>=multiplicity[0,t]*(q-1)**t
    result={}
    for (w,n),scheme in plan.cases.items():
        hh,_=high(w,n,scheme)
        parts=[low(w,n,scheme),hh,first(w,n,scheme)]
        assert all(set(a)==set(types) for a in parts)
        cells=[[rounded(2**29*plan.gamma[t]*a[i,t]) for i,t in types] for a in parts]
        result[f'{w},{n}']=cells
        print(w,n,'full support, i = 1,2,3,4',*[float(sum(F(v[j]) for v in cells)) for j,(_,t) in enumerate(types) if t==4 and types[j][0]],flush=True)
    print('graph terms before omission of zeros',len(shapes()),flush=True)
    return result
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    v=run()
    if '--generate' in sys.argv:file.write_text(json.dumps(v,indent=1)+'\n')
    assert v==json.loads(file.read_text())
    print('PASS 420 weighted cells, 3 paths x 10 inputs x 14 types')
