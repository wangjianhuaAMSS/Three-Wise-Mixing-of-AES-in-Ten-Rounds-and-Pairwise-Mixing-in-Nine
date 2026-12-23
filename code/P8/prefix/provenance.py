"""Match every four-round length to a computed certificate before propagation.

All comparisons below are on rational squared lengths. For each target use
the general estimate, or one of the 22 special estimates. The accompanying
table reports ratios only for readability. No numerical input is taken from it.
"""
import sys, json, importlib.util, math
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent
sys.path[:0]=[str(base/d) for d in ('prefix','dense','double','four')]
import prefix_profile as generic
import three_sources, shared, twomarked, check as dense
import one, conv
q,Q=generic.q,generic.Q
assert Path(dense.__file__).resolve()==base/'dense'/'check.py'
spec=importlib.util.spec_from_file_location('two_column_checks',base/'double'/'check.py')
double=importlib.util.module_from_spec(spec)
spec.loader.exec_module(double)

def special():
    result={}
    def add(key,group,z):
        assert key not in result and isinstance(z,F) and z>=0
        result[key]=(group,z)
    dense.table()
    dense.three(dense.events3())
    dense.cert()
    for n,d in [(3,F('.000262')),(4,F('.00001925'))]:
        add((1,n,1,4),'dense',4*q**3*F('9.514')**2*d/Q**3)
    for n,W in ((1,shared.n1()),(2,shared.n2())):
        add((1,n,2,4),'shared',6*q*W/Q**2)
    for n,z in twomarked.check().items():
        add((1,n,2,4),'twomarked',z)
    for (n,j),z in double.main().items():
        add((2,n,j,3),'double',z)
    scores={n:three_sources.bound(n,L) for n,L in three_sources.masses().items()}
    for n in (0,1):
        A=scores[1] if n else max(scores.values())
        add((3,n,2,2),'three_sources',6*A**2/q**3)
    for (n,j),W in one.verify().items():
        assert j in (3,4)
        add((1,n,j,4),'one',W*(F(4,Q) if j==3 else F(1,q)))
    for n,D in conv.verify().items():
        add((2,n,4,4),'conv',D/q**3)
    assert Counter(method for method,_ in result.values())==dict(
        dense=2,shared=2,twomarked=2,double=4,three_sources=2,one=8,conv=2)
    return result

def ratio(square,target):
    if not target:
        assert square==0
        return 'exact-zero'
    unit=10**12
    value=math.ceil(unit*square/target**2)
    assert 0<=value<=unit and square<=F(value,unit)*target**2
    return f'{value//unit}.{value%unit:012d}'

def derive():
    extra=special()
    thresholds=json.loads((here/'target.json').read_text())
    assert len(thresholds)==len(generic.groups)==10 and len(generic.types)==14
    table=['w n i t  method          upper_ratio_of_squares']
    out={}
    for w,n in generic.groups:
        goals=list(map(F,thresholds[f'{w},{n}']))
        assert len(goals)==14 and min(goals)>=0
        for (i,t),goal in zip(generic.types,goals):
            key=(w,n,i,t)
            assert key not in out
            common=generic.bound(*key)
            assert common>=0
            if common<=goal:
                assert key not in extra
                method,square,value='general',common**2,common
            else:
                method,square=extra.pop(key)
                # Adopt the published rational threshold only after proving it.
                assert 0<=square<=goal**2,(key,method)
                value=goal
                if method in ('one','conv'):
                    value=min(value,generic.up(square))
            assert 0<=square<=value**2<=goal**2
            out[key]=value
            table.append(f'{w} {n} {i} {t}  {method:15} {ratio(square,goal)}')
    assert not extra and len(out)==140
    return out,'\n'.join(table)+'\n'

def verified():
    values,report=derive()
    assert report==(here/'coverage.txt').read_text()
    return values

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O.')
    V=verified()
    print('PASS 140 of 140 measured against their own targets, 118 general, 12 special, 8 one-source and 2 two-source.')
