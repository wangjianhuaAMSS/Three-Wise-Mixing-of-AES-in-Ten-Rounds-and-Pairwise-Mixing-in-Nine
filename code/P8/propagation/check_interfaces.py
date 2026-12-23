"""Check constants copied from local inequalities, assumptions on domains and rounding.
Individual bounds are derived by the programs in prefix, dense, double, four and post.
These tests catch wrong permutations of weight classes and changes of normalization.
"""
from fractions import Fraction as F
from itertools import product
import basic as b, caps8 as c
import low, high, start, plan
import hyperheavy, hyperpair, linesmall, physline, aggregate, low43, tensor, byte, backone

def check():
    assert b.q==byte.q==2**32 and b.Q==b.q-1 and b.rootq**2==b.q
    assert b.N==F('9.514') and b.H==4157 and b.G==76800
    assert b.delta==F('.1283') and b.delta2==F('.01125')
    assert b.LINE[1:]==byte.LINE and b.sharper==tensor.sharper
    assert c.low43==low43.limit and c.phys==physline.limit
    assert c.pair==hyperpair.limit and c.heavy==hyperheavy.limit
    assert {i:tuple(map(F,z)) for i,z in c.sparse.items()}==linesmall.limit
    assert (c.total4,c.row4,c.col4,c.row42,c.col42,c.positiveHS)==aggregate.limits
    assert b.LINE[2]+F(b.sharper[1,0][0])<F('1.329')
    assert b.LINE[2]+F(b.sharper[1,1][0])<F('1.368')
    assert c.power=={2:F('.002086'),3:F('2.464e-7'),4:F('5.140e-11')}
    assert c.unit=={3:F('.06646'),4:F('.004136')}
    assert all(backone.support(l,4)<c.sphere[l] for l in (3,4))
    assert all(0<w<=1 for weights in plan.weights for w in weights)
    assert all(low.weight(k,i,t)==(8 if t<4 else 4+int(i>=2))
               for k in plan.cases.values() for i,t in plan.types)
    assert all(c.E.nu(i)<=b.N for i in range(9))
    # Decomposing the left norm in the last line of FIRST divides by precisely
    # the same quantity that the actual one-step bound multiplies back in.
    for (i,t),(j,v) in product(high.types, repeat=2):
        if i==0 or j not in (1,2):continue
        for (_,_,s,f),scale in low.step_terms(i,t,j,v):
            if s!=1:continue
            index=low.weight(2,i,t)
            C=b.outer(i,f,index)[2]
            assert scale>0 and 0<C<=c.E.nu(index)*b.up(b.delta**(i-1))
            assert C<=c.E.nu(index)*b.up(b.delta)**(i-1)
    sizes={}
    for w,n in plan.cases:
        for j,v in high.types:
            full=c.read(w,n,j,v)
            if w==1 and j>0 and v<4:assert not full
            if not full:continue
            for r,d in product(range(1,j),range(2)):
                key=f'{w}{n}{j}{v}{r}{d}'
                small=c.read(w,n,j,v,r,d)
                assert 0<=small<=full
                sizes[key]=small
    assert sizes==c.Z
    assert len(c.T)==140 and set(c.J)=={f'{key}{n}{j}' for key in 'dhf'
             for n in range(1,5) for j in (3,4)}|{f'p{n}' for n in range(1,5)}
    assert len(start.first3)==len(start.first4)==4
    assert all(len(v)==3 and 0<=v[2]<=v[1] and v[0]>=0 for v in c.readpair.values())
    print('PASS propagation constants, directions, 164 restrictions and common last-step factors')

if __name__=='__main__':
    if not __debug__:raise RuntimeError
    check()
