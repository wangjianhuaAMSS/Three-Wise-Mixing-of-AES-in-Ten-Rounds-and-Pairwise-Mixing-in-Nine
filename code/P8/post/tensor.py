"""All orientations, tensor norms on the nonzero labels of weight at least two."""
import startdual,major,events
from byte import *
from pathlib import Path
here=Path(__file__).resolve().parent
caps={(0,0):('.572','.00185','.0000108'),
      (0,1):('.495','.00213','.0000133'),
      (1,0):('.113','.000180','.000000555'),
      (1,1):('.152','.000544','.00000321')}
sharper={(0,0):('.228677','.000361275','.000000722'),
         (0,1):('.149338','.000235384','.000000762'),
         (1,0):('.092806','.000059114','.000000041'),
         (1,1):('.088250','.000192389','.000000737')}
S=2**18
def forward(f,p):
    if f:
        X=[list(map(int,z.split())) for z in (here/'dual.txt').read_text().splitlines()]
        assert [(i,j) for i,j,*_ in X]==[t for t in startdual.orbits for _ in range(2)]
        assert all(0<w<=2960 and all(0<x<=k*k*w**i for i,x in enumerate(h,2)) for u,v,*h,w in X)
        data=[(i,j,h[p-2]) for i,j,*h,w in X]
    else:
        X=[list(map(int,z.split())) for z in (here.parent/'four/pair_gram.txt').read_text().splitlines()]
        data=[(i,j,x) for i,j,r,side,t,v,x,w in X if r==p]
    assert len(data)==14
    return F(max(x for i,j,x in data if i==j)+5*max(x for i,j,x in data if i!=j),S**p)

def transposed(f,p):
    X=[list(map(int,z.split())) for z in (here/'major.txt').read_text().splitlines()]
    assert [tuple(x[:3]) for x in X]==list(product((0,1),(0,4),range(6)))
    assert all(len(r)==6 and min(r[3:])>0 for r in X)
    return F(max(sum(z[p+1] for z in X if z[:2]==[f,s]) for s in (0,4)),S**p)

def verify():
    if '--full' in sys.argv:
        assert startdual.run()==(here/'dual.txt').read_text()
        print('PASS direct dual products',flush=True)
        assert major.save(major.allrows(0)+major.allrows(1))==(here/'major.txt').read_text()
        print('PASS PSD comparison',flush=True)
    for f,adj in product(range(2),repeat=2):
        if f!=adj:
            E=events.event_bounds(f,adj)
            assert sum(E)<F('.000702' if f else '.000694')
            if f:assert all(x<F(y) for x,y in zip(E,('.000000238','.000135361','.0005163','.00004918')))
        for p in (2,3,4):
            v=(transposed if adj else forward)(f,p)
            if f==adj==1:
                h=F(('.002086','2.464e-7','5.140e-11')[p-2])
            else:
                h=F('9.514')**2*F('.000702' if f!=adj else '.001801')**(p-1)
            print('f adj p D2 heavy total',f,adj,p,*map(float,(v,h,v+h)),flush=True)
            assert v+h<F(sharper[f,adj][p-2])<F(caps[f,adj][p-2])
    print('PASS all twelve large-label tensor bounds')
if __name__=='__main__':verify()
