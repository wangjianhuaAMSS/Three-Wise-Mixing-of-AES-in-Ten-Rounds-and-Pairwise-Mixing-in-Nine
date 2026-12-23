"""Pair correlations of weight-one ordinary source columns on one physical axis."""
from events import *
from itertools import combinations_with_replacement
sig=F(q,Q)
def inputs():
    P,L=at(0,0)
    G=P.T@P//1024
    assert (G*1024==P.T@P).all() and G.max()==130
    assert all(np.array_equal(np.roll(L,j,0),np.roll(L,-j,1)) for j in range(4))
    shift=mt[L,1:]-1
    args=[P]+[P[:,x] for x in shift[0]]
    for i,j in combinations_with_replacement(range(4),2):
        args.append(np.prod([G[np.ix_(row[i],row[j])] for row in shift[1:]],axis=0))
    return ' '.join(map(str,np.concatenate([x.ravel() for x in args])))
def moments():
    raw=list(map(int,(here/'front_axis.txt').read_text().split()))
    assert len(raw)==3 and min(raw)>0
    t,u,v=(F(z,2**i) for z,i in zip(raw,[62,88,80]))
    rho=F(130,128**2)
    d=F(65,128**2)
    r=b*(3121*d+375*(rho-d))
    return r*(u+4*sig**2*t/b),r*v
if __name__=='__main__':
    if '--full' in sys.argv:assert run('front_axis',inputs())==(here/'front_axis.txt').read_text()
    print('double and triple',*map(float,moments()))
    print('PASS physical one-axis conditional moments')

