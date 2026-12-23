"""Middle-layer estimates that use the exact nonzero Walsh directions."""
from fractions import Fraction as F
from itertools import product
from math import comb
import bridge_ops as o
from bridge_ops import c,Q,A,G,scale,walsh,pairgain,root,display

def allocate(s,u):
    # One chosen left position has a nondegenerate frequency coming
    # from the right. In a different basis discard its physical equality
    # part, paying the small projection of the character onto that part.
    assert u in (1,2)
    def left(swap):
        if s==4:return F(1)
        line=scale+root(F(1,Q))/swap
        point=scale+root(F(3,Q))/swap
        return min(F(1),root(comb(4,s)*(walsh**2+3*line**2+point**2)/G))
    if u==1:
        g=walsh**3*left(walsh)
    else:
        # With at most one degenerate, choose a triple of good positions.
        # With 2,3 degeneracies any good position determines the other
        # three. When swapping choose another good, or one of three bad.
        g=root(4*(walsh**2*left(walsh))**2+
               6*(walsh*pairgain**2*left(walsh))**2+
               4*(pairgain**3*left(pairgain))**2)
    return A**(4+u)*root(F(comb(4,u)))*g

def tables():
    T=c.ranklist(c.make_matrix(),4)
    X,B=o.legs(T,False,True)
    rev=[T[z//625+625*(z%625)] for z in range(625**2)]
    R,H=o.legs(rev,True,True)
    End={(u,t):A**u*H[u,t] for u,t in product(range(1,5),range(5))}
    pre={}
    post={}
    for s,u in product(range(5),range(1,5)):
        for t in range(5):
            x=A**u*min(X[s,t]*H[u,t],B[s,t]*R[u,t])
            y=End[u,t]
            if t==4:
                y=min(y,o.full_middle(s,u))
                if u<=2:y=min(y,allocate(s,u))
            pre[s,t,u]=min(x,y)
            post[s,t,u]=y
    for name,table in [('pre',pre),('post',post)]:
        print('path sum',name)
        display({(s,u):sum(table[s,t,u] for t in range(5))
                 for s,u in product(range(5),range(1,5))},range(5),range(1,5))
    print('t=4 by s,u')
    display({(s,u):post[s,4,u] for s,u in product(range(5),range(1,5))},range(5),range(1,5))
    return pre,post,End

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    tables()
