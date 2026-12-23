"""Apply the pure-column contraction at the recovery step."""
from fractions import Fraction as F
from math import comb
import cross_prefix as cp
import open_site as osite
from open_site import pb,ft,lt,A,G,Q,root,bW,pairgain
from pivot_bridge import sb,scale,DENSE,MULTI,ONE,BP,cap_swap

def record(energies):
    def save(single,F3,point,same,different):
        local=(root(3*point)+cp.angle*root(F3))**2/(1-F(6,Q))
        pair=min(F3,2*local+3*same+6*different)
        energies[single]=F3,pair
    return save

def left(energy,pair):
    r=cp.PURE/A
    w=[4*r**(2*(3-j))/(4-j) for j in range(4)]
    m=max(w[2]-w[1],(w[3]-w[1])/3)
    assert m>0 and all(x<=w[1]+comb(j,2)*m for j,x in enumerate(w))
    # Non-pure everywhere is a separate summand. The same linear
    # majorant also pays for 6*m times the squared norm on that summand.
    # Cauchy on the two pieces with weights 1 and 6*m.
    e=w[1]*energy+6*m*pair
    return min(root(energy),root(e)+root(pair),root(e*(1+1/(w[1]+6*m))))

def remainder(s,u):
    if u==2:return pb.remainder(s,u)
    assert u==1
    axis=F(3,Q-2)
    def moment(n):
        return (DENSE**n+n*(F(6*256**2,Q-1)*MULTI**n+
                    F(4*256,Q-1)*ONE**n+axis*BP**n))/A**(2*n)
    r=root(moment(2))
    joint=r if s==4 else cap_swap(r,root(moment(1)))
    # If the first index is axial, at least one transferred index
    # is joint except for <= 6 values of the joint coarse frequency.
    bad=root(axis*pairgain**2*bW**2+F(6,cp.v.D)*pairgain**4)*sb.left_gain(s,2)
    return min(pb.remainder(s,u),root(F(12))*A**5*(joint+bad))

def cuts(tables):
    main=osite.restrict(tables)
    pre,post,end=tables[1]
    leak=pre.copy(),post.copy(),end
    for s in range(5):
        for tab in leak[:2]:
            tab[s,4,1]=min(tab[s,4,1],remainder(s,1)*(1 if s==4 else root(F(4,4-s))))
    return main,leak

def propagate(vec,tables,main,energy,bridge):
    pre,post,end=tables
    x=vec[0][0][4]
    assert x**2>=A**8*energy[0]
    p=pre.copy()
    cost=A**4*root(20/G)*scale*left(*energy)
    for u in range(1,5 if main else 4):
        p[4,3,u]=min(p[4,3,u],cost*end[u,3]/x)
    body=ft.propagate(vec[:1],(p,post,end),main,bridge)
    other=ft.propagate(vec[1:],tables,main,bridge)
    return [a+b for a,b in zip(body,other)]

