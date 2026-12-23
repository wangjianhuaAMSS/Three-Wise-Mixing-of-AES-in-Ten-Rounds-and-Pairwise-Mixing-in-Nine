"""One nonconstant type mean and one terminal star."""
from fractions import Fraction as F
from functools import lru_cache
import linked_bridge as lb
from linked_bridge import A,Q,G,root,ft,pb,lt,bW,pairgain
from pivot_bridge import DENSE,MULTI,ONE,BP,cap_swap,sb
from axis_join import r

# Rejected test norm: a joint type mean, or a star in B_loc.
small=root(F(144,(Q-1)*(Q-2))+12*F(12,Q)*(lt.loss/2)**2)

def three():
    # 12 choices of terminal positions, 4 middle positions.
    return A**4*bW*root(F(48,G)*(F(6,Q*(Q-1))+F(1,Q**2)))

@lru_cache(None)
def remainder(s,u):
    if u!=1:return lb.remainder(s,u)
    def moment(n):
        return (DENSE**n+n*(F(6*256**2,Q-1)*MULTI**n+
                    F(4*256,Q-1)*ONE**n+F(3,Q-2)*BP**n))/A**(2*n)
    # Joint star starts in the column pure space. Retain the
    # original allocation proof, before taking any other minimum.
    joint=root(moment(2))
    if s<4:joint=cap_swap(joint,root(moment(1)))
    # y is axial, so there cannot be three middle axes.
    joint+=root(F(3,Q-2))*pairgain*bW*sb.left_gain(s,2)
    # Two distinct endpoint axes. Any joint recovers all. At most
    # one middle frequency can be axial (it also recovers all).
    axis=(DENSE**3+F(6*256**2,Q-1)*MULTI**3+F(4*256,Q-1)*ONE**3+
              F(3,Q-1)*BP*ONE**2)/A**6
    # The retained middle index recovers x,y for FIXED axis directions.
    # Its six possible direction assignments need not give orthogonal
    # images. Charge Cauchy on the six orthogonal endpoint inputs.
    return min(lb.remainder(s,u),root(12)*A**5*root((r*joint)**2+6*axis))

def revise(rem):
    a,b,h=(m.copy() for m in rem)
    x=three()
    print('axis mean norm rejected and t=3,4 ratios',float(small),
          float(x/h[1,3]),float(remainder(0,1)/lb.remainder(0,1)))
    h[1,3]=min(h[1,3],x)
    T=pb.o.c.ranklist(pb.o.c.make_matrix(),4)
    left3=pb.o.mixed(T,pb.o.representations(T),3,3,False,True,True)[0]
    a[3,3,1]=min(a[3,3,1],left3*x)
    for s in range(5):
        factor=root(F(4,4-s)) if s<4 else 1
        for table in (a,b):
            table[s,4,1]=min(table[s,4,1],factor*remainder(s,1))
            table[s,3,1]=min(table[s,3,1],x)
        a[4,3,1]=min(a[4,3,1],root(20/G)*pb.scale*x)
    return a,b,h

