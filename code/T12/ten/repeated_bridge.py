"""Keep the common support in the middle layers of the ten-round bound."""
from itertools import product
from math import comb,factorial
import bridge_ops as o
import support_bridge as old
from bridge_ops import F,A,c,root,display,G,Q,walsh,pairgain,scale
from repeated_atoms import long,short,m4,p2,MULTI

def outer(t):
    # Reverse a 4 -> t block and leave its t stars untransferred.
    # Opposite coarse flags give a flat marginal. For the adjacent
    # flags use the one-site bound, or the two-site bound if t=1.
    assert t in (1,2)
    S=o.a.bounds[0]
    n=4-t
    same=5*comb(4,t)
    adjacent=comb(4,t)*6*(2**n-2)
    other=comb(4,t)*5**n-same-adjacent
    part=S[4]**2/Q
    if t==1:part=min(part,A**2*o.BP*S[2]**2/Q)
    return root((same*A**8*pairgain**(2*n)+adjacent*part+
                 other*S[4]**2/Q**2)/G**n)/A**4

def left(s,b):
    if s==4:return F(1)
    return min(F(1),root(comb(4,s)*(walsh**2+
        3*(scale+root(F(1,Q))/b)**2+(scale+root(F(3,Q))/b)**2)/G))

def peak_square(s):
    # Peak of E* e_x, for a Walsh x with just one joint byte.
    assert s<4
    point=(F(1,4)+3*p2/4+F(1,Q-1))/Q
    rest=max(m4,p2/F(256*4096))/512+F(2**16,(Q-1)*(Q-2))
    return comb(4,s)*(point**2+4*rest**2)/G

def one_end(s):
    if s==4:return A**5
    low=short(1)*root(4*255*254*o.WALSH_CAP**3*peak_square(s))
    l=long(2)/A**2
    high=A**5*l**3*left(s,l)
    return 2*(low+high)

def leakage_end():
    # One star and one nonconstant coarse position on the right. Each
    # type of nonzero Walsh index is separately uniform in squared mass.
    joint=F(4*256,Q-1)
    deg=F(3,Q-2)
    assert F(4*256**2,(Q-1)*(Q-2))<=joint
    pair=MULTI**2+2*joint*o.WALSH_CAP**2+2*deg*o.BP**2
    return A**3*root(12*pair)

def two_end(s):
    l=long(2)/A**2
    # >=2 joint long positions. Choose two for the right and one for
    # the left. At most one degenerate middle position in this branch.
    many=root(F(12))*l**2*left(s,l)
    # Two or more degenerate middle sites outside one common lane.
    degenerate=6*l**2*pairgain**2
    if s==4:
        # No left flag to project onto. Use the original short case.
        from repeated_atoms import AXIS
        few=4*AXIS**2*walsh**2
        degenerate=6*walsh**2*pairgain**2
    else:
        # All sites in one common byte lane. k different axis zeros
        # give k independent scalar conditions for k <= 3.
        count=sum(4*comb(4,k)*factorial(3)//factorial(3-k)*256**(4-k)
                  *o.WALSH_CAP**(3-k)*o.BP**k for k in range(4))
        few=root(count*peak_square(s))/A**4
    return root(F(6))*A**6*(many+few+degenerate)

def costs(X,B,R,H,uniform):
    for t in (1,2):
        X[4,t]=min(X[4,t],outer(t))
        R[4,t]=min(R[4,t],outer(t))
    ran=range(int(uniform),5)
    End={(u,t):A**u*H[u,t] for u,t in product(ran,range(5))}
    pre={}
    post={}
    for s,u in product(range(5),ran):
        for t in range(5):
            x=A**u*min(X[s,t]*H[u,t],B[s,t]*R[u,t])
            y=End[u,t]
            if uniform and t==4:
                y=min(y,o.full_middle(s,u))
                if u<=2:y=min(y,old.allocate(s,u))
                if u==1:y=min(y,one_end(s))
                if u==2:y=min(y,two_end(s))
            if not uniform and u==1 and t==4:y=min(y,leakage_end())
            pre[s,t,u]=min(x,y)
            post[s,t,u]=y
    for name,table in [('pre',pre),('post',post)]:
        print('path sum',name,'uniform end',uniform)
        display({(s,u):sum(table[s,t,u] for t in range(5))
                 for s,u in product(range(5),ran)},range(5),ran)
    return pre,post,End

def tables():
    T=c.ranklist(c.make_matrix(),4)
    X,B=o.legs(T,False,True,True)
    rev=[T[z//625+625*(z%625)] for z in range(625**2)]
    return tuple(costs(X,B,*o.legs(rev,end,True,True),end)
                 for end in (True,False))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    tables()
