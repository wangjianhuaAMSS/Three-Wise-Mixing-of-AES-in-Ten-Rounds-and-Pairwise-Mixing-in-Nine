"""Square the column Gram on a nonzero slice before taking the trace."""
from fractions import Fraction as F
from functools import lru_cache
from pivot_bridge import (o,sb,A,G,Q,B,BP,CAP,THETA,root,scale,
                          DENSE,MULTI,ONE,outer_one)
from local_pure import PURE
q=256
R=A**2
U=PURE**2
M,MP=o.a.bounds
pair=((Q-2)*BP+2*R)/(Q-4)
deg=R*BP
# A nondegenerate basis vector, including a mixed point/character.
error=(R-U)*(2*BP/Q+(2+F(4,Q))*R/(Q-4))

def diag(x):return U*x+error

def trace(walsh):
    # Upper bound on sum D_{a,b} over b at fixed a, including a=0.
    if walsh:
        mean=DENSE+F(6*q*q,Q)*MULTI+F(4*q,Q)*ONE
    else:
        mean=F('.150')/2**40+F(4*q**3,Q)*CAP
    return min(M[2]**2,max(MP[2]**2,Q*(U*mean+error)+2*deg))

def outer2(both):
    # Adjacent flags only; use the original estimates for other flags.
    z=R**2 if both else 1
    same=30*A**8*scale**4
    opposite=84*M[4]**2/Q**2
    near=0
    for walsh,theta in enumerate((B,THETA)):
        sliced=U*theta+(R-U)*pair
        near+=18*min(M[4]**2,sliced*trace(walsh))/Q
    return min(sb.four_outer(2,both),root((same+opposite+near)*z/G**2)/A**4)

def outer1(both):
    z=R if both else 1
    same=20*A**8*scale**6
    opposite=336*M[4]**2/Q**2
    near=F(0)
    for walsh,theta in enumerate((B,THETA)):
        vt=trace(walsh)
        # Conditional on the central star, the two diagonal indices
        # are both uniform over their fibers.
        mixed=diag(CAP)*vt/Q+deg**2/Q
        if walsh:
            native=diag(DENSE)**2+F(6*q**2,Q)*diag(MULTI)**2+F(4*q,Q)*diag(ONE)**2
        else:
            native=diag(F('.150')/2**40)**2+F(4*q**3,Q)*diag(CAP)**2
        native+=2*deg**2/Q
        # One diagonal is exceptional on at most two values.
        size=min(vt,(theta/R if both else 1)*M[2]**2)
        alt=(diag(CAP)*size+2*deg**2)/Q
        other=M[4]**2/Q
        near+=36*(min(other,alt,native)+min(other,alt,mixed))
    return min(outer_one(both),root((same+opposite+near)*z/G**3)/A**4)

def report():
    assert pair>=BP and U<R
    print('square trace fraction, point and Walsh',*(float(trace(x)/M[2]**2) for x in (False,True)))
    for i,fn in enumerate((outer1,outer2),1):
        for both in (False,True):
            old=outer_one(both) if i==1 else sb.four_outer(2,both)
            f=fn(both)
            print('square outer t, both, value, ratio',i,both,float(f),float(f/old))
if __name__=='__main__':report()


def revise(cuts):
    a,b,h=cuts
    a,b,h=a.copy(),b.copy(),h.copy()
    for t,fn in enumerate((outer1,outer2),1):
        # Keep the existing bounds on every other leg.
        if (4,t) in h:
            h[4,t]=min(h[4,t],A**4*fn(True))
            for s in range(5):
                b[s,t,4]=min(b[s,t,4],h[4,t])
                a[s,t,4]=min(a[s,t,4],b[s,t,4])
        for u in range(1,5):
            if (4,t,u) in a:
                a[4,t,u]=min(a[4,t,u],fn(False)*h[u,t])
    return a,b,h

