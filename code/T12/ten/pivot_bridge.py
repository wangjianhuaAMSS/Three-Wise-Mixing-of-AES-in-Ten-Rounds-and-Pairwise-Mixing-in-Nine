"""Ten-round bridge refinements in normalized Walsh and mixed bases."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial
from itertools import product
import split_bridge as sb
import bridge_ops as o
import pivot_atoms as pa
from repeated_atoms import AXIS
from pivot_atoms import A,G,Q,root,root_down,short,ONE,DENSE,MULTI,MIX,PT2
from split_bridge import B,BP,CAP,THETA,THETA1,scale,pairgain,gram_error,schur

bL=root(MULTI)/A
bD=root(DENSE)/A
bW=root(ONE)/A
j=root(pa.H4)/A

def cap_swap(r,other,small=False):
    # Left position has to meet a joint Walsh word on the right.
    freq,mixed,point=(bL,root(MIX)/A,root(PT2)/A) if small else (bW,scale,scale)
    single=pairgain*other/65536
    return min(r,root(((freq*r)**2+3*(mixed*r+single)**2+
                      (point*r+root(F(3))*single)**2)/G))

@lru_cache(None)
def point_peak():
    # Effective peak from Young / Cauchy on the squared point responses.
    high=F(0)
    for h in (1,2,3,4):
        m=pa.nonzero_moment(h,False)
        v=min(F(1,4)+3*pa.p2/4,root(m*pa.d))
        b=(v+F(1,Q-1))/Q
        high+=min(ONE,comb(4,h)*(65536-1)**h*b**2)*b**2
    return high/ONE

def low_peak():
    rest=max(pa.a.m4,pa.p2/F(256*4096))/512+F(2**16,(Q-1)*(Q-2))
    return (point_peak()+4*rest**2)/G

def one(s):
    if s==4:
        return 2*(short(1)*short(4)+A**5*bL**3)
    low=short(1)*root(4*255*254*ONE**3*low_peak())
    # The two disjoint parts of the right input are taken AFTER D5*.
    high=A**5*root(cap_swap(bL**3,bL**2,True)**2+
                   cap_swap(bD**3,bD**2)**2)
    return 2*(low+high)

def two(s):
    # Keep the triangle bound if a left flag is used.
    # s=4 also includes all single-lane cases with >=2 axes here.
    deg=6*(bW if s==4 else bL)**2*pairgain**2
    if s==4:
        # Given the exact middle types, at most three joint pairs are
        # possible with one axis. With four joint indices, at most six.
        many=root(F(6))*bL**2
        few=2*(AXIS*j*bW**2+AXIS**2*bW**3)
    else:
        # Exactly two long joint positions: the left pivot must be
        # short. Otherwise distribute over >=3 admissible assignments.
        many=root(12*cap_swap(bL**2,bL,True)**2+
                  4*cap_swap(bL**2,bL)**2)
        # In this branch the outer inputs are also on one byte lane.
        def low(k):
            count=comb(4,k)*factorial(3)//factorial(3-k)*256**(4-k)
            return count*ONE**(3-k)*BP**k
        few=4*AXIS**2*root(sum(low(k) for k in range(4))*sb.rb.peak_square(0))/A**4
    joined=root(many**2+deg**2) if s==4 else many+deg
    return root(F(6))*A**6*(joined+few)

def main_three(s):
    left=sb.left_gain(s,3)
    other=sb.left_gain(s,2)
    # All axes constrain the three outer indices. Any one of them
    # determines the other two within each of the 54 axis patterns.
    axes=54*pairgain**4*other
    return 2*A**7*(2*bW*left+axes)

def remainder(s,u):
    # One nonconstant coarse factor. One or two transferred sites.
    axis=F(3,Q-2)
    def moment(n):
        return (DENSE**n+n*(F(6*256**2,Q-1)*MULTI**n+
                  F(4*256,Q-1)*ONE**n+axis*BP**n))/A**(2*n)
    if u==2:
        return A**6*root(16*moment(1))*sb.left_gain(s,3)
    r=root(moment(2))
    joint=r if s==4 else cap_swap(r,root(moment(1)))
    bad=root(axis)*pairgain**2*sb.left_gain(s,2)
    return min(sb.remainder(s,u),root(F(12))*A**5*(joint+bad))

def mid_right(u):
    if u==2:
        zero=short(2)*bW**2/A**2+bL**3
        line=sum(b*root((theta/A**2)**2+2*pairgain**4)
                 for theta,b in ((THETA1,bW),(THETA,bL)))
    else:
        hi=max(pairgain**2,root(F(3))*bL)
        lo=max(AXIS**2*bW,AXIS*pairgain**2)
        zero=hi*bW+4*lo*max(AXIS*bW,pairgain**2)
        line=THETA/A**2
    return root(comb(4,u)*4*(zero**2+3*line**2/Q+F(1,Q**2))/G)

def mid_left(T,s,before):
    # Separate the same-tag blocks. Until a designated transfer is
    # applied, exclude zero indices in every star.
    rows,cols=Counter(),Counter()
    for x,y,e,n,raw,z in o.r.entries(T,4,s,3):
        tags=[i for i in x+y if i!=5]
        if len(set(tags))==1:continue
        rows[x]+=F(1,16**e)
        cols[y]+=F(1,16**e)
    mixed=schur(rows,cols)
    if s==2:
        # For fixed two untransferred middle indices, at most two
        # different outer pairs can contribute.
        mult=root(F(2*(4 if before else 1)))
        same=mult*(scale**(1+int(before))+
                   gram_error(2)*pairgain**(1+int(before)))
    else:
        if before:return sb.left_partial(T,s,True)
        same=2*pairgain
    return min(sb.left_partial(T,s,before),(mixed+same)/root_down(G**(5-s)))

def outer_one(both):
    # One star, two equal flags and one adjacent flag.
    m=o.a.bounds[0]
    z=A**2 if both else F(1)
    same=20*A**8*scale**6*z
    opposite=(500-20-144)*m[4]**2*z/Q**2
    near=F(0)
    for theta,cap in ((B,F('.150')/2**40),(THETA,DENSE)):
        ordinary=cap+(F(4*256**3,Q)*CAP+F(2,Q)*BP)
        # Two possible majority tags. Average over the free coordinate
        # in its natural basis or in the complementary basis.
        old=min(m[4]**2*z,(theta if both else F(1))*A**2*CAP*m[2]**2+
                2*z*(A**2*BP)**2)/Q
        mixed=CAP*ordinary+F(1,Q)*BP**2
        native=cap**2+F(4*256**3,Q)*CAP**2+F(2,Q)*BP**2
        if theta==THETA:
            native=cap**2+F(6*256**2,Q)*MULTI**2+F(4*256,Q)*ONE**2+F(2,Q)*BP**2
        near+=36*(min(old,z*A**2*theta*mixed)+min(old,z*A**2*theta*native))
    return root((same+opposite+near)/G**3)/A**4


def outer_three_two():
    # Three outer stars, two middle stars, uniform endpoint.
    zero=short(3)*short(2)/A**5+bL**3
    # One line among the middle flags, or two identical lines.
    part=(THETA1*bW+THETA*bL)/A**2
    others=root(THETA)/A*max(root(THETA)*scale/A,pairgain**2)
    both=zero**2+F(3,Q)*(2*part**2+others**2)+F(15,Q**2)
    return root(24*both)/G


def free_right(T):
    # Two exterior and three interior stars, no uniform-end condition.
    # Omit one interior transfer. Global degeneracy permits the
    # analysis-to-synthesis error at the two exterior flags.
    rows=[Counter(),Counter()]
    cols=[Counter(),Counter()]
    for x,y,e,n,raw,z in o.r.entries(T,4,2,3):
        tags=[i for i in x+y if i!=5]
        ordinary=err=F(1)
        if len(set(tags))==1:
            assert e==0
            ordinary=scale**3
            err=pairgain**3
        elif o.r.redundant(tags):
            assert e==4
            gain=root(THETA if 0 in tags else B)/A
            ordinary=gain*max(scale*gain,pairgain**2)
            err=F(1)
        else:
            assert e==8
            err=F(0)
        for q,b in enumerate((ordinary,err)):
            rows[q][x]+=b/16**e
            cols[q][y]+=b/16**e
    return (schur(rows[0],cols[0])+gram_error(2)*schur(rows[1],cols[1]))/root_down(G**3)


def improved(T,L,Both,R,H,uniform):
    for X,Y in ((L,Both),(R,H)):
        X[4,1]=min(X[4,1],outer_one(False))
        Y[4,1]=min(Y[4,1],outer_one(True))
    if uniform:
        H[3,2]=min(H[3,2],A**2*outer_three_two())
        H[1,3]=min(H[1,3],4*(short(1)*short(3)+A**4*bL**2)/(Q*root_down(G)*A))
    pre,post,end=sb.improved(T,L,Both,R,H,uniform)
    for s in range(5):
        for u in (1,2,3) if uniform else (1,2):
            val=(one,two,main_three)[u-1](s) if uniform else remainder(s,u)
            # one, two and remainder assume a single prescribed
            # coarse site. main_three already counts all placements.
            if s<4 and u<3:val*=root(F(4,4-s))
            for leg in (pre,post):
                leg[s,4,u]=min(leg[s,4,u],val)
        if s in (2,3):
            f=mid_left(T,s,True)
            g=mid_left(T,s,False)
            for u in ((2,3) if uniform else (2,)):
                h=A**(u+3)*(mid_right(u) if uniform else free_right(T))
                k=s,3,u
                post[k]=min(post[k],g*h)
                pre[k]=min(pre[k],f*h,post[k])
            print('pivot left',s,float(f),float(g))
    return pre,post,end


def tables():
    T=o.c.ranklist(o.c.make_matrix(),4)
    L,Both=o.legs(T,False,True,True)
    rev=[T[k//625+625*(k%625)] for k in range(625**2)]
    return tuple(improved(T,L,Both,*o.legs(rev,e,True,True),e) for e in (True,False))

