"""Extra partial middle-layer bounds. All tables are upper bounds."""
from collections import Counter
from itertools import product
from math import comb
import repeated_bridge as rb
from repeated_atoms import long,short,MULTI
from bridge_ops import (A,B,BP,CAP,F,G,Q,WALSH_CAP,c,gram_error,
                        pairgain,scale,walsh,root,root_down,schur)
import bridge_ops as o

THETA=F('4e-9')
THETA1=F('5.42e-10')
bL=long(2)/A**2


def four_outer(t,both):
    """Four outside stars against t=1,2 inside stars, normalized by A^4."""
    assert t in (1,2)
    m=o.a.bounds[0]
    n=4-t
    # Counting placements and labels. Half the adjacent patterns share
    # a point coordinate, the other half a Walsh coordinate.
    same=5*comb(4,t)
    adj=3*comb(4,t)*(2**n-2)
    other=5**n*comb(4,t)-same-2*adj
    assert pairgain**2<scale
    z=A**(2*t) if both else F(1)
    eq=same*A**8*scale**(2*n)*z
    opposite=other*m[4]**2*z/Q**2
    near=F(0)
    for theta in (B,THETA):
        val=m[4]**2*z
        if t==1:
            eta=theta if both else F(1)
            val=min(val,eta*A**2*CAP*m[2]**2+2*z*(A**2*BP)**2)
        else:
            val=min(val,z*A**2*theta*m[2]**2)
        near+=adj*val/Q
    return root((eq+opposite+near)/G**n)/A**4


def left_gain(s,k):
    """k=2 or 3 positions transferred on the left. One coarse flag."""
    if s==4:return F(1)
    assert k in (2,3)
    cost=pairgain if k==2 else max(scale,pairgain**2)+gram_error(1)*pairgain
    return min(F(1),root(5*comb(4,s)/G)*cost)


def main_three(s):
    # One joint index, or at least two different axes.
    # Average each all-axis term over its >=4 admissible pairs.
    joint=walsh*left_gain(s,3)
    axes=pairgain**2*left_gain(s,2)
    return 2*A**7*root(4*joint**2+F(6,4)*axes**2)


def remainder(s,u):
    # Exactly one W. E* on 3-u positions on the right, all other
    # middle transfers on the left.
    assert u in (1,2)
    if u==1:return min(rb.leakage_end()*left_gain(s,2),one_remainder(s))
    # When W lies on an axis, one middle site can have the
    # shared component identically zero. Average over >=3 safe sites.
    risk=DENSE+F(6*256**2,Q-1)*MULTI+F(4*256,Q-1)*WALSH_CAP+F(3,Q-2)*BP
    return A**5*root(12*F(4,3)*risk)*left_gain(s,3)


def main_one_three():
    # One uniform-end star, three in the middle. Only the point flag
    # survives at the middle coarse position.
    net=short(1)*short(3)+long(1)*long(3)
    return 4*net/(Q*root_down(G)*A)


def left_partial(T,s,before):
    """Middle t=3. Transfer on one designated middle star.
    Divided by A^(s+1) before or A after the outside layer.
    The same bound holds for every choice rule depending only on
    the middle star set (not on the indices).
    """
    assert s in (2,3)
    rows,cols=Counter(),Counter()
    errors,ecols=Counter(),Counter()
    for x,y,e,n,raw,z in o.r.entries(T,4,s,3):
        tags=[i for i in x+y if i!=5]
        cost=F(1)
        if len(set(tags))==1:
            assert e==0
            b=walsh if tags[0]==0 else scale
            if s==2:
                cost=b**(1+int(before))
            elif before:
                # If the designated index is on an axis, one extra
                # outside coordinate lies in a nonzero slice.
                # Different directions are orthogonal only at the
                # designated middle output. Sum their squared bounds.
                slices=3*THETA if tags[0]==0 else (3*B if tags[0]==4 else B+THETA)
                cost=b*min(pairgain,root(b**2+pairgain**2*slices/A**2))
            else:
                cost=pairgain
            err=pairgain**(1+int(before))
            errors[x]+=err
            ecols[y]+=err
        rows[x]+=cost/16**e
        cols[y]+=cost/16**e
    return min(F(1),(schur(rows,cols)+gram_error(4-s)*schur(errors,ecols))/
               root_down(G**(5-s)))


def right_partial(u):
    """Three middle stars, two transfers. Uniform endpoint.
    Divided by A^(u+2). The omitted site is fixed for each middle star set.
    """
    assert u in (2,3)
    if u==2:
        # For the zero flag the middle site left untransferred
        # distinguishes all possible common variables.
        zero=short(2)*walsh**2/A**2+long(2)*bL**2/A**2
        # If both transferred middle indices are axes, they are on
        # the two different nonshared axes (two assignments). Either
        # outside index determines the other and both are joint.
        def partial(theta,b):
            return b*root((theta/A**2)**2+2*pairgain**4)
        line=partial(THETA1,walsh)+partial(THETA,bL)
    else:
        from repeated_atoms import AXIS
        hi=max(pairgain**2,root(F(3))*bL)
        lo=max(AXIS**2*walsh,AXIS*pairgain**2)
        zero=hi*walsh+4*lo*max(AXIS*walsh,pairgain**2)
        line=THETA/A**2
    # For a fixed pair of star sets, use the analysis map of the
    # middle coarse site and the lower Gram bound.
    return root(comb(4,u)*4*(zero**2+3*line**2/Q+F(1,Q**2))/G)


def update_end(R,H,uniform):
    for t in (1,2):
        R[4,t]=min(R[4,t],four_outer(t,False))
        H[4,t]=min(H[4,t],four_outer(t,True))
    if uniform:H[1,3]=min(H[1,3],main_one_three())


def improved(T,L,Both,R,H,uniform):
    update_end(L,Both,False)
    update_end(R,H,uniform)
    pre,post,End=rb.costs(L,Both,R,H,uniform)
    for s in range(5):
        if uniform:
            for table in (pre,post):
                for u,val in ((1,one(s)),(2,two(s))):
                    table[s,4,u]=min(table[s,4,u],val)
                table[s,4,3]=min(table[s,4,3],main_three(s))
            if s in (2,3):
                f=left_partial(T,s,True)
                g=left_partial(T,s,False)
                for u in (2,3):
                    h=A**(u+3)*right_partial(u)
                    k=s,3,u
                    post[k]=min(post[k],g*h)
                    pre[k]=min(pre[k],f*h,post[k])
        else:
            for u in (1,2):
                for table in (pre,post):
                    table[s,4,u]=min(table[s,4,u],remainder(s,u))
    print('updated pre, uniform end',uniform)
    o.display({(s,u):sum(pre[s,t,u] for t in range(5))
               for s,u in product(range(5),range(1,5))},range(5),range(1,5))
    return pre,post,End


def tables():
    T=c.ranklist(c.make_matrix(),4)
    L,Both=o.legs(T,False,True,True)
    rev=[T[k//625+625*(k%625)] for k in range(625**2)]
    return tuple(improved(T,L,Both,*o.legs(rev,e,True,True),e) for e in (True,False))


# Additional four-star cuts, using the exact action on equality lines.
DENSE=F('.01362')/2**40


def verify_dense():
    from repeated_atoms import projection,sparse
    R=c.make_matrix()
    for T in (R,[R[k//625+625*(k%625)] for k in range(625**2)]):
        bounds={}
        sparse(T,False,True,True,by_size=bounds)
        assert set(bounds)=={2,3,4}
        for v in (0,1,4):
            f=(0,0,0,v)
            h=4-f.count(4)
            bounds[h]=max(bounds[h],sum(projection(T,f,g)
                                    for g in product(range(6),repeat=4)))
        print('joint Walsh caps x 2^40 at h=2,3,4',
              *(float(bounds[h]*2**40) for h in (2,3,4)))
        assert max(bounds[3],bounds[4])<DENSE<MULTI


def swap(s,r,other):
    # r: bound on the product of the assigned right sites (or RMS).
    # other: after removing ONE of them and swapping it with a joint site.
    if s==4:return r
    single=pairgain*other/65536
    return min(r,root(comb(4,s)*( (walsh*r)**2+
                 3*(scale*r+single)**2+(scale*r+root(F(3))*single)**2 )/G))


def one(s):
    if s==4:return 2*(short(1)*short(4)+long(1)*long(4))
    low=short(1)*root(4*255*254*WALSH_CAP**3*rb.peak_square(s))
    return 2*(low+A**5*swap(s,bL**3,bL**2))


def two(s):
    from repeated_atoms import AXIS,ROW4
    from math import factorial
    if s==4:
        # No left label needed. Without two middle axes, the
        # non-single-lane branch has two long joint indices.
        many=root(F(6))*bL**2
        # On one lane, if one external position is joint, use its
        # fixed-lane norm. Otherwise either middle joint index suffices
        # to recover both external axes.
        j=root(ROW4)/A
        few=2*(AXIS*j*walsh**2 + AXIS**2*walsh**3)
        deg=6*walsh**2*pairgain**2
    else:
        many=root(F(12))*swap(s,bL**2,bL)
        deg=6*bL**2*pairgain**2
        count=sum(4*comb(4,k)*factorial(3)//factorial(3-k)*256**(4-k)
                  *WALSH_CAP**(3-k)*BP**k for k in range(4))
        few=root(count*rb.peak_square(s))/A**4
    return root(F(6))*A**6*(many+few+deg)


def one_remainder(s):
    # One star + W. Omit the first two sites on the right.
    # For a joint first site we can swap sites 1 and 3.
    axis=F(3,Q-2)
    short1=F(4*256,Q-1)
    short2=F(6*256**2,Q-1)
    for k in (1,2):
        assert F(256**(2*k),(Q-1)*(Q-2))<=F(256**k,Q-1)
    def moment(n):
        return (DENSE**n+n*(short2*MULTI**n+short1*WALSH_CAP**n+
                         axis*BP**n))/A**(2*n)
    joint=swap(s,root(moment(2)),root(moment(1)))
    bad=root(axis)*pairgain**2*left_gain(s,2)
    return root(F(12))*A**5*(joint+bad)

