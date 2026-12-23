"""Rank and orthogonality of the two adjacent lists of frequency types.
Arguments refer to the product basis before the last central projection.
"""
from collections import Counter
from itertools import product
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial
from linked_bridge import (pb,ft,lt,A,G,Q,root,bW,pairgain,ONE,BP,
                           cap_swap,osite,sb)
from pivot_bridge import bL,bD,AXIS,j,short,THETA,THETA1,low_peak
from fourth import root_down
r=lt.fraction
p=pairgain

@lru_cache(None)
def patterns(t,u):
    # 0 denotes a joint index, 1..3 the three nonzero axes.
    # The remaining 8-t-u indices are zero. A full direction is
    # nonzero, so it has at most 3 zeros across all eight positions.
    m=t+u-5
    assert m in (1,2)
    pairs=[]
    for x in product(range(4),repeat=t):
        c=t-x.count(0)
        for y in product(range(4),repeat=u):
            e=u-y.count(0)
            if c+e<2*m:continue
            if max(x.count(i)+y.count(i) for i in (1,2,3))>m:continue
            pairs.append((x,y,c,e))
    return pairs

def schur(edges):
    # A common weight for columns having the same multiplicity pattern.
    # Maximize over every row/column within a group at each product.
    def group(x):
        return (x[0]==0 if len(x)==3 else False,
                tuple(sorted(x.count(i) for i in range(1,4))))
    def compress(rev):
        d={}
        for x,y,z in edges:
            if rev:x,y=y,x
            d.setdefault(x,Counter())[group(y)]+=z
        return set((group(x),tuple(sorted(a.items()))) for x,a in d.items())
    mat,rev=compress(False),compress(True)
    def step(m,v):
        ans=Counter()
        for i,row in m:
            ans[i]=max(ans[i],sum(z*v[k] for k,z in row))
        return ans
    v={x:F(1) for x,row in rev}
    bounds=[]
    for _ in range(6):
        b=step(rev,step(mat,v))
        bounds.append(max(b[y]/v[y] for y in v))
        v=b
    return root(min(bounds))

def atom(t,u,c,e,first,single):
    m=t+u-5
    k=c+e
    assert k>=2*m
    # If m=1, any two different axes imply that every joint
    # frequency has support equal to the union of all supports.
    b=bW if single or m==2 else bL
    joint,axis=(j,AXIS) if single else (r,F(1))
    if k==2*m:
        # Keep one joint frequency at each end if available.
        # With all axes at one end a second raw index suffices:
        # t=4,u=3 needs two axes in distinct directions among the
        # omitted constraints, or a third frequency if necessary.
        if e<u:ext=joint*b**(u-e-1)*p**e
        elif m==1:ext=axis**2*p**(u-2)
        else:
            # e=3, c=1. Choose an exterior pivot on a different
            # axis from the sole central axis. Two others determine it.
            assert e==u==3 and c==1
            ext=axis**2*p
        if t==3:
            # The untransferred column is prescribed.
            mid=b**(2-c)*p**c if first==0 else b
        elif c<t:mid=b**(t-c-1)*p**c
        else:
            assert m==2 and e==0
            mid=p**2
        return mid*ext
    # At least 2*m+1 axes. Every one of the indices determines all.
    ext=min(([axis*p**(e-1)*b**(u-e)] if e else [])+
            ([joint*p**e*b**(u-e-1)] if e<u else []))
    if t==3:
        mid=p**(c-int(first!=0))*b**(2-c+int(first!=0))
    elif c:mid=p**(c-1)*b**(t-c)
    else:mid=b**(t-1)
    return ext*mid

@lru_cache(None)
def high(t,u,single=False):
    C={}
    def value(c,e,i):
        key=(c,e,i)
        if key not in C:C[key]=atom(t,u,c,e,i,single)
        return C[key]
    entries=[(x,y,value(c,e,x[0])) for x,y,c,e in patterns(t,u)]
    return schur(entries)

@lru_cache(None)
def two(s):
    if s==4:
        # No left coarse projection. At least two long central joints
        # for e=0, at least three for e=1, outside a common lane.
        large=root(6*r**4+2*r**2)*bL**2+high(4,2)
        # Retain two central indices, including at least one joint.
        # At most one axis across the six sites in the first term.
        small=(AXIS*j*bW)**2+high(4,2,True)
        # All central columns have been transferred. Sum over the
        # four lanes without assuming that their images are orthogonal.
        return min(lt.two(s),root(6)*A**6*(large+4*small))
    # Multi-lane, at most one axis across both ends.
    a=cap_swap(bL**2,bL,True)
    b=cap_swap(bL**2,bL)
    few=root(r**4*(12*a**2+4*b**2)+4*r**2*b**2)
    many=high(4,2)
    # A single common lane. Count exact exterior axes as well.
    def term(k,e):
        ways=comb(4,k)*comb(2,e)*factorial(3)//factorial(3-k-e)
        return ways*256**(4-k-e)*ONE**(3-k)*BP**k
    def single(e):
        f=sum(term(k,e) for k in range(4-e))
        return (j**(2-e)*AXIS**e)**2*f
    low=4*root(sum(single(e) for e in range(3))*sb.rb.peak_square(0))/A**4
    return min(lt.two(s),root(F(6))*A**6*(few+many+low))

@lru_cache(None)
def main_three(s):
    # At most three axes. A terminal basis index is classified by
    # its number e of exterior axes before applying its contraction.
    a=sb.left_gain(s,3)
    b=sb.left_gain(s,2)
    # e<=1 for arbitrary central types; e=2 with a long joint pivot.
    # Four choices, made after the transfer on the three exterior sites.
    main=2*a*max(r**2*bW,r*bL)
    # e=2 with no long joint. Only a single common lane is possible.
    low=2*a*bW*4*j*AXIS**2
    # e=3 requires c=0 here. Any two central indices determine all.
    axes=12*b*bW*(bL+4*AXIS**3*bW)
    # The e<=2 and e=3 initial subspaces are orthogonal.
    return min(lt.main_three(s),2*A**7*(root((main+low)**2+axes**2)+high(4,3)))

one=lt.one

@lru_cache(None)
def open_three():
    # Zero flag, one raw central index, three exterior stars.
    # At most one axis on six sites.
    # On e=0, c=0/1 pivot a long exterior joint. A transferred
    # central joint always exists. With e=1 both central transfers
    # are joint and at least one has multi-byte support.
    large=root((root(3)*bL*r**2*bW)**2+(2*bL**2*r)**2)
    small=root((j**2*bW*AXIS*bW)**2+(j*AXIS*bW*j*bW)**2)
    return large+high(3,3)+2*(small+high(3,3,True))

def open_line(b,theta):
    # The nonzero common direction is shared at all five sites.
    def weight(x,y):
        c,e=sum(int(i!=0) for i in x),sum(int(i!=0) for i in y)
        if c+e==0:return b*r*theta/A**2
        if e==2:ext=p
        elif e==1:ext=p*r
        else:ext=b*r
        if x[0] and c+e==1:mid=b
        else:mid=b**(2-c+int(x[0]!=0))*p**(c-int(x[0]!=0))
        return ext*mid
    options=[]
    for a in product(range(3),repeat=5):
        if max(a.count(1),a.count(2))>1:continue
        x,y=a[:3],a[3:]
        options.append((x,y,weight(x,y)))
    return schur(options)

@lru_cache(None)
def right(u):
    if u==2:
        zero2=(short(2)*bW**2/A**2)**2+(r*bL**3)**2
        line2=open_line(bW,THETA1)**2+open_line(bL,THETA)**2
    else:
        assert u==3
        zero2=open_three()**2
        line2=(THETA/A**2)**2
    return root(comb(4,u)*4*(zero2+3*line2/Q+F(1,Q**2))/G)


def revise(main):
    pre,post,end=main
    cuts=pre.copy(),post.copy(),end
    for u,fun in ((2,two),(3,main_three)):
        for s in range(5):
            v=fun(s)
            if s<4 and u==2:v*=root(F(4,4-s))
            for table in cuts[:2]:
                table[s,4,u]=min(table[s,4,u],v)
    T=pb.o.c.ranklist(pb.o.c.make_matrix(),4)
    for s in (2,3):
        for first,tab in zip((True,False),cuts[:2]):
            left=pb.mid_left(T,s,first)
            for u in (2,3):
                tab[s,3,u]=min(tab[s,3,u],left*right(u)*A**(3+u))
        for u in (2,3):
            cuts[0][s,3,u]=min(cuts[0][s,3,u],cuts[1][s,3,u])
    return cuts


def five(t,u,b,theta):
    # One common direction with three known zeros. Two other
    # directions have two zeros each. Every site has nonzero common value.
    assert (t,u) in ((2,3),(3,2))
    edges=[]
    for f in product(range(3),repeat=5):
        if max(f.count(1),f.count(2))>1:continue
        x,y=f[:t],f[t:]
        c,e=t-x.count(0),u-y.count(0)
        # With no axial position, the two-site side uses one slice.
        # The three-site side uses one slice and one atom.
        if c+e==0:val=r*b*theta/A**2
        else:
            # >=1 axis means that a joint frequency recovers all.
            # With both axes any index suffices.
            def side(n,h,exterior):
                if h and c+e==2:
                    return p**(h-1)*b**(n-h)
                return (r if exterior else 1)*p**h*b**(n-h-1)
            val=side(t,c,False)*side(u,e,True)
        edges.append((x,y,val))
    return schur(edges)

def end23(t,u):
    # All central and exterior sites transferred, normalized by A^(t+u).
    zero=short(3)*short(2)/A**5+r*bL**3
    line=sum(five(t,u,b,theta) for b,theta in ((bW,THETA1),(bL,THETA)))
    if t==3:
        return root(24*(zero**2+3*line**2/Q+F(1,Q**2))/G)
    # Two identical middle lines. An axial exterior frequency fixes
    # one of three complementary coordinates. No fiber factor remains.
    g=root(THETA)/A
    both2=(r*pb.scale*g**2)**2+6*g**6/Q
    return root(24*(zero**2+3*(2*line**2+both2)/Q+F(15,Q**2)))/G

def tighten_ends(main):
    a,b,h=main
    T=pb.o.c.ranklist(pb.o.c.make_matrix(),4)
    before=pb.o.mixed(T,pb.o.representations(T),3,2,False,True,True)[0]
    for t,u,x in [(3,2,end23(3,2)),(2,3,end23(2,3)),(3,3,right(3))]:
        y=A**(t+u)*x
        print('joined all transfers t,u,value,ratio',t,u,float(x),float(y/h[u,t]))
        h[u,t]=min(h[u,t],y)
        for s in range(5):
            b[s,t,u]=min(b[s,t,u],y)
            factor=before if (s,t)==(3,2) else 1
            a[s,t,u]=min(a[s,t,u],factor*y)
    return a,b,h

