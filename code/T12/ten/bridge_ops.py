"""Genuine triple propagation through three consecutive two-round layers.
Tables use rational upper bounds from axis_blocks. Run with assertions.
"""
from collections import Counter
from fractions import Fraction as F
from math import comb,log2
from itertools import product
import axis_blocks as a
from axis_blocks import (BP,A,B,G,Q,c,r,root,P,schur,pairgain,
                         gram_error,representations)
from axis_atoms import BRIDGE_CAP as CAP, WALSH_CAP
from fourth import root_down
from optimize import positive
scale=root(CAP)/A
walsh=root(WALSH_CAP)/A
point_slice=root(B)/A
mask_slice=root(F('4e-9'))/A
# Previous full operator table, rounded OUTWARDS, in units A^5.
units=[
 ['3.385e-8','1.414e-7','4.033e-6','2.893e-5','1.132e-6'],
 ['1.414e-7','1.649e-6','9.012e-7','6.567e-6','4.232e-5'],
 ['4.033e-6','9.012e-7','2.594e-5','3.190e-5','2.868e-6'],
 ['2.893e-5','6.567e-6','3.190e-5','2.038e-6','2.661e-8'],
 ['1.132e-6','4.232e-5','2.868e-6','2.661e-8','4.339e-12']]
prior={(s,t):F(units[s][t])*A**5 for s,t in product(range(5),repeat=2)}

def confirm():
    b=a.certify(full=True)
    assert all(b[s][t]<=v for (s,t),v in prior.items())
    print('PASS comparison with prior operator table')

def log(v):
    return '    - ' if not v else '%6.2f'%(-log2(v))
def display(d,rows,cols):
    for s in rows:print(' '.join(log(d[s,t]) for t in cols),flush=True)

def pairside(T,z,full,tags,raw):
    # If a single global difference carries all information, or if the
    # support requires one global equality, analysis on K is zero.
    return any(
        (set(tags)<={4,j,5} and all(T[z+j*P[i]]==T[z] for i in raw)) or
        (set(tags)<={0,j,5} and all(T[full-(4-j)*P[i]]==T[full]-4 for i in raw))
        for j in (1,2,3))

def mixed(T,saved,s,t,end,sharpen=False,repeat=False):
    # s outer, t middle, in the order of the graph.
    # end=True estimates the reverse leg, so reverse the ranks first.
    assert s>0 and t>0
    m=s+t
    # b=0: outer maps only. b=1: both maps.
    # index j is a two-bit mask of errors in the frame coefficients.
    rows=[[Counter() for j in range(4)] for b in range(2)]
    cols=[[Counter() for j in range(4)] for b in range(2)]
    bins=Counter()
    for x,y,e,n,raw,z in r.entries(T,4,s,t):
        if end and not set(x)<={0,5}:continue
        fixed=z+sum(4*P[i] for i in raw)
        outer=pairside(T,z,fixed,x,raw[:s])
        middle=pairside(T,z,fixed,y,raw[s:])
        if outer and end:continue
        j=int(outer)+2*int(middle)
        tags=x+y
        coarse=[v for v in tags if v!=5]
        typ=(j,e)
        if m==5 and len(set(coarse))==1:
            # Nondegenerate common index, plus a separate error on both
            # sides for the degenerate index. At a uniform endpoint this
            # last term vanishes exactly.
            assert e==0 and j==0
            q=walsh if coarse[0]==0 else scale
            vals=[(0,q**(s-1),q**(t-1))]
            if repeat and coarse[0]==0:
                from repeated_atoms import combined,short,long
                # Propagate a common short/long partition on BOTH sides.
                outer=combined(s)/A**s
                both=(short(s)*short(t)+long(s)*long(t))/A**(s+t)
                vals=[(0,outer,both/outer)]
            if not end:vals.append((3,pairgain**(s-1),pairgain**(t-1)))
        elif m==5 and min(s,t)>=2 and r.redundant(coarse):
            # Three coarse indices pin one channel. Two of them pin
            # the other. The zero shared index is an analysis error.
            assert e==4 and j==0
            gain=mask_slice if 0 in coarse else point_slice
            def discount(k):
                if sharpen and k==3:
                    # If all three are degenerate, the remaining channel
                    # is tied to the common channel, or is zero.
                    anchor=max(set(coarse),key=coarse.count)
                    return max(gain*(walsh if anchor==0 else scale),pairgain**2)
                return gain*pairgain**(k-2) if k>=2 else F(1)
            vals=[(0,discount(s),discount(t))]
            if repeat and end and s==2:
                # Two uniform flags on the outer side, one line on the
                # inner side. The two other directions cannot vanish on
                # two inner positions: both would vanish on the outer
                # positions as well, excluded by the endpoint projection.
                from repeated_atoms import long
                assert coarse.count(0)==2 and t==3
                combined_cost=(F('5.42e-10')*walsh+
                               F('4e-9')*long(2)/A**2)/A**2
                vals=[(0,gain,combined_cost/gain)]
            if not end:vals.append((3,pairgain**max(s-2,0),pairgain**max(t-2,0)))
        elif s==t==3 and len(set(coarse))==1:
            # A dimension-two code. In a nondegenerate global pattern
            # any three full-position indices contain a nondegenerate
            # one or are on three different lines. In the latter case
            # just one index determines the other two.
            assert e==0 and j==0
            gain=max(walsh if coarse[0]==0 else scale,pairgain**2)
            vals=[(0,gain,gain)]
            if repeat and end:
                from repeated_atoms import long,AXIS
                assert coarse[0]==0
                # Three different axes, or a choice of one of three
                # joint long indices. Treat a common single lane apart.
                high=max(pairgain**2,root(F(3))*long(2)/A**2)
                low=max(AXIS**2*walsh,AXIS*pairgain**2)
                both=high**2+4*low**2
                outside=min(gain,high+2*low)
                vals=[(0,outside,both/outside)]
            if not end:vals.append((3,pairgain,pairgain))
        elif repeat and end and s==t==3 and r.redundant(coarse):
            # Two zero entries in the shared frequency direction.
            # On each side two frequencies determine the third in
            # that direction. At least two are nonzero on each side.
            assert e==4 and j==0 and coarse.count(0)==1
            vals=[(0,mask_slice,mask_slice)]
        else:
            k=saved(tags,raw[:s])
            l=saved(tags,raw[s:])
            bound=pairgain**k
            if sharpen and s==4:
                # The outside vector can be taken in the pure subspace.
                # Use the most frequent coarse tag's basis. With one
                # fixed index two different degenerate directions let us
                # solve two positions. With two fixed indices at least
                # one of the four outside positions is nondegenerate.
                m0=max(coarse.count(i) for i in set(coarse))
                assert 1<=m0<=2
                val=max(scale,pairgain**2) if m0==1 else scale*pairgain
                bound=min(bound,val)
            vals=[(j,bound,pairgain**l)]
        bins[typ]+=1
        for tag,v,w in vals:
            for b,h in enumerate((F(1),w)):
                weight=v*h/16**e
                rows[b][tag][x]+=weight
                cols[b][tag][y]+=weight
    den=root_down(G**((4-t)+(0 if end else 4-s)))
    def total(b):
        return sum(schur(rows[b][j],cols[b][j])
                   *gram_error(4-s)**(j%2)*gram_error(4-t)**(j//2)
                   for j in range(4))/den
    # Return the left-only and two-sided bounds divided by A^s
    return min(F(1),total(0)),min(A**t,total(1)*A**t)

def legs(T,end,sharpen=False,repeat=False):
    saved=representations(T)
    X={};Y={}
    for s in range(int(end),5):
        for t in range(5):
            cap=prior[s,t]/A**s
            h,k=F(1),cap
            if t==0:
                h=k=cap
            elif s==0:
                h=F(1)
            elif s+t<=6 and (s<4 or t<3):
                h,k=mixed(T,saved,s,t,end,sharpen,repeat)
                k=min(k,cap)
            elif s+t==7:
                # When the three outside tags are all stars except one,
                # a single determined coordinate saves sqrt(BP)/A
                # on the four-star side.
                if s==4:h=min(h,root(20/G)*pairgain)
                k=min(k,A**t*root((4 if end and s==3 else F(20,G)))*pairgain)
                if sharpen and s==4:
                    h=min(h,root(20/G)*max(scale,pairgain**2))
                    k=min(k,A**t*h)
            X[s,t]=h;Y[s,t]=k
    print('leg, uniform end',end,'outer only divided by A^s')
    display(X,range(int(end),5),range(5))
    print('leg, both factors divided by A^s')
    display(Y,range(int(end),5),range(5))
    return X,Y


def full_middle(s,u):
    # Both outside vectors are normalized. Suppress the input factor A^s.
    # Assign u of the middle coordinates to the left, 4-u to the right.
    # Right outer labels are all uniform. When u=1 every one of the four
    # indices on its side is nondegenerate.
    gain=walsh if u==1 else pairgain
    right=gain**(4-u)
    if u==2:
        # Every nonzero global direction can vanish on at most one
        # of the six coordinates. A union over four choices for a
        # nondegenerate coordinate costs at most sqrt(4).
        right=min(right,2*walsh*pairgain)
    left=F(1)
    if s<4:
        # Choose the first coarse position, leave the rest unexpanded.
        left=min(left,root(5*comb(4,s)/G)*pairgain)
    return A**(u+4)*root(F(comb(4,u)))*right*left

def tables():
    T=c.ranklist(c.make_matrix(),4)
    L,Both=legs(T,False)
    T_rev=[T[z//625+625*(z%625)] for z in range(625**2)]
    R,End=legs(T_rev,True)
    # When K acts at the left, the right endpoint in this pairing can
    # also use the old operator norm after global projection.
    paths={}
    reduced={}
    for s,u in product(range(5),range(1,5)):
        for t in range(5):
            w=A**u*min(L[s,t]*End[u,t],Both[s,t]*R[u,t])
            if t==4:w=min(w,full_middle(s,u))
            paths[s,t,u]=w
        reduced[s,u]=sum(paths[s,t,u] for t in range(5))
    for s in range(5):
        print('path s',s,'by t,u')
        display({(t,u):v for (i,t,u),v in paths.items() if i==s},range(5),range(1,5))
    print('sum by s,u')
    display(reduced,range(5),range(1,5))
    endcap={(u,t):End[u,t]*A**u for u,t in product(range(1,5),range(5))}
    print('endpoint')
    display(endcap,range(1,5),range(5))
    return reduced,endcap
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    tables()

