"""Walsh moments of two-round AES columns by size of the mask support."""
from fractions import Fraction as F
from itertools import product
from math import comb
import column_overlap as v
from column_overlap import s,p2,t2,BYTE,sqrt,d,H4,T0

def nonzero_moment(h,axis):
    # Byte Walsh moments after removing the constant frequency.
    # For a non-axis mask use the larger of the full and line bounds.
    pair=[0,256*p2-1,F(132173,512*256)-1,0,F(137439104993,536870912*256)-1]
    joint=[0,65536*t2-1,F(8891,2048)-1,0,F(1075597693,1073741824)-1]
    for a in pair,joint:
        a[3]=sqrt(a[2]*a[4])
    if axis:return pair[h]
    return max(joint[h],254*pair[h])

def one_byte(h,p,minimum=1,refined=False):
    # Masks on just one output byte. In the complement of the axes
    # all h active inputs contribute. On an axis at least one contributes.
    # The Walsh row bound uses the reverse direction of the byte map.
    z=nonzero_moment(h,False)
    cap=min(F(1,4)+F(3,4)*p2,sqrt(z*F(260,65536)))
    def axis(c):
        val=nonzero_moment(c,True)
        return val*min(v.beta if refined else F(1,8)+F(7,8)*p2,sqrt(val*p2))**(p-2)
    return z*cap**(p-2)+3*max(axis(c) for c in range(minimum,h+1))

def peak(k,cross,regular=None):
    # For a fixed nonzero byte mask the conditional Walsh response
    # is at most 1/4 on a joint mask and 1/8 on a pair mask, unless
    # the byte is fully zero or the respective pair is zero.
    best=F(0)
    for tags in product(range(1,5),repeat=k):
        val=F(0)
        for flags in product((0,1),repeat=k):
            req=[]
            a=F(1)
            for x,t in zip(tags,flags):
                u=F(1,4 if x==4 else 8)
                a*=1-u if t else u
                if t:req.append(x)
            g=req.count(4)+max(req.count(i) for i in (1,2,3))
            if g>=4:continue
            prob=s.moment(g+1)
            if 4 in req or len(set(req))>=2:prob=min(prob,cross)
            if regular and not req:
                # Truncate the constant responses on the exceptional sets.
                # A pair of factors may be bounded by Cauchy-Schwarz.
                for i in range(k):
                    for j in range(i):
                        denom=1
                        for l,t in enumerate(tags):
                            if l not in (i,j):denom*=4 if t==4 else 8
                        a=min(a,sqrt(regular[tags[i]]*regular[tags[j]])/denom)
            val+=a*prob
        best=max(best,val)
    return best

def regular_moments(h,l):
    # Second moments for the conditional character, on ordinary inputs.
    ax=nonzero_moment(max(1,h-l),True)
    all_masks=nonzero_moment(h,False)+3*ax
    a=p2+sqrt(p2*ax)/8
    b=F(260,65536)+sqrt(F(260,65536)*all_masks)/4
    return [None,a,a,a,b]

def bounds(T,refined=False,adjacent=False,energy2=None):
    # Exact observed-coordinate versions of the 57-profile table.
    from axis_atoms import np,c,had
    H=had(np.eye(256,dtype=int))
    W=H[:,c.inv]@H
    assert (W[1:]**4).sum(axis=1).max()==520*65536
    assert (W[:,1:]**4).sum(axis=0).max()==520*65536
    table={4:T}
    for k in (1,2,3):
        table[k]=s.conditioned(BYTE,p2,t2,F(1,64),Q=256,peak=F(1,64),
                               fiber_energy=F(760,256**4),obs=k,affine=True)
        assert max(table[k].values())*65536**k < [0,9,400,107300][k]
    for h in range(1,5):
        print('one byte conditional, h =',h,*(float(one_byte(h,p)) for p in (4,8)))
    out=[]
    for l,h in [(i,4) for i in range(5)]+[(i,i) for i in (3,2,1)]:
        cross=sqrt(sqrt(F(8891,2048)**(4-l)*F(132173,512)**l))/65536 if h==4 else F(1)
        reg=regular_moments(h,l) if adjacent else None
        peaks={k:peak(k,cross,reg) for k in (2,3,4)}
        energies={k:65536**k*max(x for a,x in y.items()
                        if len(a)==h and a.count(0)>=h-l)-1 for k,y in table.items()}
        if energy2 is not None and h==4 and l==0:
            energies[2]=min(energies[2],energy2)
        assert min(energies.values())>=0
        def moment(p):
            val=4*one_byte(h,p,max(1,h-l) if refined else 1,refined)
            for k in (2,3,4):
                term=energies[k]*peaks[k]**(p-2)
                if refined and k==2 and h==4:
                    # All full inputs before MixColumns, both masks active.
                    fourth=F(8891,2048)
                    joint=F(260,65536)
                    both_axes=F(1,64)+2*F(7,64)*p2+F(49,64)*p2
                    # Two different axis requirements need more care,
                    # but even the single-equation bound suffices here.
                    peak2=max(fourth*sqrt(joint*p2),both_axes)
                    dense=(fourth**2-1)*peak2**(p-2)
                    partial=max((65536**2*x-1 for a,x in table[k].items()
                             if len(a)==4 and 4-l<=a.count(0)<4),default=F(0))
                    term=min(term,max(dense,partial*peaks[k]**(p-2)))
                val+=comb(4,k)*term
            return val
        m4=min(H4,1+moment(4))
        m8=min(F('.0115'),moment(8))
        print('support group',h,l,'H4, centered H8',float(m4),float(m8),flush=True)
        out.append((m4,m8))
    return out

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    bounds({a:min(x,T0) for a,x in v.profiles().items()})
