"""AES independent-round-key model. Weighted four-round and six-round estimates.
This file uses the previous certificates in ten_contraction and axis_blocks.
Run with assertions enabled. All comparisons are exact.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
import numpy as np
import certificate as c
import density as d
import sources as s
import axis_blocks as axis
from density import A,B,T0,P,PT,N,M,D,L,H4,sqrt
from refine import BYTE
p2=F(520,65536)
t2=F(268,65536)
m3=s.moment(3)
m4=s.moment(4)
onezero=t2+4*p2**2
beta=F('.024')
Q=2**32

def gram():
    # S is the byte triple transition. For inversion S^* = S.
    # Each row of 256^2 S^* S counts two successive base points.
    x=np.arange(256,dtype=np.int64)
    I=np.array(c.inv)
    top=row=four=diag=0
    u=I[x^1]^I
    first=I[x[None,:]]^I[x[None,:]^u[:,None]]
    for b in range(2,256):
        v=I[x^b]^I
        second=I[x[None,:]]^I[x[None,:]^v[:,None]]
        rel=first+256*second
        count=np.bincount(rel.ravel(),minlength=65536)
        diag=max(diag,int(count[1+256*b]))
        assert count.sum()==65536 and count.max()<=268 and count[1+256*b]>=256
        four=max(four,int((count**4).sum()))
        row=max(row,int((count**2).sum()))
        count[1+256*b]=0
        top=max(top,int(count.max()))
    assert (top,diag,row,four)==(5,268,141604,5158826164)
    print('PASS byte Gram off-diagonal, diagonal, row second and fourth moments',
          top,diag,row,four,flush=True)
    # Distinct columns of MixColumns are proportional in at most one row
    # for any pair of nonzero inputs. The product is at most top^2
    # times the mean square, since a diagonal entry is at least 256.
    return F(four+3*top**2*row,256**8)

def profiles(extra=None):
    return s.conditioned(BYTE,p2,t2,F(1,64),Q=256,peak=F(1,64),
                         fiber_energy=F(760,256**4),output_weight=extra)

def weighted(T,W,g,j):
    assert j in (2,3)
    # Only the h>=2 portion. Keep each exact output profile in the
    # conditioned table instead of maximizing over the output of D1.
    upper=profiles({a:v**j if len(a)>1 else F(0) for a,v in T.items()})
    def pw(v):return v if j==2 else sqrt(v**3)
    # One fixed column in Z, not a union over all four.
    mean=(pw(T[0,0,0,0])+12*(p2+p2**2)*pw(W[4])+
          4*onezero*pw(W[3])+6*m3*pw(W[2]))
    def score(low,high):
        # Orthogonality for the mean of the h >= 2 part is already
        # contained in the second square root.
        a=g*low*T0**j
        b=mean**2/D+A**2*high
        return (sqrt(a)+sqrt(b))**2
    multi=score(4*m4**2/(255*254)+BYTE**2*H4/L,H4/L*W[2]**j)
    single=score(4*F(508,256**4)**2*(F(1,255*254)+BYTE**2*t2),max(upper.values()))
    print('weighted marginal power',j,'multiple and single active x 2^'+str(40*j+80),
          *(float(v*2**(40*j+80)) for v in (multi,single)),flush=True)
    val=max(multi,single)
    assert val<1/F(2**(158 if j==2 else 203))
    return val

def small_support():
    # Any 3 or 2 specified single-difference bytes. Interpolation from
    # mass 1 and the (j+1)st power sum suffices for every active count.
    assert m3==F(1072,256**3) and m4==F(2272,256**4)
    assert F(1,64**2)<t2<onezero
    assert B**2<H4/L
    # A mixed-slope constraint on a triple word, using the enumerated
    # maximum multiplicity 10 in density.two_line_mass.
    peak=d.two_line_mass(with_three=True)
    slope=F(peak+4,256)**4
    two=max(T0,P**2,P*slope)
    three=max(P**2,PT*slope)
    assert two==T0 and three<=T0
    print('PASS two and three different lines x 2^40',
          *(float(v*2**40) for v in (two,three)),flush=True)
    return two,three

def twelve(F3,W,two,three):
    # Equality patterns at the entry of D2 are orthogonal even at
    # the exit of D2. Leave c <= 2 until the final ten rounds.
    J=P*m4
    squared=[F3,12*B**3*T0**3,
             4*(T0*sqrt(W[2]**3)+12*J*sqrt(T0**3))**2,
             36*two**2*B**2*T0**2,24*three**2*T0*B**3]
    bad=12*B*P**2+18*B*P
    v=sum(squared)
    assert v<F('.0852')/2**200
    main=sqrt(F(M,4)*v)*axis.RHO**2
    leftover=bad*F('.799')/2**90
    pairs=F(3*(N-2),N-4)/2**174
    val=main+leftover+pairs
    print('PASS four-round squared norm of retained subdistribution x 2^200',
          float(v*2**200))
    print('12 round contributions x 2^128',
          *(float(t*2**128) for t in (main,leftover,pairs,val)))
    assert val*2**128<F('.606')
    print('PASS 12 rounds < 0.606 x 2^-128 conditional on Ren-Yu')


def residual(T,W,F2,F3):
    # Increasing envelopes. A query covers all inputs in its class
    # and every preceding class. u is the factor on the increment.
    def moments(l):
        cross=sqrt(sqrt(F(8891,2048)**(4-l)*F(132173,512)**l))/65536
        a=d.mask_moment(4,F('.304'),F('1.354'),cross=cross)
        b=d.mask_moment(8,F('.2'),F('.452'),cross=cross)-1
        return min(a,H4),min(b,F('.0115'))
    categories=[]
    for l in range(5):
        # h=4, at most l bytes of line type per column.
        V=max(v for a,v in T.items() if len(a)==4 and a.count(0)>=4-l)
        u=F(1) if not l else 48*(p2+p2**2)/l
        # A full zero fails the previous four-active group with only
        # three zero pair directions. Increase its count by one for l=4.
        if l==4:u+=4*onezero
        categories.append((V,*moments(l),u))
    for h,u in [(3,16*onezero),(2,24*m3),(1,16*m4)]:
        categories.append((W[h],H4,F('.0115'),u))
    prev=F(0)
    body=F(0)
    for k,(V,h4,c8,u) in enumerate(categories):
        y=sqrt(sum(d.cost(f,V,c8,h4,beta) for f in product(range(6),repeat=4)))
        assert y>=prev
        body+=u*(y-prev)
        print('prefix group',k,'increment x 2^127',float(u*(y-prev)*2**127),flush=True)
        prev=y
    three=12*A**6*P*PT*F2
    four=A**8*F3
    # Three specified zero columns along one pair. Center the fourth
    # moment about 1/Q to reduce the effect of the maximum probability.
    pair4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    assert pair4<B*P**2
    # E[T(Z_i)^2] for one fixed column on the good event.
    mu=(T[0,0,0,0]**2+12*(p2+p2**2)*W[4]**2+
        4*onezero*W[3]**2+6*m3*W[2]**2+4*m4*T0**2)
    rare=12*pair4+156*mu
    print('body, three, four x 2^127',
          *(float(v*2**127) for v in (body,sqrt(three),sqrt(four))))
    print('rare contributions',float(12*pair4),float(156*mu))
    return sqrt(body**2+three+four),rare

def exceptional(W,two,three):
    tables={h:s.conditioned(A,B,V,PT,out_bt=T0) for h,V in W.items()}
    out=[]
    for j in (1,2):
        v=max(x for f,x in tables[1].items()
                if len(f)-max(f.count(i) for i in (1,2,3))==j)
        out.append(3*comb(4,j)*B*P**(3-j)*sqrt(v))
    # Condition on a single specified zero pair at one column.
    # If a different distinct column has h or fewer nonzero bytes,
    # solve those (4-h) byte equations on a second input word.
    for n,mass,cols,flags in [
            (12,B,3,[(0,0,0,1)]),
            (4,T0,3,[(0,0,0)]),
            (36,two,2,[(0,0,1,2)]),
            (24,three,1,[(0,1,2,3)])]:
        prev=v=F(0)
        for h in (4,3,2,1):
            # Relabelings of the three points give identical bounds.
            y=sqrt(max(tables[h][f] for f in flags))
            assert y>=prev
            prob=mass if h==4 else min(mass,cols*comb(4,h)*P*s.moment(5-h))
            v+=prob*(y-prev)
            prev=y
        out.append(n*v)
    print('exception terms x 2^127',*(float(x*2**127) for x in out),flush=True)
    return sum(out)

def check():
    g=gram()
    T={a:min(v,T0) for a,v in profiles().items()}
    W={h:max(v for a,v in T.items() if len(a)>=h) for h in range(1,5)}
    assert W[1]==T0
    two,three=small_support()
    F3=weighted(T,W,g,3)
    F2=weighted(T,W,g,2)
    twelve(F3,W,two,three)
    body,rare=residual(T,W,F2,F3)
    exc=exceptional(W,two,three)
    main=sqrt(F(M,4))*(body+exc)
    factor=F(3*(N-2),N-4)
    six=main+(1+factor)*rare
    direct=axis.RHO*main
    tail=rare*six
    pure=direct+tail
    own=sqrt(direct**2+(F('.0882')/2**83)**2)+tail
    total=pure+F('.0822')/2**128
    print('six body and exceptions, rare mass, six residual',float(main),float(rare),float(six))
    print('10 round direct, tail, pure and full x 2^91',
          *(float(v*2**91) for v in (direct,tail,pure,total)))
    print('own full x 2^86',float(own*2**86))
    assert six<F('.0000472') and rare<F('3.234e-26')
    assert direct*2**91<F('.786') and tail*2**91<F('.00378')
    assert total*2**91<F('.790') and own*2**86<F('.707')
    print('PASS pure < 0.790 x 2^-91, own TV < 0.707 x 2^-86')
    print('PASS total TV < 0.790 x 2^-91 conditional on Ren-Yu')
    budget=F('.9178')/2**128
    ratio=pure/budget
    assert 2**367<ratio**10<2**368
    print('ratios to pure budget for direct and rare bounds',float(direct/budget),float(tail/budget))
    print('PASS remaining gap to sufficient condition between 36.7 and 36.8 bits')
    return total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    check()

