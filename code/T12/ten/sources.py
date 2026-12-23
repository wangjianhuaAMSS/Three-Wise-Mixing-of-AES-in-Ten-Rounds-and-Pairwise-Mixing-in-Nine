"""Initial distributions and exact total variation comparisons for refine.py."""
from itertools import product, combinations, combinations_with_replacement
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from math import comb, isqrt
import refine as r
import optimize as b
import certificate as old

A=r.A
Q=r.Q
peak=F(5056,256**5)
bp=F(361,2**40)
bt=F(7,2**42)

def upper_sqrt(x):
    a=F(1+isqrt((x.numerator<<400)//x.denominator),2**200)
    assert a*a>=x
    return a

def coeff(lane,i,j):
    return (2,3,1,1)[(j+i-2*lane)%4]

def passes(J,L,f):
    # Write w as the first copy on L and the second on J-L.
    # All four lanes must have full column rank for the SAME partition.
    for v in range(4):
        B=(None,)*(2*len(J))
        for i,x in enumerate(f):
            if x==0:continue
            both=sum(coeff(v,i,j)<<(8*k) for k,j in enumerate(J))
            one=sum(coeff(v,i,j)<<(8*k) for k,j in enumerate(J) if j in L)
            def eq(T,row):
                return old.add(T,row) if row else T
            for u in ([both] if x==5 else [both,one]):
                w=u<<(8*len(J))
                for val in ([],[u],[w],[u^w],[u,w],[u,w])[x]:
                    B=eq(B,val)
        if None in B:return False
    return True

@lru_cache(None)
def collision(h,f):
    # Each entry is 0 unrestricted, 1..3 a line, 4 zero, 5 a raw output.
    if sum((0,1,1,1,2,1)[x] for x in f)<h:return False
    for J in combinations(range(4),h):
        if not any(passes(J,L,f) for L in combinations(J,h//2)):
            return False
    return True

@lru_cache(None)
def byte_cover(h,i,g,y):
    # For the byte-level table only. g and y are the second largest
    # counts of known rows before and after specifying the raw values.
    def power(k):
        return F((252+4**k)**i*(126*2**k+4**k)**(h-i),256**(k*h))
    def root(x):
        if h==2:return upper_sqrt(x)
        if h==4:return upper_sqrt(upper_sqrt(x))
        assert h==3
        lo,hi=0,2**100
        while hi-lo>1:
            m=(lo+hi)//2
            if m**3*x.denominator<x.numerator<<300:lo=m
            else:hi=m
        u=F(hi,2**100)
        assert u**3>=x
        return u
    def event(k):
        if k>=h-1:return root(power(h))
        if h==4 and k==2:return upper_sqrt(power(2))
        return F(1)
    bound=event(g)*event(y)
    if y>=h:
        if g>=h-1:bound=min(bound,root(power(2*h)))
        if h==4 and g==2:bound=min(bound,upper_sqrt(power(4)))
    return bound

def conditioned(A=A,bp=bp,bt=bt,triple_peak=None,Q=Q,out_bt=None,peak=peak,
                fiber_energy=None,output_weight=None,split=False,obs=4,affine=False,
                zero_peak=False,by_profile=False,observation=None,paired=None):
    # For the byte marginals the unobserved positions are unconstrained.
    # Check every placement of the observed positions in the rank test.
    assert obs==4 or (Q==256 and 1<=obs<4 and output_weight is None)
    if out_bt is None:out_bt=bt
    if by_profile:assert obs==4 and not split and output_weight is None
    # Retain a raw position's type for the original bounds, relax it only
    # when checking injectivity on two independent copies.
    groups=Counter()
    for out in product(range(5),repeat=obs):
        ids=[i for i,x in enumerate(out) if x!=4]
        z=obs-len(ids)
        g=tuple(z+out.count(i) for i in (1,2,3))
        if max(g)>=4:continue
        for t in range(len(ids)+1):
            for S in combinations(ids,t):
                a=sum(out[i]==0 for i in S)
                raw=tuple(sum(out[i]!=j for i in S) for j in (1,2,3))
                w=(Q-1)**(len(ids)-t)*(Q-2)**(out.count(0)-a)
                f=tuple(5 if i in S else x for i,x in enumerate(out))
                if obs==4:
                    mask=tuple(collision(h,f) for h in range(1,5))
                else:
                    placements=[tuple(f[I.index(i)] if i in I else 0 for i in range(4))
                                for I in combinations(range(4),obs)]
                    mask=tuple(all(collision(h,p) for p in placements) for h in range(1,5))
                groups[z,g,t,a,raw,w,mask]+=1
    ret={}
    for h in range(1,5):
        for inp in combinations_with_replacement(range(4),h):
            c=tuple(h-inp.count(i) for i in (1,2,3))
            if not min(c):continue
            total=F(0)
            if by_profile:profile_table=Counter()
            if split:
                assert output_weight is None
                pre=[F(0)]*5
                post=[F(0)]*5
            for (z,g,t,a,raw,w,mask),num in groups.items():
                if any(i>=j for i,j in zip(g,c)):continue
                n=h-z
                k=min(t,n)
                j=min(k,inp.count(0))
                joint=peak**(2*z)*bp**(k-j)*bt**j
                if zero_peak and inp.count(0)==h:
                    joint=triple_peak**(2*z)*bt**k
                marginal=min(peak**(2*i)*bp**min(m,l-i) for m,l,i in zip(raw,c,g))
                u=min(joint,marginal)
                for l in range(1,h+1):
                    if mask[l-1]:
                        j=min(l,inp.count(0))
                        u=min(u,bt**j*bp**(l-j))
                # A nonzero pair with i prescribed zeros. Condition on all
                # but i+1 active inputs and apply Holder on that affine line.
                for i in g:
                    if i: u=min(u,(bp*peak**(i-1))**2)
                # One output word, or two words on distinct equality lines:
                # each input uniquely determines the whole output tuple.
                if inp==(0,0,0,0) and (z==3 or (z==2 and sorted(g)==[2,3,3])):
                    u=min(u,(bt*peak**2)**2)
                if triple_peak is not None and t>=n and max(g):
                    # The t retained values and the z zeros recover
                    # all inputs. Bound collision by peak times mass.
                    i=inp.count(0)
                    u=min(u,triple_peak**i*peak**(h-i)*bp*peak**(max(g)-1))
                if fiber_energy is not None and max(g) and inp.count(0)>=2:
                    # Count distinct known coordinates in each channel.
                    # Two recovered channels determine all h inputs.
                    i=inp.count(0)
                    if sum(g[j]+raw[j]>=h for j in range(3))>=2:
                        u=min(u,fiber_energy*bt**(i-2)*bp**(h-i))
                if fiber_energy is not None and h>=2:
                    assert Q==256
                    pivot=sorted(g[j]+raw[j] for j in range(3))[1]
                    u=min(u,byte_cover(h,inp.count(0),sorted(g)[1],pivot))
                if affine:
                    assert Q==256
                    from affine_cover import cover
                    u=min(u,cover(inp,z,g,t,raw))
                if observation is not None:
                    u=min(u,observation(inp,z,g,t,raw,bt))
                val=u*A**(2*t)
                if split:before=val
                if t>n:
                    i=min(a,t-n)
                    raw_bound=joint if triple_peak is None else u
                    val=min(val,raw_bound*A**(2*n)*out_bt**i*bp**(t-n-i))
                if split:
                    if paired is not None:
                        before,val=paired(inp,z,g,t,a,raw,before,val,bt)
                    pre[t]+=num*before/w
                if output_weight is not None or by_profile:
                    # g counts each full zero in all three pair directions.
                    lines=tuple(i for i in (1,2,3) for _ in range(g[i-1]-z))
                    profile=(0,)*(4-z-len(lines))+lines
                    assert len(profile)==4-z
                    if by_profile:profile_table[profile]+=num*val/w
                    else:val*=output_weight[profile]
                total+=num*val/w
                if split:post[t]+=num*val/w
            if split:
                assert sum(post)==total and all(x>=y for x,y in zip(pre,post))
                ret[inp]=(pre,post)
            elif by_profile:
                assert sum(profile_table.values())==total
                ret[inp]=profile_table
            else:ret[inp]=total
    assert len(ret)==57
    return ret


def moment(k):
    return F(126*2**k+4**k,256**k)

def first_three():
    # There are three globally nonzero differences. If the whole triple
    # has exactly one active column, every nonconstant lane maps to that
    # same column. A single active lane then has all three pairs active.
    fourth=max(sum(m**4 for m in Counter((old.inv[u]^old.inv[u^1],
            old.inv[u]^old.inv[u^t]) for u in range(256)).values()) for t in range(2,256))
    assert fourth==508
    one=4*max(F(fourth,256**4),moment(4)**2)
    # Group by total active columns h and smallest pair support c.
    group=Counter()
    for h in range(1,5):
        for p in combinations_with_replacement(range(4),h):
            c=h-max(p.count(j) for j in (1,2,3))
            if c:
                sq=bt**p.count(0)*bp**(h-p.count(0))
                group[h,c]=max(group[h,c],sq)
    out=F(0)
    for (h,c),v in group.items():
        mass=min(F(1),comb(4,h)*moment(5-h),3*comb(4,c)*moment(5-c))
        if h==1:mass=min(mass,one)
        out+=mass*upper_sqrt(v)
    return out**2

def averaged(table,step):
    group=Counter()
    for inp,val in table.items():
        c=len(inp)-max(inp.count(i) for i in (1,2,3))
        group[c]=max(group[c],val)
    ret=F(0)
    for c,v in group.items():
        p=moment(5-c) if step==1 else peak**(4-c)
        ret+=min(1,3*comb(4,c)*p)*upper_sqrt(v)
    return ret**2

def estimates():
    b.mds(old.make_matrix())
    assert b.pair_source(256,r.BYTE,F(1,64),F(520,256**2))<bp
    assert b.triples(256,r.BYTE,F(1,64),F(520,256**2),F(268,256**2))<bt
    assert peak==moment(5) and peak>=moment(2)**4
    table=conditioned()
    p4=b.pair_source(Q,A,peak,bp)
    init={2:bt,3:first_three(),4:max(table.values()),
          5:averaged(table,1),6:averaged(table,2)}
    print('PASS source enumeration, 57 input profiles, masks',collision.cache_info())
    for i,v in init.items():
        bits=0
        while v*2**(bits+1)<1:bits+=1
        print('source',i,'squared norm < 2^-'+str(bits))
    caps={4:F(57,100*2**181),5:F(78,100*2**210),6:F(78,100*2**228)}
    assert all(init[k]<v for k,v in caps.items()) and p4<F(55,100*2**127)
    target=(49,49,88,103,112,112,151)
    N=2**128
    for rounds in range(10,17):
        # Allow unused initial rounds by conditioning on their outputs.
        vals=[]
        for k,x in init.items():
            m=(rounds-k)//4
            marginal=bp if k<4 else p4
            tv2=F((N-1)*(N-2),4)*(x*r.RHO**(2*m)+F(3,N-4)*marginal*r.SIGMA**(2*m))
            vals.append((tv2,k,m))
        tv,k,m=min(vals)
        bits=0
        while tv*4**(bits+1)<1:bits+=1
        assert tv< F(1,4**target[rounds-10])
        print('rounds',rounds,'prefix',k,'blocks',m,'TV < 2^-'+str(bits),
              'squared ratio (display only)',float(tv*4**bits),flush=True)
    return init,p4

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    estimates()

