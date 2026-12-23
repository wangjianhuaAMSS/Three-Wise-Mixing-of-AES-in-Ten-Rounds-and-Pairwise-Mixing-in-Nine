"""Combine the six-round bridge with four-round prefix profiles.
Independent-round-key model, using the lemmas in column_overlap and axis_blocks.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
import bridge_ops as o
import column_overlap as v
from column_overlap import sqrt,T0,A,B,PT,P,L,N,M,d,s,p2,m3,m4,onezero,H4,beta
import sys

def norms(J):
    # For all s, x_s is the pre-transfer Euclidean length times A^s.
    # The last input index u is the number of star positions at D5.
    return sqrt(sum(x*x for x in J))

def rare_bounds(T,W):
    # Keep all exact patterns with only three zero conditions.
    # Upper moments for one column on G. Use disjoint h strata.
    def moment(p):
        def cap(h,l):
            return max(x**p for a,x in T.items() if len(a)==h and a.count(0)>=h-l)
        ans=prev=cap(4,0)
        for l in range(1,5):
            h=cap(4,l)
            ans+=12*(p2+p2**2)/l*(h-prev)
            prev=h
        ans+=4*onezero*cap(3,0)+36*m3*(W[3]**p-cap(3,0))
        ans+=6*m3*cap(2,0)+36*m4*(W[2]**p-cap(2,0))
        return ans+4*m4*W[1]**p
    assert d.old.rare_mass()==12*d.old.B*P**2+156*d.old.T**2
    m=156*moment(2)+60*P**2*moment(1)
    print('rare: four constraints, including an extra pair after three identical zeros',
          float(156*moment(2)),float(60*P**2*moment(1)),float(m),flush=True)
    return m

def body(T,W,F2,F3):
    cat=[]
    for k in range(5):
        V=max(v for a,v in T.items() if len(a)==4 and a.count(0)>=4-k)
        cross=sqrt(sqrt(F(8891,2048)**(4-k)*F(132173,512)**k))/65536
        h4=min(H4,d.mask_moment(4,F('.304'),F('1.354'),cross=cross))
        c8=min(F('.0115'),d.mask_moment(8,F('.2'),F('.452'),cross=cross)-1)
        prob=F(1) if not k else 48*(p2+p2**2)/k
        if k==4:prob+=4*onezero
        cat.append((V,h4,c8,prob))
    for h,prob in [(3,16*onezero),(2,24*m3),(1,16*m4)]:
        cat.append((W[h],H4,F('.0115'),prob))
    vec=[F(0)]*5
    last=[F(0)]*5
    Q=v.Q
    b4=F(1,Q**3)+(P**2+2*P/Q+F(3,Q**2))*(B-F(1,Q))
    for V,h4,c8,prob in cat:
        sums=[F(0)]*5
        for flag in product(range(6),repeat=4):
            sums[flag.count(5)]+=d.cost(flag,V,c8,h4,beta)
        # Two new nonnegative observation bounds for the three equal
        # lines. All other star observations already allow these events.
        sums[0]+=12*b4**2/((Q-1)**3*v.D)
        sums[1]+=12*A**2*b4*P**3*PT/(Q-1)**3
        for j,x in enumerate(sums):
            val=max(last[j],sqrt(x))
            vec[j]+=prob*(val-last[j])
            last[j]=val
    vec[3]=sqrt(vec[3]**2+12*A**6*P*PT*F2)
    vec[4]=sqrt(vec[4]**2+A**8*F3)
    return vec

def exceptions(W,two,three):
    tables={h:s.conditioned(A,B,x,PT,out_bt=T0,split=True) for h,x in W.items()}
    out=[]
    for j in (1,2):
        flags=[f for f in tables[1] if len(f)-max(f.count(i) for i in (1,2,3))==j]
        p=3*comb(4,j)*B*P**(3-j)
        out.append([[p*sqrt(max(tables[1][f][k][z] for f in flags))
                     for z in range(5)] for k in range(2)])
    for n,mass,cols,flag in [
            (12,B,3,(0,0,0,1)), (4,T0,3,(0,0,0)),
            (36,two,2,(0,0,1,2)),(24,three,1,(0,1,2,3))]:
        ans=[]
        for k in range(2):
            row=[]
            for j in range(5):
                prev=val=F(0)
                for h in (4,3,2,1):
                    y=max(prev,sqrt(tables[h][flag][k][j]))
                    p=mass if h==4 else min(mass,cols*comb(4,h)*P*s.moment(5-h))
                    val+=p*(y-prev)
                    prev=y
                row.append(n*val)
            ans.append(row)
        out.append(ans)
    return out

def run(Z,End):
    # Upper bounds previously proved by the enumerations in column_overlap.py.
    T={a:min(w,T0) for a,w in v.profiles().items()}
    W={h:max(w for a,w in T.items() if len(a)>=h) for h in range(1,5)}
    two,three=v.small_support()
    g=v.gram()
    F2=v.weighted(T,W,g,2)
    F3=v.weighted(T,W,g,3)
    main=body(T,W,F2,F3)
    extra=exceptions(W,two,three)
    def report(tag,vec):
        print(tag,'x 2^127',*(float(x*2**127) for x in vec))
    report('body',main)
    for i,(before,after) in enumerate(extra):
        report('exception '+str(i)+' pre',before)
        report('exception '+str(i)+' post',after)
    # Contract each component and project the full bounded endpoint test.
    # The prior operator controls the remainder on all components at once.
    def cost(before,after):
        ans=[]
        for u in range(1,5):
            eu=norms([End[u,t] for t in range(5)])
            # We can select either estimate for each s, and use orthogonality
            # on a group of input positions treated by the last four rounds.
            ans.append(min(
              sum(Z[i,u]*before[i] for i in range(5) if mask>>i&1)
              +eu*norms([after[i] for i in range(5) if not mask>>i&1])
              for mask in range(32)))
        return ans
    terms=[cost(main,main)]+[cost(*x) for x in extra]
    # Normalize Kf by N. On an Omega fiber the range of Kf is at most
    # twice 1+3(N-2)/(N-4). Extend by zero outside Omega.
    delta=2*(1+F(3*(N-2),N-4))*sqrt(F(12,v.Q))
    six=F('.0000472')
    rare=rare_bounds(T,W)
    units=[sum(row[j] for row in terms)*F(N,2) for j in range(4)]
    direct=norms(units)
    retained=F(N,2)*(norms(main)+sum(norms(post) for pre,post in extra))
    print('retained six-round length scaled',float(retained))
    leakage=delta*o.a.RHO*retained
    # Rare support is known at the fourth round. Reuse the six-round pure TV.
    tail=rare*six
    total=direct+leakage+tail+F('.0822')/2**128
    print('terms x 2^96')
    for row in terms:print(*(float(x*2**223) for x in row))
    print('projected, leakage, tail, total x 2^96',
          *(float(x*2**96) for x in (direct,leakage,tail,total)),flush=True)
    assert rare<F('2.827e-27') and retained<F('.00004461')
    assert direct*2**98<F('.75351') and leakage*2**98<F('.04029')
    assert tail*2**98<F('.04229') and total*2**98<F('.837')
    assert 2**298 < ((direct+leakage+tail)*2**128/F('.9178'))**10 < 2**299
    print('PASS pure < 0.837 x 2^-98')
    print('PASS full TV < 0.837 x 2^-98 conditional on Ren-Yu')
    print('PASS remaining gap to sufficient pure condition between 29.8 and 29.9 bits')
    return total

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    if '--full' in sys.argv:
        from axis_atoms import certify
        certify(tighter=True)
        o.confirm()
    run(*o.tables())

