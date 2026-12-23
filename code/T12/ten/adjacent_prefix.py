"""First four rounds: distinguish origin/line and adjacent S layers.
Run adjacent_bytes.cpp and scaled_gram.cpp with -DINVERSE_MINORS first.
"""
from fractions import Fraction as F
from itertools import combinations,product
from collections import Counter
from functools import lru_cache
from math import comb
import support_ten as st
import fiber_atoms as fa
from support_ten import P, PT, B, A, T0, L, sqrt, p2, m3
from column_overlap import t2, BYTE, Q, D

q=256
U2=F(134610,q**4)
U4=F(1185384,q**8)
US=F(72020852,q**8)
UP=F(13,q**2)
V2=F(1,q-1)+BYTE**2*p2
R2=F(141604,q**4)
R4=F(5158826164,q**8)

@lru_cache(None)
def simultaneous():
    from ten_pair import rot
    c=st.o.c
    def linear(x):
        return x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4)
    I=c.inv
    hits=set()
    for t in range(2,256):
        cnt=Counter((I[x]^I[x^1],I[x]^I[x^t]) for x in range(256))
        for (u,v),n in cnt.items():
            if n==4:
                for a in range(1,256):
                    hits.add((linear(c.mt[a][u]),linear(c.mt[a][v])))
    def row(i,r):return (14,11,13,9)[(r-i)%4]
    def scale(t,x):return tuple(c.mt[t][a] for a in x)
    # Connect heavy values in distinct input positions when they can
    # arise together in at least one of the four one-byte supports.
    edges={}
    for i,j in combinations(range(4),2):
        for r in range(4):
            ratio=c.mt[row(j,r)][I[row(i,r)]]
            for x in hits:
                y=scale(ratio,x)
                if y in hits:
                    assert (i,x,j,y) not in edges
                    edges[i,x,j,y]=r
    adj={}
    for i,x,j,y in edges:
        adj.setdefault((i,x),set()).add((j,y))
        adj.setdefault((j,y),set()).add((i,x))
    def visit(group):
        assert len(group)<4
        for v in group:
            for w in adj.get(v,()):
                if all(w[0]!=u[0] for u in group):visit(group+[w])
    for x in hits:visit([(0,x)])
    assert len(hits)==510 and len(edges)==240
    # In a connected component of size <=3, at most three edges.
    cap=max(sum((25+9*t)**2 for t in r)
            for r in product(range(3),repeat=4) if sum(r)<=3)
    assert cap==4255
    for a,b in combinations(range(4),2):
        for x in range(1,256):
            for y in range(1,256):
                assert sum((c.mt[row(i,a)][x],c.mt[row(i,b)][y]) in hits
                           for i in range(4))<=2
    print('PASS heavy pairs, vertices, edges, sum of squares',len(hits),len(edges),cap)
    return F(cap,q**8)

def ratios():
    c=st.o.c
    def val(i,a):return (14,11,13,9)[(a-i)%4]
    def r(i,j,a):return c.mt[val(i,a)][c.inv[val(j,a)]]
    cases={(38,113),(38,236),(93,247)}
    for a in range(4):
        assert any(r(i,j,a)==53 for i in range(4) for j in range(4))
    for a,b in combinations(range(4),2):
        def pair(i,j):return tuple(sorted([r(i,j,a),r(i,j,b)]))
        for J in combinations(range(4),3):
            possible={min(pair(i,j),pair(j,i)) for i,j in combinations(J,2)}
            assert possible & cases
    print('PASS 4 single and 24 double inverse supports')

@lru_cache(None)
def distinct_input_lines():
    # Correct the n=0 case. A line in the third direction is possible.
    c=st.o.c
    heavy=set()
    for t in range(2,q):
        hist=Counter((c.inv[x]^c.inv[x^1],c.inv[x]^c.inv[x^t]) for x in range(q))
        e=sum(n*n for n in hist.values())
        assert e in (256,268)
        if e==268:heavy.add(t)
    assert len(heavy)==2
    m=(2,3,1,1)
    for i,j in combinations(range(4),2):
        assert len({c.mt[m[(i-r)%4]][c.inv[m[(j-r)%4]]] for r in range(4)})==4
    off=F(5,q*q)
    joint=t2**2/q**2+off**2*R2
    third=p2*(t2**3+(q-2)*off**3)
    assert joint<third
    bound=V2**2*joint+4*V2*p2**2*(third-joint)
    assert bound<R4*V2**2
    return joint,third

def two_bytes():
    # n joint inputs of the two, l line outputs of four active.
    distinct_input_lines()
    bound=[]
    for n in range(3):
        value=F(0)
        for l in range([1,3,4][n]):
            ways=comb(4,l)*([1,3,6,6] if n==2 else [1,2,2])[l]
            schur=sqrt(R2**(4-l)*p2**l)
            if n==0:schur=R4  # includes the possible third line, by distinct_input_lines
            if l==2:schur=min(schur,R2*p2**2)
            if l==3:schur=min(schur,p2**3)
            if l==0:energy=U2**n*V2**(2-n)
            elif l==1:energy=US if n==2 else sqrt(US*V2*p2**2)
            else:energy=U4 if n==2 else UP**2*V2
            value+=ways*energy*schur
        if n==2:
            value+=4*(F(5,q**2)**3*U2**2+t2**3*U4)
        bound.append(value)
    print('two active after adjacent S layers, 0,1,2 joint',*(float(x) for x in bound))
    return bound

def powers(data,g,weight,two,*,short_mass=simultaneous,pure=A):
    table,T,H,W,R=data
    w={h:max(x for a,x in weight.items() if len(a)>=h) for h in range(1,5)}
    results={}
    def contracted(t,u,m):
        # High part, squared length t, weight cap u, mass m.
        axis=min(t,3*min(m*m,B*u)/(Q-4))
        return sqrt(m*m/D+pure**2*t+(A**2-pure**2)*axis)
    for single in (True,False):
        z=st.zeros(single,True)
        def mean(j):
            return sum(comb(4,i)*z[i]*sqrt(w[4-i]) for i in range(5-j))
        if not single:
            # Keep the peak as well as the l2 bound on the summed response.
            total=F(539,L)
            assert B**2<=total and P**2<T0
            low=4*z[3]**2*(F(1,255*254)+BYTE**2*p2)
            high=min(total*w[j]+sum(comb(4,i)*z[i]*T0*w[4-i] for i in range(5-j,3))
                     for j in range(2,5))
            results[single]=(sqrt(g*low*w[1])+contracted(high,w[2],mean(2)))**2
            continue
        low=sqrt(g*short_mass()*U2*w[1])
        medium=[sqrt(two[n]*max(v for a,v in weight.items()
                                if len(a)==2 and a.count(0)==n)) for n in range(3)]
        triple=sqrt(F(8891,2048*q**2)*t2)
        mass4=max((triple+3*F(316,q**3))/q,m3/64)
        def part(all_joint):
            # Six two-byte supports. Two different lines have six orders.
            top=36*F(50 if all_joint else 320,q**4)
            base=max(medium[1],medium[2])
            return 6*mass4*base+top*max(F(0),medium[0]-base)
        candidates=[]
        for f,row in table.items():
            def high(k):
                return contracted(sum(x*weight[a] for a,x in row.items() if len(a)>=k),w[k],mean(k))
            one=low if len(f)==4 and not any(f) else F(0)
            cost=high(2)
            if len(f)==4:
                cost=min(cost,high(3)+part(not any(f)))
            if f==(0,0,0):
                cost=min(cost,high(3)+fa.short(3)[0]*medium[2])
            candidates.append(((one+cost)**2,f))
        results[single],f=max(candidates)
        print('single prefix maximizing profile',f)
    return results

def short_four(h):
    # Norm of the squared density by the diagonal and off-diagonal
    # parts before the final S. Disjoint supports contribute separately.
    k=5-h
    def score(rows):
        return sum((sqrt(F(508**k))*c+5**k*b**2)**2 for b,c in rows)/q**20
    val=score(fa.short_numerators(h))
    if h==2:
        val=max(val,score([(268,292),(36,276),(36,60),(36,60)]))
    return val

def fourth_moments(data):
    table,T,H,W,R=data
    # The origin observation requires only the pointwise fourth moment.
    moments={}
    for a,t in T.items():
        h=len(a)
        total=0
        for b,energy in table[a].items():
            ell=h+len(b)
            if ell==5:
                total+=short_four(h)
                continue
            else:
                peak=fa.regular_peak(ell,ell-a.count(0)-b.count(0))
            total+=energy*peak**2
        moments[a]=min(total,t*PT**2,H[a])
    return moments

def estimates(data,g,moments_fn=fourth_moments,power_fn=powers):
    ratios()
    two=two_bytes()
    table,T,H,W,R=data
    moment=moments_fn(data)
    weight={a:t*moment[a]/PT**2 for a,t in T.items()}
    f0=power_fn(data,g,weight,two)
    f3=power_fn(data,g,{a:t**3 for a,t in T.items()},two)
    f2={}
    for single in (True,False):
        z=st.zeros(single,True)
        line=sum(comb(4,i)*z[i]*sqrt(W[4-i]**3) for i in range(4))
        # Pass the combined squared cost in the units used by body().
        f2[single]=(4*PT**2*f0[single]+12*P**2*line**2/(Q-1))/(12*P*PT)
        print('prefix',single,'origin, line, combined x 2^160 and F3 x 2^200',
          float(f0[single]*2**160),float(line**2*2**160),
          float(f2[single]*2**160),float(f3[single]*2**200))
    return f2,f3


def rare(data,g,single,moments_fn=fourth_moments,peak=PT,last=F(43,q**4)):
    table,T,H,W,R=data
    moments=moments_fn(data)
    fourth={h:max(x for a,x in moments.items() if len(a)>=h) for h in W}
    z=st.zeros(single,True)
    if single:
        # Uniform bound on sums for each class of the first active column.
        triple=sqrt(F(8891,2048*q**2)*t2)
        zlist=[[1,z[1],0,0],[1,triple,fa.short(3)[0]/6,0],
               [1,max(p2/64,triple),max((triple+3*F(316,q**3))/q,m3/64),last]]
    else:zlist=[z]
    def averaged(t):
        return max(sum(comb(4,i)*prob[i]*t[4-i] for i in range(4)) for prob in zlist)
    m=averaged({h:t*t for h,t in W.items()})
    tail=60*P**2*averaged(W)+6*m+24*min(m,peak*averaged({h:t*sqrt(t) for h,t in W.items()}))
    m4=averaged(fourth)
    # One active byte of the observed star passes through a byte
    # transition before applying the short Gram estimate.
    post=min(sqrt(T0)*m,sqrt(W[2])*m+sqrt(g*(m*m/(255*254)+BYTE**2*m*m4)))
    pre=min(A*m,A*sqrt(m*m4))
    print('rare',single,'mass x 2^100, peak/mass and post/mass',
          float(m*2**100),float(m4/m),float(post/m))
    return m,tail,pre,post

