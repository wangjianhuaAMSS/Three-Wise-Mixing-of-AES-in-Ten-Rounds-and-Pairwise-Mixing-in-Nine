"""Refined bounds for genuine and full three-point errors after ten rounds.
Run with Python 3, NumPy, and assertions enabled. Uses the previous operator
and atom estimates. --full recomputes the previous upper-bound certificates.
"""
from fractions import Fraction as F
from itertools import product
from math import comb
from collections import Counter
import sys
import numpy as np
import certificate as c
import refine as r
import optimize as b
import ten as old
import sources as s
import pure_upper as prev

N,M,Q,D,L=prev.N,prev.M,prev.Q,prev.D,prev.L
A,B,T0,P,PT=prev.A,prev.B,prev.T,prev.P,prev.PT
RHO,SIGMA=prev.RHO,prev.SIGMA
sqrt=s.upper_sqrt
H4=F(1080)
H=(sqrt(F(638,65536))+F(1,64))**8
beta=F(32,256)+F(7,8)*F(1,64)

def byte_checks():
    # Integer spectra after division by 2. The zero frequency (or,
    # for a line, the entire annihilator) is removed before taking powers.
    P8=T8=energy=0
    I=c.inv
    for t in range(1,256):
        cnt=Counter((I[u]^I[u^1],I[u]^I[u^t]) for u in range(256))
        if t>1:
            for j in range(3):
                a=Counter()
                for (x,y),m in cnt.items():
                    a[(x,y,x^y)[j]]+=m*m
                energy=max(energy,sum(z*z for z in a.values()))
        v=np.zeros(65536,dtype=np.int64)
        for (x,y),m in cnt.items():v[x+256*y]=m
        for j in range(16):
            w=v.reshape(-1,2,1<<j)
            a,b0=w[:,0].copy(),w[:,1].copy()
            w[:,0],w[:,1]=a+b0,a-b0
        assert v[0]==256 and np.all(v%2==0)
        if t==1:
            mask=v==256
            assert int(mask.sum())==256
            v[mask]=0
            assert max(abs(v))==32
            P8=256+F(int(((v//2)**8).sum()),128**8)
        else:
            v[0]=0
            assert abs(v).max()<=64 and 65536*32**8<2**63
            T8=max(T8,1+F(int(((v//2)**8).sum()),128**8))
    print('byte squared-fiber certificate',energy,'/ 256^4, eighth moments',T8,P8,flush=True)
    assert energy<=760
    # Moments on an axis and on its complement. Each nonconstant
    # single-difference mask has 256 lifts, two on the axes.
    for p,full,line,a,j in [(4,F(8891,2048),F(132173,512),F('.304'),F('1.354')),
                            (8,T8,P8,F('.2'),F('.452'))]:
        assert line/256-1<a**p
        assert max(full-1,254*(line/256-1))<j**p
        val=mask_moment(p,a,j)
        print('whole-word moment',p,float(val))
        if p==4:assert val<H4
        else:assert val-1<F('.0115')
    assert mask_moment(4,F('.304'),F('1.354'),True)<423
    assert mask_moment(8,F('.2'),F('.452'),True)<F('1.0071')
    return F('.0115')

def mask_moment(p,a,j,dense=False,cross=None):
    # 0 = constant, 1..3 = pure-pair axis, 4 = remaining masks.
    u,v=(4,16) if p==4 else (2,4)
    total=F(0)
    for tags in product(range(5),repeat=4):
        t=[x for x in tags if x]
        h=F(0)
        for flags in product((0,1),repeat=len(t)):
            coeff=F(1)
            req=[]
            for x,flag in zip(t,flags):
                if flag:req.append(x)
                if x==4:coeff*=v-j if flag else j
                else:coeff*=u-a if flag else a
            k=req.count(4)+max(req.count(i) for i in range(1,4))
            if k<4:
                prob=s.moment(k+1)
                if dense and (4 in req or len(set(req))>=2):
                    prob=min(prob,F(8891,2048*65536))
                if cross is not None and (4 in req or len(set(req))>=2):
                    prob=min(prob,cross)
                h+=coeff*prob
        total+=h**p
    return total

def profiles():
    table=s.conditioned(r.BYTE,F(520,65536),F(268,65536),F(1,64),
                        Q=256,peak=F(1,64),fiber_energy=F(760,256**4))
    bound={h:min(T0,max(v for k,v in table.items() if len(k)>=h)) for h in range(1,5)}
    assert B**2<H4/L
    for h in range(1,5):
        print('word source, minimum active bytes',h,'times 2^40',float(bound[h]*2**40))
    return bound,table[0,0,0,0]

def cost(f,T,centered8,H4,beta=beta):
    t=f.count(5)
    z=f.count(4)
    n=f.count(0)
    l=4-t-z-n
    a=z+max(f.count(i) for i in (1,2,3))
    w=D**n*(Q-1)**l
    if n==4:
        return max(12*B,1-F(w,M))**2/w
    if n==3 and l==1:
        rare=12*B*P**2+156*T**2
        err=beta**2*(Q*B-1)/Q+3*B**2+8*H4/L+abs(F(1,Q)-F(w,M))+rare
        return err**2/w
    if t==1 and n==3:
        return A**2*((1+centered8)/L-(1-12*B)**2/D)/D**3
    if t==2 and n==2:return A**4*(H4/L)**2/D**2
    if t==3 and n==1:return A**6*T*T*H4/L/D
    val=old.cap(f,H,A,B,T,PT)
    if a==1 and z==0 and l==1 and t in (1,2):
        val=min(val,A**(2*t)*T**t*B**2/w)
    if a==1 and 2*z+l==2:
        if t==0:val=min(val,(H4/L)**2/w)
        if t in (1,2):val=min(val,A**(2*t)*T**(2+t)/w)
        if t==1:val=min(val,A**2*(H4/L)*T**2/w)
    if a==2 and 2*z+l==3 and t==1:
        val=min(val,A**2*T*B*T*P**2/w)
    if z==l==1 and t==2:
        val=min(val,A**4*(P*PT*T)**2/w)
    if z==0 and l==t==a==2:
        val=min(val,A**4*T**2*P**4/w)
    # Subtracting the ideal mean affects all coarse atoms, including
    # the sparse labels that have no retained positive mass.
    if t==0:val+=F(w,M**2)
    return val

def triple_main(bounds,dense,centered8,beta=beta):
    # All four second-box inputs are distinct triples of words.
    # For each fixed input, group by its least active byte count.
    body=rare=avg=F(0)
    assert B**2<T0
    byte=F(268,65536)
    p2=s.moment(2)
    onezero=max(byte+3*p2*F(520,65536)+p2**2,F(1,64**2))
    # Three zero byte positions in one initially active word.
    moment4=F(508,256**4)
    cap0=sqrt(sum(cost(f,dense,F('.0071'),F(423),beta) for f in product(range(6),repeat=4)))
    assert dense<bounds[4]
    body=cap0
    avg=dense
    for h,T in bounds.items():
        m=min(F(1),F(4*comb(4,h),64**(4-h)))
        if h==3:m=min(m,max(4*p2,16*onezero))
        if h==4:m=min(m,48*(p2+p2**2))
        cap=sqrt(sum(cost(f,T,centered8,H4,beta) for f in product(range(6),repeat=4)))
        assert cap>=cap0
        y=m*(cap-cap0)
        body+=y
        avg+=m*(T-dense)
        rare+=m*(12*B*P**2+156*T**2)
        print('least weight',h,'extra body times 2^129',float(y*2**129))
    rare+=12*B*P**2+156*dense**2
    # Carry the weights through the averaging of the remaining column.
    def last(power):
        prior=max(T0**power*H4/L,
                  T0**power*(4*moment4**2*byte)
                  +max(bounds[max(2,5-k)]**power*bounds[k] for k in range(1,5)))
        mean2=avg**2 if power==2 else avg**2*T0
        return mean2/D+A**2*prior
    three=A**3*sqrt(12*P*PT*last(2))
    four=A**4*sqrt(last(3))
    print('body, three, four times 2^129',*(float(x*2**129) for x in (body,three,four)))
    return sqrt(body**2+three**2+four**2),rare

def two_line_mass(with_three=False):
    from ten_pair import rot
    ratios=set()
    for v,i,j,a,d in product(range(4),repeat=5):
        if i==j or a==d:continue
        def q(t):return c.mt[s.coeff(v,t,d)][c.inv[s.coeff(v,t,a)]]
        ratios.add(c.mt[q(i)][c.inv[q(j)]])
    assert len(ratios)==16 and not {0,1}&ratios
    if with_three:
        from itertools import permutations
        slopes=set()
        for v in range(4):
            for a,d in permutations(range(4),2):
                z=[c.mt[s.coeff(v,t,d)][c.inv[s.coeff(v,t,a)]] for t in range(4)]
                for i,j,k in permutations(z,3):
                    slopes.add(c.mt[i^k][c.inv[j^k]])
        assert len(slopes)==36 and not {0,1}&slopes
        ratios.update(slopes)
    number=len(ratios)
    x=np.arange(256,dtype=np.int64)
    S=np.array([z^rot(z,1)^rot(z,2)^rot(z,3)^rot(z,4)^99 for z in c.inv],dtype=np.int64)
    DDT=S[x[None,:]^x[:,None]]^S
    peak=0
    while ratios:
        j=min(ratios)
        # Relabeling the three points just permutes 1, j and 1+j.
        ratios-={j,c.inv[j],j^1,c.inv[j]^1,c.inv[j^1],c.inv[j^1]^1}
        p=np.array(list(c.mt[j]))[DDT[1:]]
        for a in range(1,256):
            z=(DDT[a]^p)+256*x[:255,None]
            peak=max(peak,int(np.bincount(z.ravel()).max()))
    print('mixed ratios',number,'maximum multiplicity',peak)
    if with_three:return peak
    assert peak==10
    return max(T0,P**2,sqrt(B*PT)*F(peak+4,256)**2)

def exceptional(table,weights):
    out=[]
    for j in (1,2):
        v=max(x for f,x in table.items() if len(f)-max(f.count(i) for i in (1,2,3))==j)
        out.append(3*comb(4,j)*B*P**(3-j)*sqrt(v))
    few=s.conditioned(A,B,weights[2],PT,out_bt=T0)
    def single(tab):
        return max(tab[0,0,0,i] for i in (1,2,3))
    out.append(12*B*sqrt(single(few))+12*3*4*P*F(1,64**3)*sqrt(single(table)))
    out.append(4*T0*sqrt(few[0,0,0])+4*3*4*P*F(1,64**3)*sqrt(table[0,0,0]))
    def double(tab):
        return max(tab[0,0,i,j] for i,j in ((1,2),(1,3),(2,3)))
    out.append(36*two_line_mass()*sqrt(double(few))
               +12*3*4*P*F(1,64**3)*sqrt(double(table)))
    out.append(24*T0*sqrt(table[0,1,2,3]))
    print('exception terms times 2^129',*(float(x*2**129) for x in out))
    assert old.rare_mass()==12*old.B*P**2+156*old.T**2
    return sum(out)

def pair6(beta=beta,sigma=SIGMA,sharpen=False):
    # Estimates use N rather than N-1 for the final Cauchy factor.
    delta=Q*B-1
    sq=F(0)
    for z in range(4):
        k=4-z
        w=(Q-1)**k
        target=F(w,N-1)
        if z==0:
            deviation=max(4*B,1-target)
        elif z==1:
            deviation=beta**2*delta/Q+3*B**2+abs(F(1,Q)-target)
        elif z==2:
            deviation=max(B**2,target)
        else:
            deviation=max(B*P**2,target)
        sq+=comb(4,z)*deviation**2/w
        for t in range(1,k+1):
            v=P**(2*z)*B**t
            if z==0 and t==1:
                v=(1+beta**6*delta)/Q-(1-4*B)**2/(Q-1)
            if sharpen and z==0 and t==2:
                v=(1+beta**2*delta)**2/Q**2-(1-4*B)**2/(Q-1)**2
            if sharpen and z==1 and t==1:
                v=min(v,B**3)
            assert v>0
            sq+=comb(4,z)*comb(k,t)*A**(2*t)*v/(Q-1)**(k-t)
    exc=4*B*sqrt(b.pair_source(Q,A,P,B))
    term=sqrt(F(M*3,4*(N-4)))*sigma*(sqrt(sq)+exc)
    print('pair, scaled by 2^76',float(term*2**76))
    return term

def check(full=False):
    if full:prev.bound(True)
    c8=byte_checks()
    print('word centered eighth moment <',float(c8))
    weights,dense=profiles()
    table=s.conditioned(A,B,T0,PT)
    body,rare=triple_main(weights,dense,c8)
    exc=exceptional(table,weights)
    pairs=pair6()
    direct=sqrt(F(M,4))*RHO*(body+exc)
    tail=(1+sqrt(F(M*3,4*(N-4))*B)*SIGMA)*rare
    pure=direct+tail
    total=sqrt(direct**2+pairs**2)+tail
    print('direct, rare, pairs, pure, TV times 2^76 (display)',
          *(float(x*2**76) for x in (direct,tail,pairs,pure,total)))
    assert 2**76*pure<F('.966') and 2**76*total<F('.970')
    print('PASS projected residual and full TV < 2^-76')
    return pure,total

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    check('--full' in sys.argv)
