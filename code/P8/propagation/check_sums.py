"""Independent position counts and squared coefficients for all three path sums.
Enumerate labeled columns, expand their endpoints, and then forget positions.
No tabulated combinatorial coefficients or graph shapes are used as inputs.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
import high,low,start
q=2**32
sigma=F(q,q-1)

def positions():
    n=Counter()
    outer=Counter()
    highmid=Counter()
    lowmid=Counter()
    for word in product(range(3),repeat=4):
        i=word.count(2)
        u=word.count(1)
        if i+u==0:continue
        tp=i,i+u
        n[tp]+=1
        for bits in product(range(2),repeat=u):
            outer[tp,sum(bits)]+=1
            if i==2:
                for right in product(range(2),repeat=u):
                    lowmid[2+u,sum(bits),sum(right)]+=1
    for marked in product(range(2),repeat=4):
        l=sum(marked)
        if l<3:continue
        for mid in product(range(2),repeat=2*(4-l)):
            highmid[l,sum(mid[0::2]),sum(mid[1::2])]+=1
    assert sum(n.values())==80 and sum(outer.values())==255
    assert n==high.multiplicity and set(n)==set(high.types)
    # Sum over positions in each type with a Cauchy factor at each endpoint.
    E={}
    for (tp,a),z in outer.items():
        i,t=tp
        E[tp,a]=F(z*z,n[tp])*sigma**(t-i)/q**(t-i-a)
    H={(l,m,h):F(z*z)*sigma**(2*(4-l))/q**abs(m-h)
       for (l,m,h),z in highmid.items()}
    L={(v,m,h):F(z*z)*sigma**(2*(v-2))/q**(2*(v-2)-m-h)
       for (v,m,h),z in lowmid.items()}
    return n,E,H,L

def dimension(open_count,constant_count):
    # Shortening from an eight-word graph of dimension four and then puncturing.
    zeros=8-open_count-constant_count
    left=max(4-zeros,0)
    right=open_count-left
    return min(left,right),int(left>right)

def validate(expected,observed):
    actual={}
    for index,x in observed:
        assert index not in actual and isinstance(x,F) and x>0
        actual[index]=x*x
    assert set(actual)==set(expected)
    for index,y in expected.items():
        assert y>0 and y<=actual[index]<=y*(1+F(1,2**64)),index
    return len(actual)

def check():
    n,E,H,L=positions()
    aH={}
    aL={}
    aS={}
    aF={}
    all_high=0
    for ((i,t),a),x in E.items():
        for ((j,v),b),y in E.items():
            for (l,m,h),z in H.items():
                all_high+=1
                s,f=dimension(i+l,a+m)
                r,d=dimension(j+l,b+h)
                if s<1 or r<1:continue
                aH[(i,t),(j,v),(i,j,a,b,l,m,h),s,r,f,d]=x*y*z*2**164
            if j>2:continue
            if i+j:
                s,f=dimension(i+j,a+b)
                if s>0:
                    # Before the common parameter is replicated at either endpoint.
                    power=i+j-4-s+max(0,s-i)+max(0,s-j)
                    aS[(i,t),(j,v),(a,b,s,f)]=x*y*2**82*F(q)**power
            if i>2:continue
            for (u,m,h),z in L.items():
                s,f=dimension(i+2,a+m)
                r,d=dimension(j+2,b+h)
                if min(s,r)>0:
                    aL[(i,t),(j,v),u,(a,b,m,h,s,r,f,d)]=x*y*z*2**164
        if i>2:continue
        for (l,m,h),z in H.items():
            s,f=dimension(i+l,a+m)
            if s<1:continue
            for w in range(1,5):
                if (4-w)+(4-l-h)>=4:continue
                power=5+i+l-4-s+max(0,s-i)
                aF[w,(i,t),(i,a,l,m,h,s,f)]=x*z*2**82*F(q)**power
    def highs():
        for li,rj,args,c,r,d in high.shapes():
            s,r0,f,d0=high.pars(*args)
            assert r==r0 and d==d0
            yield (li,rj,args,s,r,f,d),c
    a=validate(aH,highs())
    b=validate(aS,((((i,t),(j,v),idx),c)
               for (i,t),(j,v) in product(n,repeat=2) if i+j>0 and j<=2
               for idx,c in low.step_terms(i,t,j,v)))
    c=validate(aL,((((i,t),(j,v),u,idx),c)
               for (i,t),(j,v) in product(n,repeat=2) if max(i,j)<=2
               for u in [2,3,4] for idx,c in low.joint_terms(i,t,j,v,u)))
    d=validate(aF,(((w,(i,t),idx),c)
               for i,t in n if i<=2 for w in range(1,5) for idx,c in start.layout(w,i,t)))
    # Exact centered entries when neither endpoint has a mark.
    counts=[1]
    for u in range(1,9):
        counts.append(q**max(0,u-4)-sum(counts[sum(x)] for x in product(range(2),repeat=u) if not all(x)))
    assert min(counts)>=0
    for t,v in product(range(1,5),repeat=2):
        u=t+v
        num=counts[u]-F((q-1)**u,q**4-1)
        exact2=2**82*n[0,t]*n[0,v]*num*num/(q-1)**u
        x,y,z=low.step(8,0,t,0,v)
        assert not x+y and exact2<=z*z<=exact2*(1+F(1,2**64))
    assert all_high==5780 and a==3050
    print('PASS position expansion, high {}/{}, single {}, centered 16, joint {}, first {}'.format(
        a,all_high,b,c,d))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O.')
    check()
