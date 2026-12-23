"""Second through fourth absolute moments of a conditional byte character.
Separate small support in one pair from merely having several line bytes.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from itertools import combinations_with_replacement,product
from axis_atoms import np,had,c
import mask_support as ms
from marked_column import sqrt,cc,st,v,q

@lru_cache(None)
def measure():
    H=had(np.eye(q,dtype=int))
    W=H[:,c.inv]@H
    x=np.arange(q)
    y=x[:,None]^x[None,:]
    stats={}
    for i in range(1,q):
        if i==1:
            t=had(W[1]**2)
            assert not (t%q).any()
            t=abs(t//q)
            assert t[0]==q
            t[0]=32
            assert t.max()<=32
        else:
            z=W[1,:,None]*W[i,None,:]*W[1^i][y]
            t=had(had(z).T).T
            assert not (t%q**2).any()
            t=abs(t//q**2)
            assert t[0,0]==q
            t[0,0]=64
            assert t.max()<=64
        counts=list(map(int,np.bincount(t.ravel())))
        for k in (2,3,4):
            d=sum(x**k*n for x,n in enumerate(counts))
            e=sum(x**(2*k)*n for x,n in enumerate(counts))
            j=(i>1,k)
            a,b=stats.get(j,(0,0))
            stats[j]=max(a,d),max(b,e*t.size-d*d)
    print('marked character sums, unnormalized variances',stats,flush=True)
    return stats

@lru_cache(None)
def regular(j,k,spectrum):
    a,b=measure()[j,k]
    return (a+sqrt(spectrum*b))/q**(1+int(j)+k)

@lru_cache(None)
def peak(k,h,l,r):
    cross=sqrt(sqrt(cc.joint4**(4-l)*F(132173,512)**l))/q**2 if h==4 else F(1)
    a=ms.nonzero_moment(r,True)
    z=ms.nonzero_moment(h,False)+3*a
    best=0
    for tags in combinations_with_replacement(range(1,5),k):
        val=F(0)
        for flags in product((0,1),repeat=k):
            req=[]
            w=F(1)
            for x,t in zip(tags,flags):
                u=F(1,4 if x==4 else 8)
                # Clip the exceptional value to u in measure(),
                # so its remaining contribution is exactly 1-u.
                w*=1-u if t else u
                if t:req.append(x)
            g=req.count(4)+max(req.count(i) for i in (1,2,3))
            if g>=4:continue
            prob=st.s.moment(g+1)
            if 4 in req or len(set(req))>=2:prob=min(prob,cross)
            if not req:
                w=min(w,max(regular(x==4,k,z if x==4 else a) for x in tags))
                for i,x in enumerate(tags):
                    for y in tags[:i]:
                        cap=sqrt(regular(x==4,2,z if x==4 else a)*
                                 regular(y==4,2,z if y==4 else a))
                        w=min(w,cap*F(1,4**(k-2)))
            val+=w*prob
        best=max(val,best)
    return best

def table(T):
    res={4:T}
    for k in (2,3):
        res[k]=st.s.conditioned(v.BYTE,v.p2,v.t2,F(1,64),Q=q,peak=F(1,64),
                               fiber_energy=F(760,q**4),obs=k,affine=True)
    return res

def classify(a):
    h=len(a)
    r=h-max(a.count(i) for i in (1,2,3))
    l=h-a.count(0)
    return h,l,r

def moments(T,aux,tab=None):
    if tab is None:tab=table(T)
    dense=cc.energy2()
    out={}
    for key in sorted(set(map(classify,T)),reverse=True):
        h,l,r=key
        assert r>=1
        cap=aux[l if h==4 else 8-h]
        E={k:q**(2*k)*max(vv for a,vv in yy.items() if classify(a)==key)-1
                for k,yy in tab.items()}
        if h==4 and l==0:E[2]=min(E[2],dense)
        assert min(E.values())>=0
        pk={k:peak(k,h,l,r) for k in tab}
        def moment(p):
            return 4*ms.one_byte(h,p,r,True)+sum(
                     comb(4,k)*E[k]*pk[k]**(p-2) for k in tab)
        out[key]=min(cap[0],1+moment(4)),min(cap[1],moment(8))
        print('marked spectrum',key,*(float(x) for x in out[key]))
    return out
