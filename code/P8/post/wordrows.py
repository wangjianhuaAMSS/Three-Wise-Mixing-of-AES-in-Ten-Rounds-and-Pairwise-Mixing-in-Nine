"""Fourth and lower absolute moments for the pair-label columns in the middle."""
from events import *
from math import ceil
import platform
from functools import lru_cache
from itertools import combinations
N=k*k
S=2**25
h0=F(520,65536)-F(k**3,Q)
gamma=q*h0*h0/k**3
pairs=tuple(combinations(range(4),2))
reps=tuple((0,t) for t in range(6))+tuple((1,t) for t in [0,1,2,4])
def shift(i,d):return pairs.index(tuple(sorted((x+d)%4 for x in pairs[i])))
def orbit(t,s):
    v=[(shift(t,d),shift(s,d)) for d in range(4)]
    z=set(v)&set(reps)
    assert len(z)==1
    return next(iter(z))
assert {orbit(t,s) for t in range(6) for s in range(6)}==set(reps)
@lru_cache(None)
def tables():
    P,L=at(1,1)
    assert (P.sum(1)==B).all() and (P.sum(0)==B).all()
    labels=np.arange(1,256)
    pos=[];tags=[]
    for i,j in pairs:
        A=mt[L[:,i],1:][:,:,None]^mt[L[:,j],1:][:,None,:]
        assert ((A==0).sum(0)<=1).all()
        T=np.full((k,k),-1,dtype=int)
        for m,X in enumerate(A):
            R=P.T@(X==0).astype(np.int64)@P
            assert (R<=520*256).all()
            b0=R==520*256
            assert (b0.sum(0)==1).all() and (b0.sum(1)==1).all() and (T[b0]==-1).all()
            T[b0]=m
        tags.append(T);pos.append(A)
    return np.array(pos),np.array(tags)
def inputs(cases):
    P,L=at(1,1)
    X,Y=tables()
    Z=[round(gamma*S) for v,t,s in cases if not v]
    return ' '.join(str(x) for obj in (P,X,Y,Z) for x in np.asarray(obj).ravel())+'\n'
def run(cases,filename=None):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'wordrows'
        flags=['-DACCELERATE_NEW_LAPACK','-framework','Accelerate'] if platform.system()=='Darwin' else ['-lblas']
        if '--portable' in sys.argv:flags=['-DPORTABLE']
        subprocess.run(['clang++','-std=c++17','-O3',str(here/'wordrows.cpp'),*flags,'-o',str(exe)],check=True)
        args=[str(exe)]+[str(v*100+t*10+s) for v,t,s in cases]
        if filename:
            with open(filename,'x') as fp:
                subprocess.run(args,input=inputs(cases),stdout=fp,text=True,check=True)
        else:return subprocess.run(args,input=inputs(cases),stdout=subprocess.PIPE,text=True,check=True).stdout


import sys
def safety():
    assert (F(130,64)**4<18 and b*F(520,65536)*F(130,64)**3<18)
    assert 16384*130**3*B<2**53 and 18*2**48<2**53
    assert 20*S*B<2**53 and k*(2*S)**2<2**63
    assert F(66432,2**20)**2>=F(520,65536)-F(1,k)
    assert 324*S*S+65535<2**63 and k*(324*S*S//65536+1)<2**63
    assert 66432*2*S+1048575<2**63 and 16*N*S**4<2**127
    assert abs(F(2**48+65536,2**48)-F(q,Q))*S<F(1,10)
    for v,r,e in ((56,172,4),(48,108,3)):
        t=1-F(v,64)
        assert max(abs((k+t)**j*(t-1)**(4-j)-t**4) for j in (0,1))<=r
        assert S*(F(2*r,Q)+F(q,Q**2))<=e-1
        assert F(130-v,64)**4+b*F(520,65536)*F(130-v,64)**3<8
    for i,j in pairs:
        assert all(0<x<256 for x in at(1,1)[1][:,[i,j]].flat)
    tables()

counts=(1,3,7,15,31,63,127,k)
cases=tuple((v,t,s) for v in (0,56) for t,s in reps)
@lru_cache(None)
def raw():
    content=(here/'wordrows.txt').read_text()
    ans={}
    if '--full' in sys.argv:assert run(cases)==content
    rows=[tuple(map(int,x.split())) for x in content.splitlines()]
    assert [x[:4] for x in rows]==[(*key,r) for key in cases for r in range(2)]
    for v,t,s,r,*a in rows:
        assert len(a)==28 and all(0<x<2**127 for x in a)
        d={(N,p):F(x,S**p) for p,x in enumerate(a[:4],1)}
        d.update({(c,p):F(a[4+i*3+p-1],S**p) for i,c in enumerate(counts) for p in range(1,4)})
        assert all(d[c,p]<=d[u,p] for c,u in zip(counts,counts[1:]) for p in (1,2,3))
        ans[v,t,s,r]=d
    return ans
@lru_cache(None)
def power(v,t,s,r,p,c=N):
    i,j=orbit(t,s)
    A=raw()[v,i,j,int(r)]
    assert 0<c<=N and p in range(1,5)
    H=A[N,p]
    if c<=k:
        x=A[1,1]
        H=min(H,c*x**p)
        for a in counts:
            if p<=3:H=min(H,A[a,p]+max(0,c-a)*x**p)
    return H
if __name__=='__main__':
    safety()
    for v,t,s in cases:
        print(v,t,s,*[float(power(v,t,s,r,p)) for r in range(2) for p in (3,4)],flush=True)
    print('PASS absolute row moments for two dual input bytes, with or without physical weighting')

