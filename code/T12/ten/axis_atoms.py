"""Column energies on the nondegenerate indices of the five adapted bases.
All certificate comparisons use exact integers or rational numbers.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations,product
from functools import lru_cache
import numpy as np
import certificate as c

CAP=F(9,2**41)
BRIDGE_CAP=F('2.10')/2**40
WALSH_CAP=F('1.34')/2**40
alpha2=F(19,256)**2
d2=F(260,65536)
p2=F(520,65536)
m4=F(21,10**10)

def had(v):
    a=np.array(v,dtype=np.int64,copy=True,order="C")
    h=1
    while h<a.shape[-1]:
        w=a.reshape(-1,2,h)
        x,y=w[:,0,:].copy(),w[:,1,:].copy()
        w[:,0,:],w[:,1,:]=x+y,x-y
        h*=2
    return a

def fourth(z,p):
    # Round squares up in units 2^-30. Even the sum of 65536
    # worst-case fourth powers fits in signed 64 bits.
    assert abs(z).max()<=(1<<p)//64 and p<=32
    t=2*p-30
    g=(z*z+(1<<t)-1)>>t
    assert 65536*(2**18)**2<2**63
    return int((g*g).sum())

def byte(tighter=False):
    x=np.arange(256)
    H=had(np.eye(256,dtype=int))
    I=np.array(c.inv)
    a=H[:,I]
    W=a@H
    assert abs(W[1:]).max()==32
    y=x[None,:]^x[:,None]
    A=np.array((I^I[x^1])==x[:,None],dtype=np.int64)
    for mix in (False,True):
        high=peak=line=gram=0
        for v in range(1 if mix else 2,256):
            if mix:
                z=((A*H[v])@a.T)*W[v,None,:]
                p=had(z)
                u=[(z,16),(p,20),(had(z.T),20),(had(p.T),24),(had(p[x[None,:],y]),24)]
            else:
                z=W[1,:,None]*W[v,None,:]*W[1^v][y]
                p=had(z)
                u=[(z,24),(p,28),(had(z.T),28),(had(z[x[None,:],y]),28),(had(p.T),32)]
            # The zero frequency is not present on either axis.
            assert not z[0].any() and not z[:,0].any()
            if tighter:
                # Diagonal entry of the uncentered byte Gram matrix.
                amin=F('.00389' if mix else '.0039')
                assert int((z*z).sum())>=amin*2**(32 if mix else 48)
            assert abs(z).max()<=2**15
            peak=max(peak,int(abs(z).max()))
            high=max(high,int((z*z).sum()))
            line=max(line,int((z*z).sum(axis=0).max()),int((z*z).sum(axis=1).max()))
            if not mix:
                assert not z.diagonal().any()
                line=max(line,int((z[x[None,:],y]**2).sum(axis=1).max()))
            gram=max(gram,max(fourth(t,b) for t,b in u))
        den=2**(32 if mix else 48)
        assert high<=d2*den and line*4096<=den and peak**2*2**18<=den
        assert gram<=m4*2**60
        if tighter:
            # H=S^* S. Off-diagonal bound by positivity of alpha^2 I+J-H.
            j0=F(2 if mix else 1,255*254)
            off=alpha2+2*j0-amin
            v=d2*(d2**4+off**2*(j0+alpha2*d2-amin**2))
            assert v<(BRIDGE_CAP if mix else WALSH_CAP)
            print('PASS one active byte, mixed',mix,'x 2^40',float(v*2**40))
        print('PASS mixed' if mix else 'PASS full Walsh',
              'energy, slice, peak squared, max fourth',F(high,den),
              F(line,den),F(peak**2,den),F(gram,2**60),flush=True)
    dense=alpha2**4*d2**3*p2+5*m4*d2*p2/F('.84')
    assert dense<CAP
    if tighter:assert dense<WALSH_CAP
    print('PASS dense bound x 2^40 (display)',float(dense*2**40))

@lru_cache(None)
def starcost(mix,phase,s,t,k,n):
    # k free full outputs averaged over both local indices.
    w=F(256)**n/255**(s-t-k)/(255*254)**k
    if mix:
        w*=1+F(2**k-1,256) if phase and k>=3 else 2**k
    return min(1,w)*alpha2**t

@lru_cache(None)
def coeff(code):
    b=F(1)
    for h,d in code:
        b*=((F(1,2**18),F(1,4096),d2)[d] if h else (F(1,4096),p2)[d])
    return b

def sparse(R,mix,tighter=False,multi=False,by_size=None,extra=None):
    if multi:assert tighter and not mix
    k=2 if mix else 3
    P=c.P
    alph=[0,*range(1,k+1),4]
    # In the mixed basis only two independent zero masks occur.
    # All dimension calculations then only use the MDS property.
    patterns=[]
    for f in product(alph,repeat=4):
        h=4-f.count(4)
        if not h or any(f.count(i)==h for i in range(1,k+1)):continue
        support=[i for i in range(4) if f[i]!=4]
        z=sum(x*P[i] for i,x in enumerate(f))
        patterns.append((f,h,z,support))
    worst=F(0)
    seen=set()
    for f,h,row,support in patterns:
        if h==4 and f.count(0)>=3:continue
        if tighter and h==1:continue
        # Two different axes and the three-joint case have separate
        # certificates in repeated_atoms.py.
        if multi and (f.count(0)>=3 or (h==2 and not f.count(0))):continue
        # Permute the two (or three) axes. Keep all placement patterns.
        key=tuple(tuple(i for i,a in enumerate(f) if a==x) for x in alph)
        cl=key[0],key[-1],tuple(sorted(key[1:-1]))
        if cl in seen:continue
        seen.add(cl)
        total=Counter()
        orders=list(permutations(support))
        phase=(f.count(0)==3 and h==3)
        for g,s,col,sites in patterns:
            z=row+625*col
            r=R[z]
            if r==8:continue
            if any(R[z+j*P[i]]==r for i,x in enumerate(f+g) if x!=4
                   for j in (range(1,k+1) if x==0 else [4-x])):continue
            mass=F(1)
            for order in orders:
                w=z
                code=[]
                for i in order:
                    end=w+(4-f[i])*P[i]
                    code.append((f[i]==0,R[end]-R[w]))
                    w=end
                mass=min(mass,coeff(tuple(sorted(code))))
            if extra is not None:
                mass=extra.mass(f,g,mass)
                if not mass:continue
            for mask in range(1<<s):
                if tighter and not mix and g==(0,0,0,0) and not mask:continue
                w=z
                raw=0
                rem=0
                for j,i in enumerate(sites):
                    if mask>>j&1:
                        raw+=1
                        w+=(4-g[i])*P[i+4]
                    elif g[i]==0:rem+=1
                weight=starcost(mix,phase,s,raw,rem,8-R[w])
                if multi and raw==s:
                    # All active indices are raw. With 4-s fixed zero
                    # outputs, h+s-4 others suffice to determine the rest.
                    assert s+h>=5
                    weight*=(d2/alpha2)**min(g.count(0),4-h)
                if extra is not None:
                    weight=extra.weight(f,g,raw,weight)
                total[mass,weight]+=1
        val=sum(a*d*n for (a,d),n in total.items())
        if tighter and not mix:
            # The all-inclusive flag has known amplitude 256^-4.
            # Solve for the fully distinct flag in terms of the others.
            from fourth import root
            overlap2=F(255*254,256**2)**4
            val+=(F(1,256**4)+root((1-overlap2)*val))**2/overlap2
        if by_size is not None:by_size[h]=max(val,by_size.get(h,F(0)))
        if val>worst:worst=val; worst_at=f
    print('sparse mixed',mix,'profiles',len(seen),'worst at',worst_at,
          'times 2^40 (display)',float(worst*2**40),flush=True)
    assert worst<CAP
    if tighter:assert worst<(BRIDGE_CAP if mix else WALSH_CAP)
    if multi:
        assert len(seen)==115
        return worst

def certify(R=None,tighter=False):
    if R is None:R=c.make_matrix()
    from optimize import triples
    point=triples(256,F(19,256),F(1,64),p2,F(268,65536))
    assert point<CAP
    if tighter:assert point<BRIDGE_CAP
    print('PASS nondegenerate point atoms x 2^40 (display)',float(point*2**40))
    byte(tighter)
    for mix in (False,True):
        sparse(R,mix,tighter)
        if not mix:sparse([R[x//625+(x%625)*625] for x in range(625**2)],mix,tighter)
    if tighter:print('PASS tightened atoms',BRIDGE_CAP,WALSH_CAP)
    print('PASS nondegenerate word atoms < 9 x 2^-41',flush=True)

def slices():
    # Orthogonal Walsh blocks for a single fixed nonzero mask. The
    # signed conditional difference matrix times W[1,k] has scale 256^2.
    x=np.arange(256)
    H=had(np.eye(256,dtype=int))
    I=np.array(c.inv)
    W=H[:,I]@H
    z=I[x[None,:]^x[:,None]]^I
    g=0
    for k in range(1,256):
        w=int(W[1,k])
        if abs(w)<=8:continue
        signs=H[1]*H[k,I]
        T=np.zeros((256,256),dtype=np.int64)
        np.add.at(T,(x[:,None],z),signs)
        assert abs(T).max()<=256
        R=T@T.T
        g=max(g,int(abs(R).sum(axis=1).max())*w*w)
    beta=F(1,1024)
    assert g<=beta*256**4
    from math import comb
    for h in range(1,5):
        val=F(0)
        for z in range(h):
            for t in range(5-z):
                val+=comb(4,z)*comb(4-z,t)*alpha2**t*256**max(0,h-z-t)*beta**z*p2**(h-z)/255**(4-z-t)
        assert min(val,p2**h)<F('4e-9')
        if h==1:assert val<F('5.42e-10')
    print('PASS fixed nonzero mask, byte block squared < 1/1024, word slice squared < 4e-9')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    certify()
    slices()
