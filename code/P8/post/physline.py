"""A three-dimensional physical hyperplane against a dual line."""
from events import *
import hypergrid as hg,backpair,quad
from supportline import root3
from itertools import permutations,combinations_with_replacement
from math import prod,factorial
from collections import Counter
N=1<<21
sig=F(q,Q)
@lru_cache(None)
def data1():
    P,L=at(1,1)
    X=W[1:,1:]@P
    assert np.all(X%16==0)
    X=X//16
    assert abs(X).max()<=32 and set(L.flat)=={1,2,3}
    G=X.T@X
    assert (np.diag(G)==67584).all()
    np.fill_diagonal(G,0)
    assert abs(G).max()<=1024
    U={c:X[:,mt[c,1:]-1] for c in set(L.flat)}
    return P,L,U
def grid():
    P,L,U=data1()
    out={}
    for h in [1,2]:
        vals=Counter()
        for pair in sorted(set(combinations_with_replacement([1,2,3],h))):
            if h==2 and pair in [(2,2),(3,3)]:continue
            X=U[pair[0]]
            if h==2:X=(X[:,None,:]*U[pair[1]][None,:,:]).reshape(k*k,k)
            assert 32**h*B<2**53
            D=1<<(8*h+12)
            y=(X.astype(float)@P.astype(float)).astype(np.int64)
            assert int(abs(y).max())<=32**h*B
            y=(abs(y)+D//N)//(D//N) if D>=N else abs(y)*(N//D)+1
            assert N<Q
            assert int(y.max())**2*k*k<2**63
            V=(y*y).reshape(k,-1,k)
            def squared(z):
                z=z.reshape(-1,k)
                assert int(z.max())**2<2**63
                return int((z*z).sum(0,dtype=object).max())
            vals['mass']=max(vals['mass'],int(V.sum((0,1)).max()))
            vals['peak']=max(vals['peak'],int(V.max()))
            vals['last']=max(vals['last'],squared(V))
            if h==2:
                for i in (0,1):
                    z=V.sum(i)
                    vals['first']=max(vals['first'],squared(z))
                    vals['slice']=max(vals['slice'],int(z.max()))
        out[str(h)]=dict(vals)
    return out
import json
raw=here/'physline.json'
@lru_cache(None)
def param():
    T=json.loads(raw.read_text())
    assert all(min(row.values())>0 for row in T.values())
    return {int(h):{t:F(x,N**(4 if t in ['first','last'] else 2)) for t,x in rec.items()} for h,rec in T.items()}
@lru_cache(None)
def cap(h,r):
    assert 1<=h<=4 and 0<=r<=h
    P,L,U=data1()
    if h<=2:
        V=param()[h]
        return V['mass' if r==0 else 'peak' if r==h else 'slice']
    rho=F(520,65536)
    if r==h:
        c=F(350,65536)
        assert all(int(((v*v)@P).max())<=350*B for v in U.values())
        return (c/8**(r-2)+F(1,Q))**2
    if r==0:z=rho;v=F(1)
    else:
        assert 32**(2*r)*64*B<2**63
        z=F(max(int(((x**(2*r))@(P*P)).max()) for x in U.values()),B**2*256**(2*r))
        v=F(max(int(((abs(x)**r)@P).max()) for x in U.values()),B*256**r)
    s=h-r
    w=min(F(324,256)*F(33,32)**(s-1)*z,F(33,32)**s*z+F(1,64)**s*v*v)
    return (up(w)+up(k**s)/Q)**2
@lru_cache(None)
def root(x,t):
    m=t*12
    assert t>=0 and m.denominator==1
    return up(up(root3(x)))**int(m)
@lru_cache(None)
def rate(row):
    h=len(row)
    p=[F(1,z) for z in sorted(row)]+[F(0)]
    val=root(cap(h,0),1-2*p[0])
    for r in range(1,h+1):
        v=cap(h,r)*cap(h,0)
        if h<=2:v=min(v,param()[h]['last' if r==h else 'first'])
        val*=root(v,p[r-1]-p[r])
    return val
@lru_cache(None)
def budget(row):
    def steps(seq):
        seen=0
        for m in seq:
            yield cap(m.bit_count(),(m&~seen).bit_count())
            seen|=m
    c=min(prod(steps(seq)) for seq in set(permutations(row)))
    t=[sum(m>>a&1 for m in row) for a in range(4)]
    y=prod(rate(tuple(t[a] for a in range(4) if m>>a&1)) for m in row)
    return min(c,y)
def sparse():
    v=F(0)
    for row in combinations_with_replacement(range(1,16),4):
        if any(sum(m>>a&1 for m in row)==1 for a in range(4)):continue
        mult=24//prod(factorial(n) for n in Counter(row).values())
        v+=mult*budget(row)
    return up(q*1020*v)
@lru_cache(None)
def rare():
    P,L=at(0,0)
    assert (P%32==0).all()
    P=P//32
    T=W[1:,1:]@P
    assert abs(T).max()<=16 and max(P.sum(0))==128 and 128**3<Q
    assert (16*16*128+1)**2*(6*4*k)<2**63
    z=0
    for c in range(4):
        s=0
        for r,(i,j) in enumerate(hg.pairs):
            x,y=np.nonzero(hg.tags(r))
            assert len(x)==4*k
            X=T[x[:,None],mt[L[i,c],1:]-1]
            Y=T[y[:,None],mt[L[j,c],1:]-1]
            s=s+((abs((X*Y)@P)+1)**2).sum(0)
        z=max(z,int(s.max()))
    return F(z,128**6)
def two():
    r=rare()
    t=F('.002688')
    u=F('.007934')
    return up(q*max(F('.00882')*u**3,F('.1283')*t**3+r*(u**3-t**3)))
def high():return up(q*F('.1283')*F('.000333')**3)
limit=F('58.166'),F('7.950'),F('.142647')
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    if '--generate' in sys.argv:raw.write_text(json.dumps(grid(),indent=1))
    if '--full' in sys.argv:assert grid()==json.loads(raw.read_text())
    for h in range(1,5):print(h,*[float(cap(h,r)) for r in range(h+1)],flush=True)
    ans=(sparse(),two(),high())
    print('physical',*map(float,ans),flush=True)
    assert rare()<F('.02546') and all(0<x<z for x,z in zip(ans,limit))
    print('PASS the mixed [7,3] hyperplane')

