"""Mixed moments on a single nonzero source byte."""
from energy import *
from collections import Counter
from math import prod,factorial
from itertools import combinations_with_replacement as choose, permutations
@lru_cache(None)
def raw():
    E=C[1:,1:]//2
    X=W[1:,1:]@E
    assert abs(X).max()<=16
    G=E.T@E
    assert G.diagonal().max()<=130 and (G-np.diag(np.diag(G))).max()<=65
    assert abs(X@E).max()*4<=1456
    assert ((2*X)**2@(32*E)**2).max()<=47972352
    for r,v in [(2,350),(3,8392),(4,215936)]:
        assert (abs(2*X)**r@(32*E)).max()<=v*B
    return E,[X[:,mt[i,1:]-1] for i in (1,1,2,3)]
@lru_cache(None)
def powers():
    E,V=raw()
    X=V[0]
    assert abs(X).max()<=16
    # Scaling the input of an S-box permutes the nonzero additive masks.
    rows=set(map(tuple,X))
    assert len(rows)==k
    assert all(set(map(tuple,X[:,v-1]))==rows for v in mt[1:,1:])
    Y=(X[:,None,:]*X[:,:,None]).reshape(k,k*k)
    # G is the Gram of the frequency vectors, in units 1/64.
    G=X.T@X//256
    assert (G*256==X.T@X).all() and set(np.unique(G))=={-1,0,1,66}
    out={j:Counter() for j in [0,1,2,3,6]}
    m=np.arange(k)
    for i in range(k):
        Z=((X[:,0]*X[:,i]).astype(float)@Y.astype(float)).astype(np.int64).reshape(k,k)
        assert abs(Z).max()<2**24 and not (Z%16).any()
        counts=((i==0)+(m[:,None]==0).astype(int)+(m[:,None]==i)
                +(m[None,:]==0)+(m[None,:]==i)+(m[:,None]==m[None,:]))
        joint=(Z//16)*16384+(G[0,i]*G+8192)
        for j in out:
            a,b=np.unique(joint[counts==j],return_counts=True)
            out[j].update({(int(x)//16384,int(x)%16384-8192):int(y) for x,y in zip(a,b)})
    assert sum(sum(z.values()) for z in out.values())==k**3
    return out


def patterns(col):
    a,b,c,d=[(col**r).sum(-1) for r in (1,2,3,4)]
    assert a.max()<=255*4 and (255*4)**4*255<2**63
    ans={6:d,3:4*(c*a-d),2:3*(b*b-d),1:6*(b*(a*a-b)-2*(c*a-d))}
    ans[0]=a**4-sum(ans.values())
    assert all(np.min(v)>=0 for v in ans.values())
    return ans


@lru_cache(None)
def support():
    E=raw()[0]
    ix=mt[1:,1:]-1
    mass={j:int(x) for j,x in patterns(E[:,0]).items()}
    second=Counter()
    for e in E.T:
        assert all(int(x)==mass[j] for j,x in patterns(e).items())
        for j,v in patterns(e[None,:]*e[ix]).items():
            second[j]=max(second[j],int(v.sum()))
    return mass,second


@lru_cache(None)
def uncentered(h,r):
    m,v=support()
    total=F(0)
    for j,counts in powers().items():
        n=sum(counts.values())
        d=sum(x**r*z**(h-r)*y for (x,z),y in counts.items())
        s=sum(x**(2*r)*z**(2*(h-r))*y for (x,z),y in counts.items())
        left=v[j]-F(m[j]**2,n)
        right=s-F(d*d,n)
        assert min(left,right)>=0
        total+=F(d*m[j],n)+up(left*right)
    return total/(128**4*2**(24*r+12*(h-r)))


@lru_cache(None)
def fourth(h,r):
    # 16 * 2^24 = 128^4. Add back the 1/Q centering term on each mask.
    u=uncentered(h,r)
    v=(up(up(u))+up(up(k**(2*h-r)))/Q)**4
    return F(ceil(v*10**18),10**18)


@lru_cache(None)
def signed():
    E,X=raw()
    Z=[(x@E).T for x in X]
    assert all(int(abs(t).max())<=350 for t in Z)
    d=128**2
    # W(t) = sum_y chi_t(y) A(y,u) A(y,v).
    # In units d**-2 the centering correction has magnitude <= 1.
    assert (700*k*d*Q+k*d*d)<Q**2
    assert max(75000**3,9375**4)*256<2**63
    R={}
    for i in (1,2,3):
        for j in range(i,4):
            a=Z[i]
            b=Z[j]
            s=np.zeros((3,k,k),dtype='int64')
            for z in range(0,k,8):
                t=np.zeros((len(a[z:z+8]),k,256),dtype='int64')
                t[:,:,1:]=a[z:z+8,None,:]*b[None,:,:]
                for h in (1,2,4,8,16,32,64,128):
                    v=t.reshape(-1,2,h)
                    x,y=v[:,0].copy(),v[:,1].copy()
                    v[:,0]=x+y
                    v[:,1]=x-y
                m=int(abs(t).max())
                assert m<=3000000
                val=(abs(t)+32)//32
                assert int(val.max())<75000
                s[0,z:z+8]=(val**2).sum(2)
                s[1,z:z+8]=(val**3).sum(2)
                s[2,z:z+8]=(((val+7)//8)**4).sum(2)
            R[i,j]=s
            R[j,i]=s.transpose(0,2,1)
    P=F(65,64)*(3121+375)
    out=[]
    for a in [0,1,2]:
        r=max(int(sum(R[i,j][a].astype(object) for j in (1,1,2,3)).sum(1).max()) for i in (1,2,3))
        out.append(P*r/(256*(d*d//(256 if a==2 else 32))**(2+a)))
    return out

def div_up(A,u):
    return (A+u-1)//u
def root4(t):return up(up(t))
def conditional(H,z,r):
    # H = rows of integer majorants; z = denominator of each entry.
    # Average a fourth power (full summation) or a squared Gram entry
    # (partial marginals) over the final single-byte density.
    v=2 if r else 4
    shift=0
    while int(div_up(int(H.max()),2**shift))**2*len(H)>=2**53:
        shift+=1
    assert z>=2**shift and z%(2**shift)==0
    H=div_up(H,2**shift).astype(float)
    z=z//(2**shift)
    gram=(H.T@H).astype(np.int64)
    assert gram.min()>=0 and int(gram.max())<2**53
    # Upper grid for checked integer contraction.
    P=2**39
    den=int(gram.max())**v
    G=((gram.astype(object)**v*P+den-1)//den).astype(np.int64)
    assert int(G.max())*128**2<2**63
    E=raw()[0]
    best=0
    for c in (1,2,3):
        T=E[mt[inv[c],1:]-1]
        best=max(best,int(np.diag(T.T@G@T).max()))
    return root4(F(best*den,P*128**2*z**(2*v)))
@lru_cache(None)
def small():
    E,W0=raw()
    X=W0[0]
    out={}
    for h in (1,2):
        den=128**(h+1)
        B0=X if h==1 else (X[:,None,:]*X[None,:,:]).reshape(k*k,k)
        assert 16**h*128<2**53 and den<Q
        Z=abs(B0.astype(float)@E.astype(float)).astype(np.int64)+1
        assert int(Z.max())<=2**14 and int(Z.max())**2*len(Z)<2**63
        out[h,0]=conditional(Z,den,0)
        for r in range(1,h+1):
            V=(Z**2).reshape(k**r,k**(h-r),k).sum(1)
            out[h,r]=conditional(V,den**2,r)
    return out
def mass(h):
    E,W0=raw()
    X=W0[0]
    G=X.T@X
    assert int(abs(G).max())<=66*256 and G.min()>=-256
    u=(((G//256)**h@E)*E).sum(0)
    assert int(66**h)*128**2<2**63
    return F(int(u.max()),64**h*128**2)+2*F((-1)**h,Q)+F(k**h,Q**2)
@lru_cache(None)
def moments():
    D=small().copy()
    for h in (3,4):
        D[h,0]=mass(h)
        for r in range(1,h+1):D[h,r]=up(fourth(h,r))
    return D

@lru_cache(None)
def options(mask):
    A=[i for i in range(4) if mask>>i&1]
    d=moments()
    h=len(A)
    opts=[(tuple(int(i in A[:r])+int(i in A[:s]) for i in range(4)),d[h,r]*d[h,s])
           for r,s in choose(range(h+1),2)]
    t=(F([0,1456,350,8392,215936][h],256**(2 if h==1 else h))+F(1,Q))**2
    opts.extend([(tuple((r+2)*int(i in A) for i in range(4)),w*t) for r,w in ((1,d[h,h]),(2,t))])
    return opts
@lru_cache(None)
def solve(masks):
    target=tuple(4*int(any(m>>i&1 for m in masks)) for i in range(4))
    state={(0,0,0,0):F(1)}
    for i,m in enumerate(masks):
        left=tuple(t-4*sum(v>>b&1 for v in masks[i+1:]) for b,t in enumerate(target))
        new={}
        for src,v in state.items():
            for u,z in options(m):
                x=tuple(a+b for a,b in zip(src,u))
                if any(t>4 or t<h for t,h in zip(x,left)):continue
                cand=v*z
                if x not in new or cand<new[x]:new[x]=cand
        state=new
    return up(state[target]) if target in state else None
@lru_cache(None)
def orders(masks):
    return {tuple(sorted(sum((m>>t&1)<<i for i,t in enumerate(order)) for m in masks))
            for order in permutations(range(4))}
@lru_cache(None)
def first():
    E,X=raw()
    A=(X[0]@E)**2
    assert int(A.max())*128<2**63
    l=max(int((A@E[mt[inv[c],1:]-1]).max()) for c in (1,2,3))
    return (up(F(l,128**5))+F(1,Q))**2
@lru_cache(None)
def price(h,r):
    if r==0:return mass(h)
    if r==h:return (F([0,1456,350,8392,215936][h],256**(2 if h==1 else h))+F(1,Q))**2
    m=h-r
    eu=F(47972352,B**2*65536*64**(r-1))
    l1=F(350,65536*64**(r-1))
    v=min(F(33,32)**m*eu+F(1,64)**m*l1,F(81,64)*F(33,32)**(m-1)*eu)
    return (up(v)+up(k**m)/Q)**2
@lru_cache(None)
def peel(row):
    c=0;v=F(1)
    for i,m in enumerate(row):
        h=m.bit_count()
        t=(m&~c).bit_count()
        v*=first() if i==0 and h==1 else price(h,t)
        c|=m
    return v

@lru_cache(None)
def detail(j):
    answer=Counter()
    count=Counter()
    for masks in choose(range(1,16),j):
        if any(sum(m>>b&1 for m in masks)==1 for b in range(4)):continue
        n=factorial(j)//prod(factorial(c) for c in Counter(masks).values())
        count[min(orders(masks))]+=n
    for masks,n in count.items():
        axes=sum(any(m>>b&1 for m in masks) for b in range(4))
        h=tuple(sorted(m.bit_count() for m in masks))
        if axes==1:
            assert n==4
            v=signed()[j-2]*4
        else:
            opts=[t for u in orders(masks) if (t:=solve(u)) is not None]
            opts.append(min(peel(o) for o in set(permutations(masks))))
            v=1776**2*n*min(opts)
        answer[axes,h]+=v
    return answer
def report():
    print("first",float(first()))
    assert first()<F('.00004190813')
    for i,v in moments().items():print(i,float(v))
    print('one',*map(float,signed()),flush=True)
    for j in (3,4):
        d=detail(j)
        for g,v in sorted(d.items(),key=lambda kv:kv[1],reverse=True)[:9]:print(g,float(v))
        total=up(sum(d.values()))
        high=up(sum(v for (t,h),v in d.items() if t>=3))
        assert total<F('.141301' if j==3 else '.015440')
        assert high<F('.029689' if j==3 else '.005985')
        print('j raw high',j,float(total),float(high),flush=True)
        print('layers',*[float(sum(v for (t,h),v in d.items() if t==4 and 4*j-sum(h)==u)) for u in range(4*(j-2)+1)])
    print('PASS one active byte on a Fourier hyperplane')
if __name__=='__main__':report()
