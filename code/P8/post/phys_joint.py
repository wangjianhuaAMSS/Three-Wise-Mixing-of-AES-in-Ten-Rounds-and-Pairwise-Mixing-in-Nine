"""Physical [7,3] code and a common source. All lengths before division by q."""
from pair_physical import *
from physical import block,cross,supp,cols
from supportline import spectrum,elem
from phys_read import get
from math import prod
def single(full=False):
    P,L=at(0,0)
    if full:
        h=np.arange(1,256)
        R=mt[np.array(inv)[h,None],h[None,:]]-1
        assert np.array_equal(P%32,0*P)
        for j in h:
            rows=P[:,mt[j,h]-1].T
            assert sorted(map(bytes,rows.T))==sorted(map(bytes,P))
        v=run("back_four"," ".join(map(str,np.concatenate([x.ravel() for x in [P,mt[1:4,1:]-1,R,P.T]]))))
        assert (here/'ordinary_four.txt').read_text()==v
    rows=[list(map(int,v.split())) for v in (here/'ordinary_four.txt').read_text().splitlines()]
    assert len(rows)==k
    z=max(F(x-4*s*y,2**60)+6*s*s*(s+F('.1283'))-3*s**3 for x,y in rows)
    assert z<F('.13966')
    return z
@lru_cache(None)
def load(name):
    import io
    data=np.load(here/(name+'.npz'),allow_pickle=False)['arr_0']
    assert data.dtype==np.int64 and data.min()>0
    if '--full' in sys.argv:
        v=np.loadtxt(io.StringIO(run(name,'')),dtype=np.int64)
        assert np.array_equal(data,v)
    return data
def check():
    assert (65*(142**2+16*142)+64*k+1)**2*k*k<2**63
    assert (s*s-1)*64*k<1 and 2048**4*k*k<2**63
    assert 4*130**4<2**31 and 2*128**4<2**31
    assert load('margin2').shape==(2*k*k,4) and load('margin4').shape==(2*k*k,)
    print('ordinary fourth moment',float(single('--full' in sys.argv)))
    print('D2->D4 two-coordinate marginal',float(full4()))
@lru_cache(None)
def full4():
    # Norm of the vector of energies after keeping two bytes.
    peak=int(load('margin4').max())
    alpha=F(18,256)
    p=128**2-4*130
    D=F(128**4+16**2*(256*130-128**2),256)
    V=128**4*(D/k**2+2*alpha**2/k*(130**2-F(p**2,k**2))+alpha**4*130**2)-F((128**2*p)**2,k**3)
    vmax=6144*(142-F(6144,k))
    c=up(up(peak))+up(k)*abs(F(128**4*k*k,Q)-4064)
    assert V>0
    return F(q,128**8)*(c*c/k**2+2*alpha**2/k*up(V*vmax)+alpha**4*up(16*6144*130**4))
@lru_cache(None)
def scaled():
    # Per-mask bound for q (M^0)^t M^0 applied to the positive weights.
    d,L=slice_data()
    _,v=actions()
    w=(d+2**18-1)//2**18
    assert w.min()>0
    return (v.astype(object)*P0+w-1)//w
@lru_cache(None)
def mask_price(d,inner):
    assert d in (2,3)
    U=scaled()
    if d==2 and inner:Z=marginal().astype(object)
    else:Z=load('margin2').reshape(2,k,k,4).transpose(3,0,1,2).astype(object)
    assert Z.shape==U.shape==(4,2,k,k)
    h=d if inner else 4-d
    # Joint choice of a particular missing mask in both factors
    # has probability h/4, two different masks h(h-1)/12.
    a=sum(U*Z)
    b=sum(U)*sum(Z)-a
    v=h*(3*a+(h-1)*b)*(1 if inner else h)
    den=12*R0*2**76
    z=(2**45*v+den-1)//den
    assert z.min()>0 and z.max()*k*k*4<2**63
    return np.array(z,dtype=np.int64)
def direct(n,d,inner):
    return up(charge(n,mask_price(d,inner),2**45))+delta(n)
def small(n,d,j):
    z=F(0)
    for t in range(5-d):
        a=sum(comb(t,i)*(-1)**i*comb(4-d-t,l-i)*k**(l-i)
              for l in range(max(0,1-j),min(4-d,2-j)+1) for i in range(min(l,t)+1))
        z+=comb(4-d,t)*k**t*(F(comb(d,j)*k**j,256**d)*F(a,256**(4-d))**2)**2
    return up(z)*s*s*pairmass(n)/16**d
def restricted(n,d):
    r=up(comb(4,d)*3**d)
    x=direct(n,d,True);y=direct(n,d,False)
    g,c,z,v,T,O=block(2,4)
    z=whole(n)*min(g,full4(),up(F(k**(4-d),q)*v*g))
    t=[small(n,d,j) for j in range(d+1)]
    ans=(up(x)+up(t[d-1]))**2+(up(y)+up(z)+up(t[d]))**2+sum(t[:d-1])
    return r*ans
@lru_cache(None)
def basic(n,i,d):
    if not d:return get(n,4)[i+n-5]
    if i==1:E=1776*single()
    else:E=up(sum(cross(n,i,h,t)**2 for h in supp for t in supp))
    out=up(comb(4,d)*3**d)*E/16**d
    if i==2 and d in (2,3):out=min(out,restricted(n,d))
    return out
def costs(n,i):
    return [basic(n,i,d) for d in range(5)]
def val(c,x):
    assert len(x)==5 and min(x)>=0 and x[0]>0 and not x[1]
    t=[F(v,sum(x))/u**2 for v,u in zip(x,c)]
    return up(sum(v/sum(a*b for a,b in zip(elem(r),t)) for r,v in spectrum(3).items()))
goal=list(map(F,('0','.4468582','1.6237715','1.555129','1.5339829')))


weights={1:(610,0,265,116,6),2:(45,0,40,13,2),3:(64,0,0,33,3),4:(95,0,0,0,5)}
@lru_cache(None)
def bound(n):
    return sum(val(costs(n,i),weights[i]) for i in range(5-n,5))
def certify():
    check()
    for n in range(1,5):
        for i in range(5-n,5):
            c=costs(n,i)
            print('physical n,a budgets 0,2,3,4 and value',n,i,*map(float,[c[0],*c[2:],val(c,weights[i])]),flush=True)
        v=bound(n)
        print('bound n',n,float(v),'ratio',float(v/goal[n]),flush=True)
        assert 0<v<goal[n]
    print('PASS four ordinary joint estimates for [7,3]')
if __name__=='__main__':certify()
