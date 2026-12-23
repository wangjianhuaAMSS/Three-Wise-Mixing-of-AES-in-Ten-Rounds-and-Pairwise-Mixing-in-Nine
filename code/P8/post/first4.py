"""Two observed labels on a physical [6,3] code and a following dual line."""
from cube2 import *
import one_physical as o
file=here/'first4.json'
@lru_cache(None)
def two_margins(n):
    out={}
    for h,L in [(1,easy(1)),(2,easy(2)),(4,top())]:
        for j,u in enumerate(L):out[h,j]=comb(4,h)*u*u*pairmass(n)
    for j,U in enumerate(columns()):
        out[3,j]=average(n,U.sum(0),D*D)
    return out
def pairbound(n,r):
    h=4-r
    C=two_margins(n)
    v=F(0)
    for j in range(h+1):
        x=sum(up(comb(4-h,m-j)*comb(m,j)*comb(4-m,h-j)*C[m,j]) for m in range(max(1,j),5-h+j))
        v+=x*x
    return v*pairmom(n,2)
@lru_cache(None)
def components(n,i):
    x,y,w=moments(n,i,0)
    H=y
    if i==1:H=min(H,single())
    if i==2:H=min(H,pair(n))
    if i==3:H=min(H,third(n))
    U=[]
    for r in [1,2,3]:
        h=4-r
        p=F(h,4)
        v=y*((1-p)*y+p*w)
        if i==1:
            g=max(o.peaks()[:h])
            v=min(v,1776**2*(cols[1]**4+g*g*F('.13966')))
        z=min(H**2,F(comb(4,h),256**h)*v)
        if i==2:z=min(z,pairbound(n,r))
        U.append(z)
    return H,U,w

choices={(1,4):(510,1000),(2,3):(590,1000),(2,4):(500,1000),
         (3,2):(70,495),(3,3):(670,1000),(3,4):(490,1000),
         (4,1):(16,253),(4,2):(75,527),(4,3):(686,1000),(4,4):(490,1000)}
@lru_cache(None)
def price(v):
    w=tuple(F(z,1000) for z in (*v,1000,1000))
    assert len(w)==4 and min(w)>0 and max(w)<=1
    return up(endone.caps(w,1)[2][1])
def charge(H,U,w,v):
    c=[F(1000,z)-1 for z in v]
    beta=sum(t*x for t,x in zip(total[1:3],c))/q
    return price(v)*up(H*H+2*sum(x*t for x,t in zip(c,U))+beta**2*w*w)
def build():
    geometry()
    out={}
    for n in (4,3,2,1):
        H0=T0=F(0)
        for i in range(5-n,5):
            H,U,w=components(n,i)
            T=min(charge(H,U,w,v) for v in [choices[n,i],(1000,1000)])
            H0+=H;T0+=T
            print(n,i,'total, margins and read',*map(float,[H,*U,T]),flush=True)
        out[str(n)]=list(map(round0,[H0,T0]))
        print(n,'all',float(H0),float(T0),flush=True)
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    v=build()
    if '--generate' in sys.argv:file.write_text(json.dumps(v,indent=1))
    assert json.loads(file.read_text())==v
    print('PASS four first-return physical six-coordinate codes')

