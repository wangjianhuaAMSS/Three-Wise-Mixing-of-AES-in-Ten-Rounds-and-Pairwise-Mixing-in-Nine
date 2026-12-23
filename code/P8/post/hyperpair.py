"""Three/four-word dual hyperplanes, all D2 labels and their support means."""
import hypergrid as hg,hyperslice as hs,hyperspread as sp,hyperfour as hf
from hypergrid import F,k,q,Q,up,comb,np,lru_cache,ceil,here
from supportline import root3
D=1<<36
r0=1<<13
@lru_cache(None)
def prep():
    rows=hg.table()
    G=hs.restore(rows)
    assert G.shape==(6,4,3,k,k)
    tagged=np.stack([hg.tags(i) for i in range(6)])[:,None,:,:]
    current=tagged==np.arange(1,5)[None,:,None,None]
    marked=tagged>0
    # Convert d_i^2 upwards, with a guard digit before squaring.
    mass=hs.masses()[0]
    d=(mass+(1<<22)-1)>>22
    assert int(d.max())**2+D<2**63
    diag=(d*d+D-1)>>36
    b0,b1=hs.boundary()
    assert b0<=b1
    L=1<<44
    cross=np.where(marked&(~current),ceil(L*(2*b0*b0+b1*b1)),ceil(3*L*b0*b0))
    return G,marked,current,[(diag,D),(cross,L),(1,1)]
def schur(h,t,p=1):
    assert type(h) is int and type(t) is int and type(p) is int and h>=0 and t>=0 and p>0
    G,E,C,W=prep()
    assert (p+h+t)*(int(G.max())+2**19)<2**63
    A=p*G[:,:,0]+h*G[:,:,1]+t*G[:,:,2]
    y=(p+h*E+t*C)*(q//r0)
    U=(A+y-1)//y
    out=[]
    for V,Z in W:
        assert 4*int(U.max())*int(np.max(V))<2**63
        L=(U*V).sum(1)
        assert L.min()>=0
        def exact(row):
            assert k*int(row.max())<2**63
            return sum(map(int,row.sum(1)))
        out.append((F(int(L.max()),Z*r0),F(max(map(exact,L)),Z*r0*k*k)))
    return out
@lru_cache(None)
def expenselist():
    params=[(0,0),(0,32),(0,12),(0,8),(2,0),(25,0,10),(4,0),(6,0),(10,0),(16,0)]
    vals=[schur(*u) for u in params]
    return tuple(tuple(min(a[i][j] for a in vals) for i in range(3)) for j in range(2))

def tiny(l):
    u=F(0)
    for a in range(5):
        w=sum((-1)**j*comb(a,j)*comb(4-a,h-j)*k**(h-j)
              for h in [1,2] for j in range(min(h,a)+1))
        u+=comb(4,a)*k**a*abs(F(q*w,Q**2))**l
    return u*(6*k*k)
@lru_cache(None)
def evaluate(projected):
    a,t,z=expenselist()[int(projected)]
    m=sp.upper()
    c=z*m*m
    e=F(int(hs.full().max()),hs.A)
    assert e<F('.000724121')
    r=q*hf.limits()[0][1]*e
    w=e*e*r
    H=a+17*t+20*up(3*c*t)+24*c+8*up(c*w)+w
    print('projected',projected,'A T Z C R W',*map(float,[a,t,z,c,r,w]),flush=True)
    return (root3(up(H*(r+z)))+root3(tiny(3)))**3,(up(up(H))+up(up(tiny(4))))**4
# Keys are the number of middle words. The second value is for the support means.
limit={3:(F('.699650'),F('.265711')),4:(F('.00182350'),F('.000302794'))}
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    for m in [False,True]:
        x,y=evaluate(m)
        assert 0<x<limit[3][m] and 0<y<limit[4][m]
        print(m,float(x),float(y))
    print('PASS D2 dual hyperplane, unrestricted and compressed')

