"""Higher Hadamard powers on inputs with at least three nonzero bytes."""
from quad import *
from local import pos
def rotate(i,j):return ((i<<j)|(i>>(4-j)))&15
def eigen(H,M):
    v=np.sqrt(np.array(M.diagonal(),dtype=float))
    x=np.linalg.eigvalsh(np.asarray(H,dtype=float)/np.outer(v,v))[-1]
    c=F(ceil(1e15*x)+1,10**15)
    assert all(isinstance(x,(int,F)) for x in H.flat)
    pos((M*c-H).tolist())
    return c

def measures(H,G):
    c=sum(w for (i,j),w in H.items() if not j).ravel()
    e=sum(w for (i,j),w in H.items() if j).ravel()
    g=np.array([G[i].ravel().astype(object)*Q-k**i.bit_count()*B**3 for i in range(1,16)])
    return c,e,c+e,g

def mean_cost(p,c,e,d,g):
    # Weight d^(p-2) c, retain one of the two support vectors.
    u=c.astype(object)*d.astype(object)**(p-2)
    m=(g*u)@g.T
    X=np.zeros((15,15),dtype=object)
    for j in range(4):
        ix=[rotate(s,j)-1 for s in range(1,16)]
        X+=k*m[np.ix_(ix,ix)]
    den=(B**3*Q)**2*D**(p-1)
    sizes=np.array([k**s.bit_count() for s in range(1,16)],dtype=object)
    return eigen(X*F(q,den),np.diag(sizes))

def positive_cost(p,c,e,d,g,mix,v,b0,z):
    u=(c if mix else e).astype(object)*d.astype(object)**(p-2)
    err=up(b0*(z if mix else v+b0)*F(int(d.max())**(p-2),D**(p-2)*k**3))
    rows=sorted(zip(map(int,u),map(int,e)),reverse=True)
    total=0;mass=0;best=F(1)
    for t,w in rows:
        h=F(t,D**(p-1))
        loss=F(4*k*(total-t*mass),D**p)
        val=(up(v*h)+err)**2+loss
        best=min(best,val)
        if loss>=best:break
        total+=w*t;mass+=w
    return best

def fourth_cost(p,v,b0,z):
    d=sum(grades4().values())
    return d**(p-2)*(z*d+(up(v*d)+up(b0*(v+b0+z)/k**4))**2)
def costs(H,G,m3,m4):
    T=measures(H,G)
    ans=[]
    for p in (2,3,4):
        z=mean_cost(p,*T)
        x=positive_cost(p,*T,True,*m3)
        y=positive_cost(p,*T,False,*m3)
        r=fourth_cost(p,*m4)
        ans.append(z+2*x+y+r)
        print('heavy',p,*map(float,(z,x,y,r,z+2*x+y+r)),flush=True)
    return ans

def verify():
    from operators import masses
    if '--full' in sys.argv:assert aggregate()==TABLE
    H,G=grades()
    T=measures(H,G)
    cap=F(int(T[2].max()),D)
    assert cap<F('.000333')
    E=grades4()
    assert sum(E.values())<F('.00003164')
    print('dual adjoint diagonal D3,D4',float(cap),float(sum(E.values())),flush=True)
    for t,u in enumerate(('.00001676','.000016605','.000006142','.000008663'),1):
        assert sum(x for (h,j),x in E.items() if h==t)<F(u)
    for t,u in enumerate(('.000000238','.00031076','.00005305','.000021788'),1):
        assert F(int(sum(x for (h,j),x in H.items() if h==t).max()),D)<F(u)
    ans=costs(H,G,masses(1,1,3),masses(1,1,4))
    for actual,goal in zip(ans,map(F,('.002086','2.464e-7','5.140e-11'))):
        assert actual<goal
    print('PASS dual adjoint D3 and D4 absolute Gram powers',flush=True)
if __name__=='__main__':verify()
