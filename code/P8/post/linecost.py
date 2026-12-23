"""Dual line moment estimates using a histogram for four samples sharing a slope."""
from events import *
import triples,hypergrid as hg
sig=F(q,Q)
raw=here/'linehist4.txt'
@lru_cache(None)
def histogram():
    H=[{} for _ in range(5)]
    for v in raw.read_text().splitlines():
        i,x,m=map(int,v.split())
        assert 0<=i<5 and 0<=x<=65536 and m>0 and x not in H[i]
        H[i][x]=m
    assert [sum(t.values()) for t in H]==[254*253*252,6*254*253,4*254,3*254,1]
    return H
def generate():
    P,L=at(1,1)
    return run('linehist4',' '.join(map(str,triples.rescale(P)[:,1:].ravel())))
def check():
    assert k*64**4<2**32
    P,L=at(1,1)
    R,T=at(1,0)
    assert np.array_equal(R,P.T)
    Y=triples.rescale(P)[:,1:]
    assert np.array_equal(Y,Y.T)
    assert all(np.array_equal(np.roll(U,1,axis=0),np.roll(U,-1,axis=1)) for U in (L,T))
    if '--full' in sys.argv:assert generate()==raw.read_text()
    histogram()
@lru_cache(None)
def slope(m,h,ix):
    H=histogram()[ix]
    cutoff=m*4096**h//4
    value=sum(n*max(0,y**h-cutoff)**2 for y,n in H.items())
    return F(value,4096**(2*h))
@lru_cache(None)
def bucket(t,w):
    h=5-t
    g,l,v2,pv,v,low=w
    U=[F(max(x),4096)**h for x in histogram()]
    z=F(1,64**t)
    a0=[(F(j,4),up(slope(j,h,0)*l*v2)) for j in range(6,25)]
    a1=[(F(j,4),up(6*slope(j,h,1))*v2) for j in range(14,37 if h==2 else 89,2)]
    def bill(x):
        distinct=x[0]*g+x[1]
        extra=min(6*(y-x[0])*l+q1 for y,q1 in a1 if y>=x[0])
        a=4*(U[2]-x[0])*min(z*pv,up(l*v2))
        b0=3*(U[3]-x[0])*v2
        c=(U[4]-x[0])*min(v2,z*z*v)
        assert min(a,b0,c)>=0
        return distinct+extra+a+b0+c
    y=b**(12-3*h)*min(map(bill,a0))
    # For f>=0 the fourth-to-centered discount is convex above 3*sigma/4.
    mass=F(comb(4,h)*k**h,q)
    v=max(F(0),low/mass-3*sig/4)
    return y+mass*sig**4-low*sig*(4*v*v+F(7,4)*sig**2)
def unit(p,v):
    return F(int(p),B**3),F(int(v),B**6)
def special(p,v):
    h=2
    # One exact support. Use the shortcut without any centering discount.
    total=bucket(3,(p**4,p*p*v,v*v,p*v,v,0))
    return total-F(5*k*k,q)*sig**4
@lru_cache(None)
def weights(adj,t,rare=0):
    P,L=at(1,adj)
    if t==3 and not adj:
        n,m2,c2=map(int,next(row for row in (here/'events.txt').read_text().splitlines() if row.startswith('1 0 ')).split()[2:5])
        assert n==k**3
        p=F(m2,B**6);v=F(c2,B**6)
        return p*p,p*v,v*v,up(p)*v,v,F(0)
    if t==2:
        tabs=[]
        for j in (1,2):
            row=[]
            for m in L:
                U=P[mt[inv[m[0]],1:]-1]
                V=P[mt[inv[m[j]],1:]-1]
                row.append((U.T@V,(U*U).T@(V*V)))
            tabs.append(row)
    else:
        assert t==3 and adj
        tabs=[[(x,y) for _,_,x,y in triples.event_table(triples.rescale(P)[:,1:].T,L)[1]]]
    highs=[F(0)]*5
    low=F(1)
    for r,tab in enumerate(tabs):
        m=[p for p,v in tab]
        if t==2 and adj:
            flags=sum((x==520*256).astype(int) for x in m)
            z=flags==rare
            assert flags.min()==0 and flags.max()==1
            assert np.array_equal(flags,hg.tags(r)>0)
        else:z=np.ones_like(P,dtype=bool)
        low=min(low,F(int(sum(m)[z].min()),B**t))
        for j,(x,y) in enumerate([(4,0),(2,1),(0,2),(1,1),(0,1)]):
            H=sum(p[z].astype(object)**x*v[z].astype(object)**y for p,v in tab)
            highs[j]=max(highs[j],F(int(H.max()),B**(t*(x+2*y))))
    return (*highs,low)
@lru_cache(None)
def cost(adj,t,rare=0):return bucket(t,weights(adj,t,rare))
def peaks():
    for P in (at(1,0)[0],at(1,1)[0]):
        z=abs(W[1:,1:]@(P*P))
        assert int(z.max())<65536 and 65536**3*k<2**63
        assert F(int((z**3).sum(0).max()),2**48)<F('3.078')
    e=F(520,256)**3
    u=F('3.078')
    c8=56*v4/8+28*v2*v4+8*up(v2**5*v4)+v2**4+F(1,Q)
    H=[sig]*5+[F(26),e+u-sig,e+u/8-sig,c8]
    assert all(x>=sig for x in H)
    return H
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    check()
    print('peaks',*map(float,peaks()))
    for adj,t,r in [(0,2,0),(0,3,0),(1,2,0),(1,2,1),(1,3,0)]:
        print('adj,t,rare',adj,t,r,float(cost(adj,t,r)),flush=True)
    print('PASS moments of the line with five active positions')

