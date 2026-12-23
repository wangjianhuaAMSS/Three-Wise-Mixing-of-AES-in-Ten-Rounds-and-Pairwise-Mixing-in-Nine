"""The sum of squares of per-column fourth moments for (2,3) and (3,2)."""
from trace5 import *
from collections import Counter
@lru_cache(None)
def hit(m):
    tab={}
    for counts in product(range(m+1),repeat=m):
        if sum(i*x for i,x in enumerate(counts,1))>m:continue
        def inc(r):return sum((2**(i*r)-2**i)*x for i,x in enumerate(counts,1))
        assert inc(2) not in tab
        tab[inc(2)]=inc(3),inc(4),sum(2**i*x for i,x in enumerate(counts,1))
    return tab
@lru_cache(None)
def distribution(m):
    out=Counter()
    if m==3:
        text=(here/'linehist.txt').read_text()
        if '--full' in sys.argv:assert text==run('linehist','')
        for row in text.splitlines():
            h,v,w=map(int,row.split())
            assert 0<=h<=134 and 0<=v<=1024 and w>0
            out[h,v]+=4*w
    else:
        assert m==2
        E=C[1:,1:]//2
        for i in (1,2):
            for r in M:
                X=E[mt[inv[r[0]],1:]-1]
                Y=E[mt[inv[r[i]],1:]-1]
                H=X.T@Y
                T=(X**2).T@(Y**2)
                assert int(T.max())<1024
                d,g=np.unique(H*1024+T,return_counts=True)
                for z,w in zip(d,g):out[divmod(int(z),1024)]+=int(w)*(4 if i==1 else 2)
    assert sum(out.values())==comb(4,m)*k**m*comb(4,5-m)
    return out

def root4(x):return up(up(x))
@lru_cache(None)
def cost(m,h,v):
    i,j,w=hit(m)[v-h]
    assert h>=w
    t3=h+i;t4=h+j
    l=5-m
    D=2**(3+l)
    z=h-D
    b=2**l-1
    base=z**4+6*z*z*b*v+4*max(z,0)*(b*h*v+b*(b-1)*t3)
    base+=b*h*h*v+9*b*(b-1)*v*v+b*(b-1)*(b-3)*t4
    special=sum(comb(l,r)*root4(F(16**r*8**(l-r)*t4,256**r)) for r in range(1,l+1))
    x=F(256**l,q)*((root4(base)+special)/D+F(1,Q))**4
    return F(ceil(x*2**44),2**44)
@lru_cache(None)
def squared(m):
    c=F('.00457' if m==2 else '.0000172')
    h=comb(4,5-m)
    v=sum(w*u*max(F(0),u-c) for key,w in distribution(m).items() for u in (cost(m,*key),))
    return h*(c*total(m,4)+v)
def verify():
    for m,cap in [(2,'23'),(3,'.28')]:
        L=squared(m)
        print(m,float(L))
        assert L<F(cap)
    for J in combinations(range(4),2):
        assert sum(x[1] for (m,I,Z),x in table().items() if m==2 and I==J)<72
    print('PASS both weighted fourth moment estimates')
if __name__=='__main__':verify()
