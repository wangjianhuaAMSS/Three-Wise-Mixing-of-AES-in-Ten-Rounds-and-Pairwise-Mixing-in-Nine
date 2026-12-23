"""Cross-Gram bounds for the three orthogonal label sets at the terminal word."""
from endgram import *
import endone as one,endtwo as two

@lru_cache(None)
def restriction(i,t):
    # Physical words of support t and grade i to Fourier support >=3.
    m=4-i
    r=t-i
    v=F(0)
    for d in range(max(0,3-i),m+1):
        x=sum(comb(r,j)*comb(m-r,d-j)*up(k**(r+d-2*j)) for j in range(min(d,r)+1))
        v+=F(comb(m,r),comb(m,d))*x*x/b**m
    return min(F(1),root(v))
def compressed(i,v):
    return min(root(sum(d*d for t,d in v.items())),sum(restriction(i,t)*d for t,d in v.items()))

@lru_cache(None)
def degree_zero(w,s,i,center):
    if i==1 or (s==1 and center):return F(0)
    D=np.diag([w[len(S)-1] for S in active])
    if not center:
        C=D@np.diag([F(1,d) for d in sizes])@K@FC(s)
    else:
        C=D@two.matrix_zero(w)
    def norm(T):
        V=C.T@T@C
        return root(two.zbound(V) if center else sqnorm(V,mass(s)))
    G={t:parts(1)[t,i] for t in range(i,5)}
    return min(norm(sum(G.values())),compressed(i,{t:norm(u) for t,u in G.items()}))

@lru_cache(None)
def component(w,s,j,center):
    if center:
        if s==1:
            c=one.center()[j-1]
            def grade(u):return c*sum(one.prob(h,j)*x for h,x in enumerate(u,1))
        else:
            def grade(u):return two.bygrade(u,j)
    else:
        def grade(u):
            H=sum(x*meanblock(s,s,h,j) for h,x in enumerate(u,1) if h>=j)
            return sqnorm(H,mass(s))
    per={h:w[h-1]*root(grade(tuple(F(int(t==h)) for t in range(1,5)))) for h in range(j,5)}
    joined=root(grade(tuple(x*x for x in w)))
    return per,joined

def charge(w,s,i,center):
    if not i:return links(w)[0] if center and s==2 else F(0) if center else means(s,0,w)
    if not center and i==1:return F(0)
    z=degree_zero(w,s,i,center)
    for j in range(1 if center else 2,5):
        cap=gb.oh.comparison()[j][i]
        c,e=component(w,s,j,center)
        v={t:sum(entry(t,h,i,j)*d for h,d in c.items()) for t in range(i,5)}
        z+=min(cap*e,compressed(i,v))
    return upper(z)
def coupled(u,v):
    assert len(u)==len(v)
    a=sum(x*x for x in u)
    b=sum(y*y for y in v)
    c=sum(x*y for x,y in zip(u,v))
    return root(a),root(b),root((a+b+up((a-b)**2+4*c*c))/2)
@lru_cache(None)
def cross(w):
    z=links(w)
    m,c,x=coupled([means(1,2,w),F(0)],[z[1],one.pair_center(w)])
    def group(s):
        a,b=[[charge(w,s,i,c) for i in range(5)] for c in (0,1)]
        return coupled(a,b)
    return (x,m,c,group(1)[-1],*group(2))

@lru_cache(None)
def endvalues(w):
    e=one.caps(w)
    return (bound(w),e[0],*(d for t in e[1:] for d in t),mean(2,w),two.center(w),links(w)[2],*(cross(w) if weights.index(w)%2==0 else ()))
def build():
    res=[]
    for w in weights:
        row=endvalues(w)
        print('w',*map(float,w),'nu, pair and cross',*map(float,(row[0],*row[10:])),flush=True)
        res.append(row)
    return res
if __name__=='__main__':
    out=build()
    ref=json.loads((here/'end.json').read_text())
    assert len(out)==len(ref)==9
    for row,t in zip(out,ref):
        assert len(t)==len(row)
        assert all(F(0)<=x<=F(y)<x+F(1,10**7) for x,y in zip(row,t))
    print('PASS nine terminal profiles, five joint cross-Gram estimates')

