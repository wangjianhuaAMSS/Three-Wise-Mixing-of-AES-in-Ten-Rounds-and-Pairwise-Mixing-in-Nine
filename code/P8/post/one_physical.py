"""Signed character moments for source weight one, ordinary coordinates."""
from events import *
raw=here/'char1.txt'
def read():
    t=[list(map(int,v.split())) for v in (here/'shared1.txt').read_text().splitlines()]
    assert [(h,x) for h,x,*_ in t]==[(h,x) for h in range(2,5) for x in range(1,k+1)]
    return t
def terms(h,t):
    p,b,c,d,e,f=t
    z4=F(p,2**(28+4*h+12*(4-h)))
    z3=F(b,2**(15+5*h+6*(4-h)))+F(c,2**(21+5*h+6*(4-h)))
    z2=F(k*d+e,2**(14+6*h))+F(f,2**(7+6*h))
    return z4,z3,z2
def floor_same():
    E=C[1:,1:]//2
    G=E.T@E
    assert E.dtype==np.int64 and G.max()<=130 and 130**4*128**2<2**63
    H=np.ones_like(G)
    for row in M:
        m=mt[row[0],1:]-1
        H*=G[np.ix_(m,m)]
    A=E.T@H@E
    t=F(int(A.min()),2**38)-2*s+s*s
    assert t>F('.06121')
    return t
s=F(q,Q);rho=F(520,65536);d=F(65,16384)
@lru_cache(None)
def params():
    f,adj,C,M=next(iter(data()))
    assert (f,adj)==(0,0)
    Y=(1-2*(mt[1:,1:]&1))@C
    assert (Y%16==0).all() and abs(Y).max()<=512
    H=[Y[:,mt[m,1:]-1]//16 for m in [1,2,3]]
    A=F(max(int(np.abs(V@C).max()) for V in H),256*4096)
    B=F(max(int(((V**2)@C).max()) for V in H),256**2*4096)
    T=F(max(int(((V**2)@(C**2)).max()) for V in H),256**2*4096**2)
    return A,B,T
@lru_cache(None)
def peaks():
    a=raw.read_text().splitlines()
    tab=[list(map(int,line.split())) for line in a]
    assert [(v,w) for v,w,*_ in tab]==[(v,w) for v in range(4) for w in range(v,4)]
    v=[max(x) for x in list(zip(*tab))[2:]]
    E,G,H,J,K=(F(x,2**h) for x,h in zip(v[1:6],(26,26,28,32,38)))
    A,B,T=params()
    x=F(81,64)*up(T*(rho-F(1,k)))+(A+B)/k
    p=F(65,64)
    r=[F(v[0],2**38)+F(2,Q)+F(q,Q**2),
       H+2*A**2+4*x+2*(s-1)*B+s**2/q+(p*p-1)*G+p*p*E,
       p*J+s*B/4+s**2/q,K+s*B/32+s**2/q]
    return r
@lru_cache(None)
def upper():
    t=floor_same()
    a=read()
    g={h:[terms(b,v) for b,x,*v in a if b==h] for h in (2,3,4)}
    out=[]
    for h in (2,3,4):
        c=s*s*(1-F(1,256**3))
        tau=F(h,k+h)*c**2
        z=t-s*s/q
        same=z*z+F(h,k)*(c-z)**2
        row=[]
        for z4,z3,z2 in g[h]:
            both=F(a[2*k+len(row)][-1],2**31)
            row.append(z4-2*s*z3+s*s*(z2+both)+k*(s**4-4*s**3))
        x=1-F(k**h,256**h)
        beta=x*s**4+(t-x*s*s)**2/(1-x)
        assert t>x*s*s and z>F(h,k+h)*c and min(row)>=k*beta and x*s**4>=tau
        K=4*beta-3*tau-same
        assert K>0
        U=K*3121+4*(max(row)-k*beta)*(3121*d+375*(rho-d))
        out.append(256*comb(4,h)*U)
    return out
def axis(j):
    row=[list(map(int,line.split())) for line in raw.read_text().splitlines()]
    table={(p,r):v[7+j-2] for p,r,*v in row}
    L=max(sum(table[tuple(sorted((p,r)))] for r in range(4)) for p in range(4))
    return min(1776**2*k*peaks()[0]**j,256*(3121*d+375*(rho-d))*F(L,2**(15*j)))

def missing(j):
    z=F(3814) if j==3 else F('215.189')
    return s*up(F(4*j,256)*(z+axis(j-1)))

@lru_cache(None)
def bound(j):
    z=F('215.189') if j==3 else F('13.571')
    a,b,c,h=[x**(j-2) for x in peaks()]
    u,v,w=upper()
    t=[4*axis(j),(b-2*c+h)*u,(c-h)*v,h*w]
    assert min(t)>=0
    return up(z+sum(t)),t
def check(full=False):
    if full:
        assert run('char1','')==raw.read_text()
        assert run('shared1','')==(here/'shared1.txt').read_text()
    assert 142**2*130**5*k<2**64 and k**4*142**2*130**5*4<2**128
    assert (28*130**3+2**17*32)*256**2*4<2**63
    assert 256**4*k*k<2**63 and 28**4*256**2*4<2**63
    assert F(2,Q)+F(q,Q**2)<F(1,2**15)
    print('byte H sup, variance, squared weights',*map(float,params()))
    print('peaks',*map(float,peaks()))
    print('budgets',*map(float,upper()))
    for j in (3,4):
        v,t=bound(j)
        print('D1',j,'parts',*map(float,t),'total, missing',float(v),float(missing(j)))

if __name__=='__main__':
    check('--full' in sys.argv)
    assert bound(4)[0]<F('5.28') and bound(3)[0]<F('46.04')
    print('PASS ordinary single-source character budgets')
