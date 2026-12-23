"""One source, weight 1,3,4 contributions and cross terms. No previous high-arity tables."""
from conv import *
from itertools import product
from fractions import Fraction as F

@lru_cache(None)
def cell(m,t,i,j):
    r=i+j;L=m+t;d=L-4
    count=comb(4,m)*comb(4,t)*comb(m,i)*comb(t,j)
    if not r:
        w=up(q*count*(support_count(L)-F(k**L,Q))**2/k**L)
        return w,w
    if d<=0 or r==1:return F(0),F(0)
    f=up(F(q*count,k**(L-r)))
    def mult(l):return up(b**(max(0,l-i)+max(0,l-j)))
    hs=op=F(0)
    for l in range(1,min(d+1,r)):
        c=comb(L-r,d-l)
        hs+=c*up(hs_sq(r,l))
        op+=c*mult(l)
    hs*=f
    op=min(op,mult(d))*f*a**r
    return min(op,hs,comparison()[i][j]),hs

@lru_cache(None)
def bounds(m):
    E=check.three(check.events3(),True) if m==3 else fullparts()
    R=range(m+1)
    B=[(t,j) for t in range(1,5) for j in range(t+1)]
    def op(t,j,i):return cell(m,t,i,j)[0]
    def hs(t,j,i):return cell(m,t,i,j)[1]
    h=sum(sum(up(E[t-1][j])*op(t,j,i) for t,j in B)**2 for i in R)
    trace=sum(sum(min(hs(t,j,i)*op(t,j,l),hs(t,j,l)*op(t,j,i)) for t,j in B)**2
              for i,l in product(R,repeat=2))
    # Input of weight one against weight m. Only the output with four
    # active bytes survives if we use the uncentred column on the left.
    a0=[F(q,k**4)]+[F(q*comb(4,j),k**(4-j))*(check.rho2*check.d0**j+(1-check.rho2)*check.e0**j) for j in range(1,5)]
    cross=sum(sum(up(a0[j])*op(4,j,i) for j in range(5))**2 for i in R)
    print('weight, diagonal, h, trace, cross',m,*map(float,[sum(map(sum,E)),h,trace,cross]))
    if m==3:
        assert h<F('.01075') and trace<21207 and cross<F('.900')
    else:
        assert h<F('.000199') and trace<7405 and cross<F('.144')
    return h,trace,cross

sig=F(q,Q)
err={(1,4):F('.1283'),(2,3):F('.002466'),(2,4):F('.001790'),
     (3,3):F('.000061'),(3,4):F('.000022'),(4,3):F('.0000111'),(4,4):F('.0000008')}
@lru_cache(None)
def excess(r):
    c=F('.000120')
    return 4*sum(n*max(0,min(v,F('.000262'))**(r-2)-c**(r-2)) for v,n in hist3())

@lru_cache(None)
def high(n,r,m):
    if n==1 and m==3:return F(0)
    h,trace,_=bounds(m)
    col=F('.000120') if m==3 else F('.00001925')
    center=F('1.984') if n==2 and m==3 else sig**2
    base=(up(center*trace)+up(q*err[n,m]*h))**2*col**(r-2)
    if m==3:
        cap={2:F('13.25'),3:F('9.169'),4:F('4.819')}[n]
        base+=cap**2*h*excess(r)
    return up(base)

def weight1():
    # The 4 input bytes can feed any of the four weight-one output lines.
    # Round the powers upward AFTER computing the exact scalar Gram.
    assert 'max squares 3121' in (base.parent/'dense'/'sharp_gram_single.txt').read_text()
    assert 'extrema 0 45' in (base.parent/'dense'/'new_local_events.txt').read_text()
    E=C[1:,1:]//2
    D=E.T@E
    assert 130**4*128**2<2**63
    X=[E[mul[inv[t],1:]-1] for t in (1,2,3)]
    grid=2**52
    best={j:[0,0,0] for j in [3,4]}
    for t in range(4):
        A=np.ones_like(E)
        for row in M:
            A*=D[np.ix_(mul[row[0],1:]-1,mul[row[t],1:]-1)]
        P=E.T@A@E
        assert int(P.min())*Q>=q*2**38
        # All entries are nonnegative. Replacing sigma by 1 increases them.
        W=(P-2**38).astype(object)
        for j in (3,4):
            H=two.mulceil(F(grid,2**(38*j)),W**j)
            assert int(H.max())*128**2<2**63
            H=np.array(H,dtype=np.int64)
            for v,w in product(range(3),repeat=2):
                if not t and v!=w:continue
                Z=X[v].T@H@X[w]
                if t:best[j][2]=max(best[j][2],int(Z.max()))
                else:
                    best[j][0]=max(best[j][0],int(Z.max()))
                    np.fill_diagonal(Z,0)
                    best[j][1]=max(best[j][1],int(Z.max()))
    result={}
    for j,(d0,d1,d2) in best.items():
        assert d0>=d1>=d2
        result[j]=F(256*(375*(d0-d1)+3121*(d1-d2)+111**2*d2),128**2*grid)
        assert result[j]<F('215.189' if j==3 else '13.571')
        print('weight-one square',j,float(result[j]))
    return result

@lru_cache(None)
def cross(r):
    tokens=(base/'cross.txt').read_text().split()
    assert tokens==('inputs 99488250 max 366 second 532460457 third 48314868832 fourth 8364377832296 scale 2^16'.split())
    ans=1776*F('9.169')*F(int(tokens[2*r+1]),2**(16*r))
    print('D1 vs D2',r,float(ans))
    D=F('.1283')+sig-F(q,k**4)
    # Bound the constant contribution by the full-support mean deviation,
    # which is already separated from the marked pieces by check.py.
    for m in (3,4):
        E=(check.three(check.events3(),True) if m==3 else fullparts())[3]
        v=up(F(q,k**4)*E[0])+up(D*sum(E[1:]))
        V=bounds(m)[2]
        cost=1776*v**(r-2)*(sig*V+v*up(q*err[4,m]*V))
        print('D1 vs D'+str(m),r,'peak, row, contribution',float(v),float(V),float(cost))
        ans+=cost
    return ans

def entries():
    if '--full' in sys.argv:regen('cross')
    one=weight1()
    return {(n,r):(high(n,r,3)+high(n,r,4),one[r]+2*cross(r) if n==4 else F(0))
            for r in (3,4) for n in range(1,5)}

if __name__=='__main__':
    for key,(s,p) in entries().items():
        print(key,'dense length, additive',float(s),float(p))
