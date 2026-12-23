"""Common source with a physical MDS restriction."""
from narrow_read import *
import trace5,linefour,quad
sys.path.insert(0,str(here.parent/'four'))
from one_high import cell
Y=[None,[0,*[missing[1]]*3,F('.000003844')],[0,missing[2],missing[2],F('.0001732'),F('.000007722')],
   [0,missing[3],F('.006395'),F('.00001751'),F('.00000452')],[0,rows[1],F('.00072815'),F('.0000094'),F('.00000078')]]
# Y[i][j] bounds the sum in a single row at output weight j restricted to inputs of weight i.
def verify_back():
    if '--full' in sys.argv:
        assert quad.aggregate(0)==quad.BACK
        # The linked energy and fifth-length tables have their own --full checks.
        sys.argv.remove('--full')
    H,T=quad.grades(0)
    V=quad.grades4(0)
    for i in supp:
        z=int(sum(x for (t,j),x in H.items() if t==i).max())
        # For i=1 the uncentred mass vanishes, so Y[1][3] is exact.
        if i==1:assert z==ceil(quad.D*Y[i][3])
        else:assert F(z,quad.D)<Y[i][3]
        assert sum(x for (t,j),x in V.items() if t==i)<=Y[i][4]
    assert maxval(physical(1)[1])<Y[3][2]
    assert maxval(physical(1)[2])<Y[4][2]
    assert 4*k*F('.1283')<131
    # Direct bound for the 4 -> 2 entry and its reverse with opposite orientation.
    assert F(4346+2*142+16,1024)<F('4.54')
    assert F(quad.BACK[6],2**20)<4346
    print('PASS all transposed rectangle columns')
def point(i,t):
    if {i,t}=={2,4}:return F('4.54')
    return (F(0) if i+t<5 else [peak,F('9.169'),F('4.819'),F('2.499')][i+t-5])
def cap(i,t):
    return max(sig,point(i,t)-1)
@lru_cache(None)
def block(i,t):
    g,r=G[i][t],Y[i][t]
    c=cap(i,t)**2
    Z=sum(cell(i,t,a,j)[1]**2 for a,j in product(range(i+1),range(t+1)))
    if i+t==5:Z=min(Z,trace5.total(i,2))
    if (i,t)==(2,4):Z=min(Z,F(msum(physical()[2]),q))
    if (i,t)==(4,2):Z=min(Z,F(msum(physical(1)[2]),q))
    T=c*Z
    if i+t==5:T=min(T,trace5.total(i,4))
    O=min(T,q*g*r)
    return g,r,Z,c,T,O
def stats(n,i):
    S=total[i]
    assert n+i>=5
    h=q*G[n][i]
    p=point(n,i)
    m=min([0,1776,pairmass(n) if n>=3 else q,q,q][i],s*S+up(h*S))
    f=min(m*p,(up(h)+s*up(S))**2,h+2*s*m-S*s*s)
    return h,S,p,m,f
s=sig
@lru_cache(None)
def norms(n,i,t):
    h,V,p,m,f=stats(n,i)
    g,r,z,c,T,O=block(i,t)
    a=min(g*c,T)
    w=min(T*p,m*a,s*T+up(h*a*T))
    if (i,t)==(2,3):
        mu=F('25.2' if n==3 else '6.88')
        var=75305 if n==3 else F('.0000063')*q
        assert (F(2048**2*25352,k**4) if n==3 else F(6*16**2*4346**2,k**4))<mu
        w=min(w,up(mu*6*72**2)+up(var*linefour.squared(2)))
    if (i,t)==(3,2):
        w=min(w,s*T+up(linefour.squared(3)*h))
    v=min(p*up(r*z),s*up(r*z)+up(O*h/q),up(O*f/q),
          up(m*g*min(p*r,m*c/q,s*r+up(r*c*h/q))))
    l=min(s*up(T)+up(h*a),up(p*w),up(a*f))
    w=min(w,up(O)*l,up(q*a)*v)
    return v,w,l
@lru_cache(None)
def cross(n,i,t,u):
    b,r,z,c,T,O=block(i,t)
    d,_,_,a,_,D=block(i,u)
    v,w,l=norms(n,i,t)
    x,y,h=norms(n,i,u)
    return min(up(w*y),up(O)*h,up(D)*l,up(q*b*c)*x,up(q*d*a)*v)
def plane(n):
    return up(sum(sum(cross(n,i,t,u) for i in range(5-n,5))**2 for t,u in product(supp,repeat=2)))
@lru_cache(None)
def basic(n,j):
    return sum(up(sum(norms(n,i,t)[0]**2 for t in supp)*cols[i]**(j-2)) for i in range(5-n,5))
def cover_phys():
    z={}
    for n in supp:
        qL=plane(n)
        print('pair',n,'scaled by q',float(qL),'simpler triple',float(basic(n,3)))
        z[1,n,4,4,2,0]=up(factor(1,4))*qL/q
    for n in (0,1):
        z[2,n,3,3,2,0]=up(factor(2,3))*peak*max(basic(i,3) for i in ([1] if n else supp))
    for key,L in z.items():
        goal=F(R[''.join(map(str,key))])
        print(key,float(L/goal))
        assert L<goal
    print('PASS three marks with two inputs and physical planes with four marks')
    return z
if __name__=='__main__':
    verify_back()
    cover_phys()
