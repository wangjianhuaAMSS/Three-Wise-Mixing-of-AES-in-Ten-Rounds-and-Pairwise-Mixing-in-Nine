"""Arithmetic interfaces of the source and terminal estimates. No replay imports."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from itertools import product
from math import comb
import json,sys
base=Path(__file__).resolve().parents[1]
home=base/'post'
sys.path.insert(0,str(home))
import endcaps as E
up=E.sqrt
rootq=65536
q=rootq**2
Q=q-1
k=255
sigma=F(q,Q)
@lru_cache(None)
def pars(i,j,a,b,l,m,h):
    nx,ny=i+l,j+l
    dx,dy=nx+a+m-4,ny+b+h-4
    return min(dx,nx-dx),min(dy,ny-dy),int(2*dx>nx),int(2*dy>ny)
def data(filename):return json.loads((home/(filename+'.json')).read_text())
T,Z,J=[{key:F(v) for key,v in a.items()} for a in data('input')]
readpair={key:tuple(map(F,v[:3])) for key,v in data('readpair').items()}
jointpair=data('jointpair')
def read(w,n,j,v,r=None,d=None):
    key=f'{w}{n}{j}{v}'
    if not T[key] or r is None or r>=j:return T[key]
    return Z[key+str(r)+str(d)]
@lru_cache(None)
def common(w,n,j,l,r,f,d,s):
    if w!=1 or not f or s!=1 or r!=l:return None
    if j==4 and l==4 and not d:return J[f'f{n}4']/rootq
    if j==4 and l==3 and not d:return J[f'p{n}']/q
    if j==4 and l==3 and d:return J[f'd{n}4']/rootq
    if j==3 and l==3 and not d:return up(F(4,Q))*J[f'f{n}3']
    return None

# Squared bounds after normalizing each residual by sqrt(q).
power={2:F('.002086'),3:F('2.464e-7'),4:F('5.140e-11')}
unit={3:F('.06646'),4:F('.004136')}
sphere={3:F('.362206'),4:F('.006801')}
pair={3:(F('.699650'),F('.265711')),4:(F('.00182350'),F('.000302794'))}
heavy={3:F('.077564'),4:F('.000011374')}
sparse={(3,1):('.004280','.005761','.005761','.008867'),
        (4,1):('.060738','.061860','.061860','.076754'),
        (4,2):('.00005558','.000202230','.000169457','.000125547')}
low43=[None,F('.042831'),F('.111127'),F('.256818'),F('.387103')]
phys=(F('58.166'),F('7.950'),F('.142647'))
def scalar(x):
    return (x,x,0,0,0,0,0,0,0,0)
@lru_cache(None)
def factors(w,n,j,l,r,d,z):
    # Length before the terminal operator, in units of sqrt(q)^(-l).
    if r==l:
        x=z*up(unit[l])
        c=common(w,n,j,l,r,1,d,1)
        if c is not None:x=min(x,c)
        return 'full',(x,None,None,z*up(power[l]))
    if r==l-1 and (d or (j,l)==(2,4)):
        x=z*up(sphere[l])
        if w==1 and j==l==3 and d:x=min(x,up(F(4,Q))*J[f'd{n}3'])
        if w==1 and (j,l,d)==(3,4,1):x=min(x,up(F(4,Q))*low43[n])
        y,v=map(up,pair[l])
        return 'hyper',(x/rootq,z*y/rootq,z*v/rootq,z*up(heavy[l])/rootq)
    if d and (l,r) in sparse:
        b=F(rootq)**(l-(2*l-2 if r==1 else 5))
        return 'small',tuple(z*b*F(x) for x in sparse[l,r])
    if (j,l,r,d)==(3,4,3,0):
        a,b,c=phys
        return 'physical',tuple(z*x/rootq for x in (a,b,b,c))
    return None,None
@lru_cache(None)
def one(w,n,index,args,z):
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    assert i==1 and s==f==1 and index%2==0
    name,values=factors(w,n,j,l,r,d,z)
    if not name:return None,None
    x,y,v,g=values
    nu=E.nu(index)
    if r==l:
        M,y,v=(z*t for t in readpair[f'1,{l},0,{index}'])
        if (w,n,j,l,d)==(1,4,4,4,0):
            a1,a2,a3=(F(t)/rootq for t in jointpair[str(index)])
            M,y,v=min(M,a1),min(y,a2),min(v,a3)
            g=min(g,F(jointpair['high'])/rootq)
        v=min(v,y)
        M=min(M,E.post(index,y,v))
    else:M=E.post(index,y,v)
    L=min(nu,up(E.u(index,1)))*x
    G=nu*g
    t=L,M,x,y,G,g,v
    fac=F(rootq)**(i+j+2*l-8-s-min(j,r)-l-i)
    best=min(L+M+G,E.combine(index,*t))
    return name,(fac*best,0,*(fac*t0 for t0 in t),0)

def adjoint(index,L,M,X,Y,G,H,V):
    """Apply the adjoint of the weighted terminal map to a common output."""
    nu=E.nu(index)
    a=E.u(index,1)
    u,z,h=E.pair(index)
    b=up(E.lam(u,z,h))
    w,m,c,s,g,r,t=E.records[index][13:]
    f1=min(a*X,up(a)*L)+min(w*Y,E.joint(m,c,Y,V),up(a)*M)+min(s*H,up(a)*G)
    f20=min(m*X,up(u)*L)+min(up(u)*M,u*V+h*Y)+min(g*H,up(u)*G)
    f21=min(c*X,up(z)*L)+min(up(z)*M,h*V+z*Y)+min(r*H,up(z)*G)
    f2=min(up(f20*f20+f21*f21),min(w*X,b*L)+b*M+min(t*H,b*G))
    f3=min(s*X,nu*L)+min(t*Y,E.joint(g,r,Y,V),nu*M)+nu*G
    return up(f1*f1+f2*f2+f3*f3)

def total(index,record):
    x,left,*vec,U=record
    assert len(vec)==7 and min(record)>=0
    if not any(vec):return x
    c=E.combine(index,*vec)
    nu=E.nu(index)
    uv=min(nu*c,adjoint(index,*vec))
    return min(x,left+up(c*c+2*U*uv+(nu*U)**2))


# V=qFR^tF. Maximal row/column sum, total and sums of squares for V^4/q.
total4=F(425096)
row4=F('.241')
col4=F('.413')
row42=F(52503)
col42=F(24520)
positiveHS=F(24432)
@lru_cache(None)
def free(j):
    # Input length of the final B = W sqrt(q) R F.
    t={1:31*row4/q,2:31*total4/q,3:31*F('1.329'),4:76800*F('1.368')}
    return up(t[j])/q**3
def onefree(index,args,z):
    i,j,a,b,l,m,h=args
    if not (i==1 and a==2 and l==4 and m==h==0 and j>0 and j+b==4):return None
    assert pars(*args)==(2,j,1,int(j<4))
    u=free(j)*z
    return (u*E.nu(index),0,0,0,0,0,0,0,0,u)
@lru_cache(None)
def masshigh(l,r):
    B=F('.00012')
    D=F('.000333')
    count=6120
    p=l-2
    if l==r:
        return up(76800*B**p+count*F('9.514')**2*D*(D**p-B**p))
    assert r==l-1
    extra=(D-B)*up(F(1,D+B+2*F('.000199'))) if l==3 else D-B
    assert F('.000199')**2<=D*B
    return up(31*q*B**p)+count*26*up(D)*extra
def mass(w,n,args,z):
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    if i or s!=1 or not f or r>j or r<1 or (r<l and not d):return None
    if r==l or r==l-1:
        x=z*up(unit[l] if r==l else sphere[l])
        joint=common(w,n,j,l,r,f,d,s)
        if joint is not None:x=min(x,joint)
        if w==1 and j==l==3 and r==2 and d:x=min(x,up(F(4,Q))*J[f'd{n}3'])
        if w==1 and j==3 and l==4 and r==3 and d:x=min(x,up(F(4,Q))*low43[n])
        v=readpair[f'1,{l},0,8'][2] if r==l else up(pair[l][1])
        y=z*v
        if (w,n,j,l,r,d)==(1,4,4,4,4,0):
            y=min(y,F(jointpair['8'][2])/rootq)
        a0=up(1020)*x+up(6*k*k)*y+z*masshigh(l,r)
    elif r==1:
        a0=z*up(q*(row42 if l==4 else up(31*row42)))
    else:
        assert (l,r)==(4,2)
        a0=z*positiveHS
    return F(rootq)**(j-9)*a0

