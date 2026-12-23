"""W=1. One and two free sums before applying the six-round residuals."""
from physical import *
import pairweight as pw,dual_joint as dj, fhigh
import json

@lru_cache(None)
def pairmom(n,p):
    D=physical()[0]
    A=D.astype(object)**p
    u,x,y=pw.params(n)
    z=max(int(t.sum()) for t in A)
    v=max(F(pw.squares(t))-F(int(t.sum())**2,k*k) for t in A)
    w=max(F(pw.squares(t.sum(1))+pw.squares(t.sum(0)),k)-F(2*int(t.sum())**2,k*k) for t in A)
    assert 0<=w<=v
    return (pairmass(n)*F(z,k*k)+min(up(6*v*(x+y)),up(6*w*x)+up(6*v*y)))/q**p

@lru_cache(None)
def ordinary(n,i,b):
    h,N,P,m,S=stats(n,i)
    g,r,z,c,T,O=block(i,b)
    a=min(g*c,T)
    w=min(P*T,m*a,s*T+up(h*a*T))
    if (i,b)==(2,3):
        u,x,y=pw.params(n)
        w=min(w,up(u*6*72**2)+up((x+y)*linefour.squared(2)))
    if (i,b)==(3,2):w=min(w,s*T+up(linefour.squared(3)*h))
    if i==1:w=min(w,m*F('.13966'))
    return w

def entry(i,b):
    return 10 if max(i,b)==4 else 36 if max(i,b)==3 else (
        1457 if i==b==1 else 26 if i==b==2 else (351 if i==2 else 400))
@lru_cache(None)
def mixed(n,i,b):
    h,N,P,m,S=stats(n,i)
    a=entry(i,b)**2
    x=total[b]
    c=cols[i]
    if i==2:c=min(c,maxval(frequencies()[b-1]))
    val=m*min(c,F(x*a,q))*a
    if i==b==2:val=min(val,P*F(74949293232578,q))
    if (i,b)==(2,1):val=min(val,F('5.06')*m)
    if i==1 and b<=2:val=min(val,m*F(7420032331594908,128*q))
    return val
@lru_cache(None)
def moments(n,i,f):
    z=dj.weighted(n,i)[0]
    y=z*cols[i]
    if i==2:z,y=min(z,pairmom(n,1)),min(y,pairmom(n,2))
    w=sum((mixed if f else ordinary)(n,i,b) for b in supp)
    if f:
        w=min(w,z*entry(i,1)**2)
        if i==1:w=min(w,1776*F(7420032331594908,128*q)+z*36**2)
    elif i==1:w=min(w,1776*F('.13966'))
    return z,y,w
@lru_cache(None)
def flat(n,i,b,f,l):
    h,N,P,m,S=stats(n,i)
    if f:
        c=entry(i,b)**2
        r=fhigh.scales()[i][b][0]
        w=mixed(n,i,b)
    else:
        _,r,_,c,_,_=block(i,b)
        w=ordinary(n,i,b)
    r=min(r,F(N*c,q))
    v=min(P*r,m*c/q,s*r+up(r*c*h/q))
    x=min(v*c,w)
    return up((v if l==3 else x)*min(w,total[b]*x))
def round0(x):
    return str(F(ceil(10**15*x),10**15))
def build():
    out={}
    for n in supp:
        for f in (0,1):
            m0=[]
            for i in range(5-n,5):
                z,y,w=moments(n,i,f)
                m0.append([round0(x) for x in (z,y,w)])
                print('moments',n,i,f,*map(float,(z,y,w)))
            out[f'm{n}{f}']=m0
            for l in (3,4):
                v=[sum(flat(n,i,b,f,l) for i in range(5-n,5)) for b in supp]
                print('line parts',n,f,l,*map(float,v))
                out[f'l{n}{f}{l}']=list(map(round0,v))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    d=build()
    file=here/'firstmom.json'
    if '--generate' in sys.argv:file.write_text(json.dumps(d,indent=2))
    assert d==json.loads(file.read_text())
    print('PASS first-return moments and restricted lines')

