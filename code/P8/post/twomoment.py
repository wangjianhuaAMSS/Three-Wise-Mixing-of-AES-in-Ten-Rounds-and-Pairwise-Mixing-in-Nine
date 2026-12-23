"""Two binomial moments of zero physical bytes on the middle cut."""
from events import *
import one_physical as op1,axisone
import endcaps as end
from math import prod
import json
sig=F(q,Q)
M0=F('13.571')
Uplus=F('.13971')
def source():
    import fullhigh as fh,one
    assert one.pairlengths()[4,4]+sum(fh.term(4,h,4,F(1)) for h in (3,4))<Uplus
@lru_cache(None)
def moments():
    A=op1.axis(4)
    M1=16*(M0+A)/b
    g=M0+2*A+op1.peaks()[1]**2*op1.upper()[0]/6
    C=axisone.moments()[0]
    M2=(96*g+24*C)/b**2
    return M0,M1,M2
R=1776*sig**4*up(F(16,q*b**3)+F(24,q**2))
C=4*1776*sig**4*up(6*k**2)*F(65536*k,Q)**4/q
@lru_cache(None)
def high_constant():
    from quad import matrices
    g=matrices(1)
    next(g)
    r=next(g).astype(np.int64)
    # An axis of zeros: D3 cannot reach D1, D4 has one line of preimages.
    assert r.shape==(k,k,k) and r.min()>=0 and r.max()<2**31
    assert abs(F(k*2**48,Q)-k*65536)<1
    V=(abs(r-k*65536)+2**10)//2**10
    H=np.bincount(V.ravel())
    t=F(k*sum(int(H[i])*int(i)**8 for i in np.flatnonzero(H)),2**112)
    t+=4*k**3*F(k*2**24,Q)**8
    return 4*1776*sig**4*up(t)/q**2
def bound(t,x,y,theta):
    assert 0<t<1 and x>0 and y>0 and 0<=theta<=1
    X=theta/x**2
    Y=(1-theta)/y**2
    p=1/(X+Y)
    r=1/(t*X+Y)-p
    z=max(F(0),max((1/(X*t**h+Y)-p-h*r)/comb(h,2) for h in range(2,13)))
    assert min(p,r,z)>=0
    return up(sum(a*u for a,u in zip(moments(),[p,r,z])))
@lru_cache(None)
def choose(t,x,y):
    return min((bound(t,x,y,F(i,200)),F(i,200)) for i in range(201))
def result(t,x,y,nu=1):
    # x weighted operator, y unrestricted.
    z,a=choose(t,x,y)
    v=z+(Uplus+R)*y+(high_constant() if nu is None else nu*C)
    return F(ceil(v*10**15),10**15),a
def build(profiles):
    values={}
    for j in [0,2,4,6,8]:
        X=map(F,profiles['1,4,56,'+str(j)])
        Y=map(F,profiles['1,4,0,'+str(j)])
        data=[result(F(1,8),x,y,n) for x,y,n in zip(X,Y,[end.nu(j),1,1])]
        print('profile',j,'M Y V',*[float(x) for x,t in data],'shares',*[float(t) for x,t in data],flush=True)
        values[str(j)]=[str(x) for x,t in data]
    allnodes=json.loads((here/'highread.json').read_text())
    y=F(717,10**8)
    assert y*y>=F('5.140e-11')
    Z=[]
    for t,x in allnodes.items():
        r,a=result(F(t),F(x),y,None)
        Z.append((r,a,t))
    r,a,t=min(Z)
    print('heavy',float(r),'share',float(a),'t',t,flush=True)
    values['high']=str(r)
    return values
if __name__=='__main__':
    print('first moments and correction',*map(float,moments()),float(R),float(C),flush=True)
    source()
    data=build(json.loads((here/'readpair.json').read_text()))
    assert data==json.loads((here/'jointpair.json').read_text())
    print('PASS 16 weighted joint bounds on the full four-word middle cut')

