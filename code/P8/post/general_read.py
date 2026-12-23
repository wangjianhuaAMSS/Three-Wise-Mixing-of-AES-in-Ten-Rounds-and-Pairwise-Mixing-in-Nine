"""Check the common proper-subcode estimates against all requested lengths."""
from pathlib import Path
import sys,json
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'prefix'))
from prefix_profile import *
from fractions import Fraction as F
def hphys(w,j,z,m,A):
    l=w-z
    if l<=0:return 0
    u=physical(w,j,z,m,A)
    d=F(".000019245")/q if l==1 and A[1]==F("2.15") and m==w else delta
    for s in range(2,min(2*l,j)+1):
        h=2*l-s
        u=min(u,up(F(31,q**2)*tau**(s-2)*d**(j-s)*moment(m,h,A)*F(q)**(h-2*w)))
    return u
def hfreq(w,j,z,m):
    u=freq(w,j,z,m);l=j+z-w+m
    if l<=0:return 0
    if z:return u
    for s in range(2,min(j,2*l)+1):
        h=2*l-s
        if h<=m:
            u=min(u,up(F(31,q**2)*tau**(s-2)*delta**(j-s)*moment(m,h,(v,f4,peak)))/q**z/root**j)
    return u
@lru_cache(None)
def hbound(w,n,j,t):
    S=F(comb(4,t)*comb(t,j)*q**5,Q**(t-j))
    def opt(z):
        if z>=w:return F(0)
        a=hphys(w,j,z,w,src(n==1,False))
        r=sum(comb(w,m)*min(hphys(w,j,z,m,src(n==1,True)),hfreq(w,j,z,m)) for m in range(w+1))
        return min(a,r)
    direct=up(S*F(31,q**2)*tau**(j-2)*moment(w,2*(w+t-4)-j,src(n==1,False))*F(q)**(2*(t-4)-j)) if 2*(w+t-4)>=j else F(10**10)
    return min(direct,up(S)*min(sum(comb(t-j,l)*opt(4-t+l) for l in range(t-j+1)),hphys(w,j,4-t,w,src(n==1,False))))
R=json.loads(Path(__file__).with_name('lengths.json').read_text())
Y=json.loads((base/'prefix/target.json').read_text())
def report(special=None):
    unresolved=set()
    total=0
    for w,n in groups:
        for j,t in types:
            if j<2:continue
            v0=F(Y[f'{w},{n}'][types.index((j,t))])
            if not v0:continue
            z=min(hbound(w,n,j,t),v0)
            for r,d in product(range(1,j),range(2)):
                key=(w,n,j,t,r,d)
                name=''.join(map(str,key))
                x=F(R[name])
                total+=1
                if z>x and (special is None or special(key)>x):unresolved.add(key)
    assert total==len(R)
    print('direct or improved proper lengths',total-len(unresolved),'of',total)
    return unresolved
if __name__=='__main__':
    left=report()
    assert all((w==2 and j==t==4 or t==5-w) for w,n,j,t,r,d in left)
    print('PASS all exceptions have one free column or two sources and four marks')
