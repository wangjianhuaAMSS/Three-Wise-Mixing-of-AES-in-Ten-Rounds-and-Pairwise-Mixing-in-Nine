"""Exact uniform and pointwise estimates for a D2 -> D4 row."""
from energy import *
s=F(q,Q)
raw=here/'row24.txt'
@lru_cache(None)
def limits():
    data=raw.read_text().splitlines()
    joint={int(t[1]):list(map(int,t[2:])) for row in data if (t:=row.split())[0]=='joint'}
    marg={int(t[1]):list(map(int,t[2:])) for row in data if (t:=row.split())[0]=='marg'}
    marginal=marg
    D=128**4
    mu=F(k,Q)
    axis={}
    for h,row in marg.items():
        v=[k**4]+row[1:]
        w=sum(comb(4,r)*v[r]*(-mu)**(4-r)/D**r for r in range(5))
        assert w>0
        axis[h]=F(q,k)*a*a*k*up(w)
    agg=[];peak=0
    for d,(lo,hi,t,u,v) in joint.items():
        coarse=F(q,k*k)*up(F(k*u,(16*D)**4))
        marg=axis[d]+axis[4-d]
        doub=q*a**4*up(F(k*v,D**4))
        if __name__=='__main__':print('reverse 4->2',d,*map(float,[coarse,marg,doub,coarse+marg+doub]))
        agg.append(coarse+marg+doub)
        delta=max(F(hi,D)-F(k*k,Q),F(k*k,Q)-F(lo,D))
        peak+=q*(4 if d==1 else 2)*(delta**2/k**2 + a*a*(F((marginal[d][0]+marginal[4-d][0]+16)*hi,D*D*k)-F(2*lo*lo,D*D*k*k))+a**4*F(t,D*D))
    return up(4*agg[0]**2+2*agg[1]**2),peak
if __name__=='__main__':
    print('reverse operator, peak',*map(float,limits()))

def check():
    if '--full' in sys.argv:assert run('row24','')==raw.read_text()
    assert 142**4<2**31 and 142**4*(k-4)**4<2**64
    assert 2**8*k*k<2**30 and k**3*(16*k*k*16+k*k+1)**4<2**127
    J,R=limits()
    assert J<F('.003267') and R<F('.000002715')
    print('PASS full physical output from two active bytes',float(J),float(R))
if __name__=='__main__':check()
