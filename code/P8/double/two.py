"""Row sums on two active bytes for the abbreviated column profile."""
from pathlib import Path
import sys
from math import isqrt
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'prefix'))
from local import q,Q,k,a,C,M,mul,inv,comb,combinations,np,F,up

S=2**42
D=128**2
E=C[1:,1:]//2
P2=F(520,65536)
v4=F(36077568,q)
x=P2-F(1,k)
y=F(1,k)-F(252,65536)
def mulceil(t,value):
    t=F(t)
    return -((-t.numerator*value)//t.denominator)
def sqr(A):
    assert A.min()>=0
    return np.fromiter((isqrt(int(h))+1 for h in A.flat),dtype=object).reshape(A.shape)
def input_tables():
    result=[]
    for i,j in combinations(range(4),2):
        R=[]
        B=0
        for row in M:
            X=E[mul[inv[row[i]],1:]-1]
            Y=E[mul[inv[row[j]],1:]-1]
            R.append(X.T@Y)
            B=B+(X**2).T@(Y**2)
        result.append(np.stack(R+[B],axis=0).reshape((5,-1)))
    return np.concatenate(result,axis=1)
def mean_table(idx):
    raw=np.loadtxt(here.parent/'dense'/'next_source_means.txt',dtype=np.int64).reshape(2,6,255)
    key=mul[np.asarray(inv[1:]),1:]-1
    assert int(raw.max())*D<2**63
    v=E.T@raw[idx][:,key]@E
    den=D*2**24*k*k
    assert int(v.min())*Q>q*den
    return mulceil(F(S,den),v.reshape(6,-1).astype(object)-den)
def gram_rows(details=False):
    T=input_tables()
    Y=k*T[:4]-D
    assert int(abs(Y).max())**2*6*k*k<2**63
    H=Y@Y.T
    R=T[:4,:2*k*k].astype(object)
    B=T[4,:2*k*k].astype(object)
    A=D-R.sum(0)
    T2=(R*R).sum(0)
    J=k*B-T2
    assert J.min()>=0
    # On each byte support, the coarse Gram row is a linear function of Y.
    U=k*R-A
    cov=(U*(H@U)).sum(0)
    total=sqr(mulceil(F(S*S*q*q,k**10*D**4),cov))
    diag=mulceil(F(S*q,k**4*D**2),k*T2+A*A)-(S*q//Q)
    blocks=[diag.copy()]
    line=8*a*a/k+a**4
    one=2*a*a/k+a**4
    V=sqr(mulceil(F(S*S,k*D**2),J))
    for j in range(1,5):
        g=F(q*comb(3,j),k**(3-j)) if j<=3 else F(0)
        h=F(q*comb(4,j),k**(4-j))
        low=6*g*line*a**(2*j)
        high=6*h*a**(2*j+2)
        ls=mulceil(F(S,D**2)*g*min(a**(2*j),x**j+(k-1)*y**j),B)
        if j==1:
            ls=mulceil(F(S,k*D**2)*g*a*a,J)
            high=6*h*a*a*(up(2*a*a/k+(k-1)*a**4)+3*up(one))**2
            z=(mulceil(2*up(v4/256),S)+3*V)**2
            hs=mulceil(F(q,k**3*S)*a*a,z)
        elif j==2:
            hs=mulceil(F(S,D**2*k**2)*h*a**4,(130**2-B)*k*k-A*A)
        else:
            hs=mulceil(F(S,D**2)*h*x**j,130**2-B)
            hs+=mulceil(h*(j*x*y**(j-1)*(1+v4)/256+y**j),S)
        assert ls.min()>=0 and hs.min()>=0
        diag+=ls+hs
        blocks.append(ls+hs)
        total+=sqr(mulceil(S*low,ls))+sqr(mulceil(S*high,hs))
    var=mulceil(F(1,S),total**2)
    assert diag.min()>0 and diag.max()*10**5<882*S
    if details:return blocks,var
    dmax=sqr(diag*diag.max())
    result=[]
    for idx in (0,1):
        H=mean_table(idx)
        sel=slice(idx*k*k,(idx+1)*k*k)
        v=var[sel]
        z2=v+mulceil(F(k*k,S),(H**2).sum(0))
        z3=mulceil(F(k*k,S**2),(H**3).sum(0))+mulceil(F(1,S),v*(2*H.max(0)+dmax[sel]))
        result.append((z2.reshape(k,k),z3.reshape(k,k)))
    return list(zip(*result))

def mass4():
    # n=3. Common mass, sum of squares, and individual maxima by support.
    tab=(here.parent/'dense'/'sharp_gram_pair.txt').read_text().split()
    assert tab[2:8]==['mass','326','m2','25352','c2','394']
    from three_sources import masses
    scores=masses()[3]
    t=sum(b**4 for b in scores)
    t=min(t,134**4+60**2*(25352-134**2))
    A=36**2-19**2
    B=71**2-19**2-3*A
    C0=142**2-19**2-7*A-7*B
    assert A>0 and B>0 and C0>0
    val=F(19**2*t)
    diag=F(0)
    for m in scores:
        t=m+56
        val+=11*A*m*m*t+B*(4*m*(m+504)+9*t*t)+C0*(m+4088)
        mean=F(130*m,8*k)
        high=F(m+24,8)
        var=F(121,64)*(t-F(m*m,k))
        diag+=k*mean**4+var*(high**2+2*mean*high+3*mean**2)
    return val/8**4,diag

def estimate():
    rows=gram_rows()
    m4,diag=mass4()
    print('n=3 fourth power sum and marginal envelope',float(m4),float(diag))
    results={}
    for j,blocks in enumerate(rows,2):
        peak=F(max(int(t.max()) for t in blocks),S)
        print('degree',j,'max row',float(peak))
        z=peak*m4
        for theta in ([F('.000115'),F('.00012')] if j==3 else []):
            level=int(theta*S)
            line=max(max(max(c.sum(axis=h)) for h in (0,1)) for c in [np.maximum(t-level,0) for t in blocks])
            z=min(z,F(level,S)*m4+F(int(line),S)*diag)
        results[3,j]=up(z)
        M=F(16*4346,k*k)
        e=F('.0000063')*q
        e2=6*q**2*a**4*F(2272,q)**2
        p=F('9.169')
        sm=max(F(int(t.sum()),S) for t in blocks)
        var=max(F(int((t*t).sum()),S**2)-F(int(t.sum())**2,k*k*S**2) for t in blocks)
        l=max(F(int(t.sum(0).max())+int(t.sum(1).max()),k*S) for t in blocks)
        h=(up(l*e)+up(peak*e2))**2
        results[4,j]=up(6*M**4*sm+4*M**3*up(6*var*e)+(p**2+2*p*M+3*M**2)*h)
    print('n,j and length:',[(u,float(v)) for u,v in sorted(results.items())])
    assert results[3,2]<5827 and results[4,2]<6298
    assert results[3,3]<F('89.17') and results[4,3]<F('46.74')
    return results

if __name__=='__main__':estimate()
