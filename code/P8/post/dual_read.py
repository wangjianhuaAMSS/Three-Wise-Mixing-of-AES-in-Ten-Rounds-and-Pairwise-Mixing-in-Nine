"""The eight restriction inequalities on a Fourier hyperplane."""
import fhigh,sparse,pairweight as pw
from two_read import R,F,up,supp,factor,lru_cache
high={3:('.057566764246','.222482899450','.205680119933','.173177490907'),
      4:('.000252573154','.003348218277','.012809039071','.012829578685')}
@lru_cache(None)
def bound(n,j,y):
    v=[]
    if n==4:
        terms=sparse.detail(j)
        v.append(up(sum(z for (i,h),z in terms.items() if i>=(3 if y else 1))))
    if n>=3:
        C=pw.costs(j)[n]
        W={r:F(1) for r in range(6 if y else j,4*j+1)}
        v.append(pw.simple(C,pw.rate,W))
    v.extend(fhigh.dense(n,a,j) for a in range(max(3,5-n),5))
    assert len(v)==n
    return v
def certify():
    out={}
    for j in (3,4):
        for n in supp:
            raw=sum(bound(n,j,False))
            hi=sum(bound(n,j,True))
            goal=F(R[f'1{n}{j}4{j-1}1'])
            print('Fourier n j, raw high, ratio',n,j,float(raw),float(hi),float(up(factor(1,j))*raw/goal),flush=True)
            assert hi<=raw and hi<F(high[j][n-1])
            out[1,n,j,4,j-1,1]=up(factor(1,j))*raw
            assert out[1,n,j,4,j-1,1]<goal
    print('PASS Fourier hyperplanes, all eight full and eight restricted lengths')
    return out
if __name__=='__main__':certify()
