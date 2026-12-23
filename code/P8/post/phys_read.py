"""All eight physical hyperplane restrictions. Inputs are unrounded rational ceilings."""
import pair_physical as pp,one_physical as low
from high_physical import *
@lru_cache(None)
def get(n,j):
    v=[]
    if n==4:v.append(low.bound(j)[0])
    if n>=3:v.append(pp.pure(n) if j==4 else pp.three(n))
    for i in range(max(3,5-n),5):
        v4=four(n,i,i)
        if j==4:v.append(v4)
        else:
            v2=up(sum(height(n,i,t)**2 for t in supp))
            v.append(up(v4*v2))
    assert len(v)==n
    return v
def certify():
    bounds={}
    for n in supp:
        for j in (3,4):
            h=tuple(get(n,j))
            v=up(factor(1,j))*sum(h)/65536
            goal=F(R[f'1{n}{j}4{j-1}0'])
            print('Physical n j pieces',n,j,*map(float,h),'sum',float(sum(h)),'ratio',float(v/goal),flush=True)
            assert 0<v<goal
            bounds[1,n,j,4,j-1,0]=v
    print('PASS all eight physical hyperplane inequalities')
    return bounds
if __name__=='__main__':certify()
