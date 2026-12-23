"""Exact central second and fourth moment totals on complementary weights."""
from events import *
from local import kernel,gfprod
def lines():
    for a in range(1,5):
        for I in combinations(range(4),a):
            for Z in combinations(range(4),a-1):
                R=M[list(Z)][:,list(I)]
                U=kernel(R,a)
                assert U.shape==(a,1) and U.min()>0
                T=gfprod(M[:,list(I)],U)[:,0]
                assert [i for i,t in enumerate(T) if t==0]==list(Z)
                v=tuple(sorted(map(int,mt[inv[U[0,0]],U[:,0]])))
                v=min(tuple(sorted(map(int,mt[inv[c],list(v)]))) for c in v)
                yield a,I,Z,v
def recalc():
    terms=sorted(set(row[3] for row in lines()))
    req=''.join(str(len(v))+' '+' '.join(map(str,v))+'\n' for v in terms)
    return run('linetrace',req)
if __name__=='__main__' and '--build' in sys.argv:
    print(recalc(),end='')

sig=F(q,Q)
@lru_cache(None)
def table():
    lines0=list(lines())
    terms=sorted(set(row[3] for row in lines0))
    txt=(here/'linetrace.txt').read_text()
    if '--full' in sys.argv:assert recalc()==txt
    nums=[list(map(int,l.split())) for l in txt.splitlines()]
    assert len(terms)==len(nums) and all(len(x)==3 for x in nums)
    ans={}
    for v,totals in zip(terms,nums):
        S=[k**5,k*128**5]+totals
        def power(m):
            return sum(comb(m,j)*(-sig)**(m-j)*F(S[j],8**j*q) for j in range(m+1))
        ans[v]=power(2),power(4)
    assert 24*k**2*142**5<2**64 and 6*k**2*142**5<2**64 and k**4*142**5<2**128
    return {(m,I,Z):ans[v] for m,I,Z,v in lines0}
def total(m,r):
    assert r in (2,4)
    return sum(x[r//2-1] for (a,I,Z),x in table().items() if a==m)
def verify():
    import energy
    for m in range(1,5):
        print('weight',m,'sum of squares and fourth powers',*[float(total(m,r)) for r in (2,4)])
    for rev in (0,1):
        X=energy.physical(rev)[1]
        assert 0<=F(energy.msum(X),q)-total(2+rev,2)<=F(6*k*k,q)
    print('PASS exact fifth-length rectangles with two independent checks')
if __name__=='__main__' and '--build' not in sys.argv:verify()
