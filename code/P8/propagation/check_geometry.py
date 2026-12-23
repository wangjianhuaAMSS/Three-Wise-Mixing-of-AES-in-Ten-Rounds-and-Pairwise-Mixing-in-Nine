"""Field and combinatorial checks for the two-layer pair transfer."""
from itertools import combinations, product
from math import comb

def mul(a,b):
    z=0
    while b:
        if b&1:z^=a
        a=(a<<1)^(0x11b if a&128 else 0)
        b>>=1
    return z

def rank(A,n):
    B=[list(row) for row in A]
    top=0
    for c in range(n):
        pivot=next((m for m in range(top,len(B)) if B[m][c]),None)
        if pivot is None:continue
        B[top],B[pivot]=B[pivot],B[top]
        for j in range(top+1,len(B)):
            a,b=B[top][c],B[j][c]
            if b:B[j]=[mul(a,x)^mul(b,y) for x,y in zip(B[j],B[top])]
        top+=1
    return top

def subsets(n):
    for t in range(n+1):
        yield from combinations(range(n),t)

def geometry():
    M=[[2,3,1,1],[1,2,3,1],[1,1,2,3],[3,1,1,2]]
    checked=0
    for a,b in product(subsets(4),repeat=2):
        if len(a)!=len(b) or not a:continue
        assert rank([[M[i][j] for j in b] for i in a],len(b))==len(a)
        checked+=1
    assert checked==69
    # Rows of the eight-column graph of U=SR MC SR, column-major order.
    G=[[int(i==j) for j in range(16)] for i in range(16)]
    G.extend([[M[r][s] if (k+r-a+s)%4==0 else 0
               for a in range(4) for s in range(4)] for k in range(4) for r in range(4)])
    for S in subsets(8):
        B=[G[4*c+r] for c in S for r in range(4)]
        assert rank(B,16)==4*min(4,len(S))
    print('PASS 69 MixColumns minors and 256 projections of the graph of U')
    # Shorten z zero coordinates, puncture p summed coordinates.
    good=total=0
    for mask in product(range(3),repeat=8):
        z=mask.count(0)
        p=mask.count(1)
        a=mask.count(2)
        d=a+p-4
        dim=4-min(4,z)
        ker=4-min(4,z+a)
        observed=dim-ker
        assert observed==min(a,max(0,d))
        if 0<d<a:
            assert ker==0
            for m in range(a+1):
                rank_m=min(4,z+m)-min(4,z)
                assert rank_m==min(d,m)
            # Exponents in powers of sqrt(q), before the final channel estimates.
            f=int(2*d>a)
            s=min(d,a-d)
            assert -p+f*(2*d-a)==a-4-s
            good+=1
        total+=1
    print('PASS',total,'shortening patterns,',good,'nondegenerate, normalized Fourier scaling')
    # Counts for the exact intermediate support in the low and first terms.
    for t in range(2,5):
        words=[v for v in product(range(3),repeat=4) if v.count(2)==2 and v.count(1)==t-2]
        assert len(words)==6*comb(2,t-2)
        for m,h in product(range(t-1),repeat=2):
            count=sum(1 for v in words for a in product(range(2),repeat=v.count(1))
                      for b in product(range(2),repeat=v.count(1)) if sum(a)==m and sum(b)==h)
            assert count==6*comb(2,t-2)*comb(t-2,m)*comb(t-2,h)
    print('PASS exact-support counts for all degree-two intermediate blocks')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    geometry()
