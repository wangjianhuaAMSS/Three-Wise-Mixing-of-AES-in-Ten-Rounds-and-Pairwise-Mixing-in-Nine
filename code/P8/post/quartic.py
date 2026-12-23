"""An exactly checked positive quadratic form on the quadratic monomials."""
from itertools import combinations_with_replacement
from functools import lru_cache
from math import comb, factorial,prod
from fractions import Fraction as F
@lru_cache(None)
def orbit(m,t):
    X=list(combinations_with_replacement(range(m+t),2))
    def key(x,y):
        r=tuple(sorted((x.count(a),y.count(a)) for a in range(m)))
        return r+tuple((x.count(a),y.count(a)) for a in range(m,m+t))
    def orb(i,j):
        x,y=X[i],X[j]
        return min(key(x,y),key(y,x))
    A=sorted(set(orb(i,j) for i in range(len(X)) for j in range(len(X))))
    Q=[[A.index(orb(i,j)) for j in range(len(X))] for i in range(len(X))]
    def mon(x,y):return tuple((x+y).count(a) for a in range(m+t))
    M={mon(x,y):[0]*len(A) for x in X for y in X}
    for i,x in enumerate(X):
        for j,y in enumerate(X):M[mon(x,y)][Q[i][j]]+=1
    def reduced(z):return tuple(sorted(z[:m]))+z[m:]
    E={reduced(z):v for z,v in M.items()}
    assert all(row==E[reduced(z)] for z,row in M.items())
    B={z:24//prod(factorial(x) for x in z) for z in E}
    return A,Q,E,B
def instance(m,t,V):
    # Y weight 4, Z combined weights 1,2
    A,Q,E,B=orbit(m,t)
    def x(a,b,c=0,d=0):return (0,)*(m-2)+tuple(sorted((a,b)))+(c,)+(d,)*(t-1)
    free={x(3,1),x(3,0,1)}
    prices={x(4,0):V[0]**2,x(2,2):V[1]**2/2,x(0,0,4):V[2]**2}
    if t==2:prices[x(0,0,0,4)]=V[3]**2
    return E,B,free,prices
def verify(m,t,V,cert):
    A,Q,E,B=orbit(m,t)
    _,_,free,prices=instance(m,t,V)
    p=[F(x,10**8) for x in cert]
    assert len(p)==len(A)
    M=[[p[i] for i in row] for row in Q]
    for i in range(len(M)):
        assert M[i][i]>0
        for j in range(i+1,len(M)):
            v=M[j][i]/M[i][i]
            for k in range(i+1,len(M)):M[j][k]-=v*M[i][k]
    z=F()
    for key,row in E.items():
        v=B[key]+sum(a*b for a,b in zip(row,p))
        if key in prices:
            assert v>=0
            z+=v*prices[key]
        elif key not in free:assert v==0
    return z

cert={4: [148942882835, -200000000, -4405705626, 8211411252, -200000000, 3410865543, -200000000, -2727156662, 2127156662, -984918247, 384918247, -200000000, -820618222, -304023428, -570536746, 1041236444, -295976572, 541073492, -200000000, 98954557, 131619601, -1074091072, -716665746, -1125518993, 474091072, -241667127, 525518993, -454631682, -696611522, -145368318, 96611522, 318435670, 125542614, 17223361671, -400000000, -400000000, 228895389, -828895389, -400000000], 3: [203819778975, -200000000, -3662546168, 6725092336, -200000000, 3679688421, -200000000, -3194151077, 2594151077, -755819323, 155819323, -200000000, -1131109133, -279326887, -542802089, 1662218266, -320673113, 485604178, -200000000, 87038703, 114015973, -1409978644, -702565436, -1069465831, 809978644, -248717282, 469465831, -473254537, -683278293, -126745463, 83278293, 274284052, 107128559, 16282733990, -400000000, -400000000, 198151171, -798151171, -400000000]}
