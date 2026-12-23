"""Absolute fourth powers with t per zero physical byte for the high labels."""
from fullhigh import cross,oh,gb
import operators as op
from heavy import grades,grades4,D
from events import *
from math import isqrt
from endgram import sqnorm
@lru_cache(None)
def atom(m,h,i,j):
    if i and j:return op.positive(1,1,m,h,i,j)
    x=oh.cell(m,h,i,j)[0]
    if not x or i==j==0:return x
    if not i:s=m;G=op.coarse(1,1)[h,j]
    else:s=h;G=op.coarse(1,0)[m,i]
    I=[r for r,S in enumerate(op.masks[1:]) if len(S)==s]
    v=sqnorm(G[np.ix_(I,I)]*F(1,k**s))
    return min(x,up(v))
def pair(t,j,L):
    return sum(cross(t,h,g,j)*x*y for h,x in L.items() for g,y in L.items())
@lru_cache(None)
def norm(m,t):
    A=np.array([[up(pair(t,j,{h:atom(m,h,i,j) for h in range(max(j,1),5)})) for i in range(m+1)] for j in range(5)],dtype=object)
    return min(F('9.056127')**2,sqnorm(A.T@A))
@lru_cache(None)
def roots():
    H,G=grades()
    A=[]
    for j in range(5):
        for h in range(max(1,j),5):
            for g in range(h,5):
                X=H[h,j];Y=H[g,j]
                assert X.min()>=0 and Y.min()>=0 and int(X.max())*int(Y.max())<2**63
                V=X if h==g else np.fromiter((isqrt(int(x))+1 for x in (X*Y).flat),np.int64).reshape(k,k)
                A.append((h,g,j,V))
    return A
def columns(t):
    d=2**24
    H=np.zeros((k,k),dtype=np.int64)
    for h,g,j,V in roots():
        n=ceil(cross(t,h,g,j)*d)*(1+int(h!=g))
        assert 0<=n and int(H.max())+n*int(V.max())<2**63
        H+=n*V
    return np.sort(H.ravel())[::-1],d*D
def cap4(t):
    T=grades4()
    return sum(pair(t,j,{h:up(T[h,j]) for h in range(max(j,1),5)}) for j in range(5))
def cost(t):
    assert 0<t<=1
    H,r=columns(t)
    m=0;p=0
    c=norm(3,t)
    for x in H:
        w=int(x)
        if m+4*k*w>=r*c:break
        m+=4*k*w
        p+=4*k*w**4
    else:w=0
    v=(p+(c*r-m)*w**3)/r**4
    z=norm(4,t)*cap4(t)**3
    print('t',float(t),'max3 max4, norm3 norm4, terms and total',*map(float,[F(int(H[0]),r),cap4(t),norm(3,t),norm(4,t),v,z,v+z]),flush=True)
    return up(v+z)
nodes=tuple(F(i,32) for i in (1,2,3,4,5,6,7,8,10,12,16,20,24))
def build():
    return {str(t):str(F(ceil(cost(t)*10**15),10**15)) for t in nodes}
if __name__=='__main__':
    import json
    ref=json.loads((here/'highread.json').read_text())
    assert set(ref)==set(map(str,nodes)) and all(cost(t)<=F(ref[str(t)]) for t in nodes)
    print('PASS weighted high-label readout')

