"""Positive-matrix proof on D3 and D4 for a dual hyperplane."""
from lineblocks import *
from linesmall import search
from itertools import combinations
from math import isqrt
den=triples.D
@lru_cache(None)
def partition():
    z=grades().reshape((4,-1))
    rare=sum(z)*25000>3*den
    print('exceptional representatives',int(rare.sum()),flush=True)
    assert rare.sum()==6
    P,L=at(1,1)
    _,ev=triples.event_table(triples.rescale(P)[:,1:].T,L)
    x={}
    for i,j,g,w in ev:
        I=15^(1<<i)^(1<<j)
        x[I]=[up(special(*unit(a,c))) for a,c in zip(g.ravel()[rare],w.ravel()[rare])]
    return z[:,~rare],z[:,rare],x
def rotate(I,s):return ((I<<s)|(I>>(4-s)))&15
@lru_cache(None)
def oneblock(p):
    _,z,x=partition()
    d=[F(int(v),den)**p for v in sum(z)]
    def cost(I):
        return k*sum(d[j]*x[rotate(I,s)][j]*sum(w[j] for w in x.values())
             for j in range(len(d)) for s in range(4))
    return max(map(cost,x))
def dyad(h,p):
    H=table()
    E,F0,P0=partition()
    a,b0=H[3][h].row,H[3][h].row4
    Z=sorted((int(x)*int(d)**p for x,d in zip(E[h],sum(E))),reverse=True)
    dscale=den**(p+1)
    R=[0,6,32,80,150,250,500,750,1000,1300,2500,5000,7000,14000,35000,len(Z)-1]
    def cost(i):
        t=Z[i]
        u=sum((x-t)**2 for x in Z[:i])
        return (a*q*t+up(4*k*q*b0*u))/dscale
    normal=min(map(cost,R))
    V=[F(int(v),den)**p for v in sum(F0)]
    W0=[v*F(int(m),den) for v,m in zip(V,F0[h])]
    exc=min(4*k*sum(W0)*peaks()[4+h]**2,4*k*sum(V)*H[3][h].col4,
            q*a*max(W0),up(q*b0*4*k*sum(v*v for v in W0)))
    if h==1:exc=min(exc,oneblock(p))
    a,b0=H[4][h].row,H[4][h].row4
    r=back()[1][h]
    t=H[4][h].col
    whole=min(q*a*t,up(q*b0*r*size(h+1)*t))*sum(D4())**p
    return normal,exc,whole
def bound(l):
    assert l in (3,4)
    u=[dyad(i,l-2) for i in K]
    M=np.array([[up(x) for x in row] for row in u],dtype=object)
    A=M.T@M
    v=search(3,lambda w:list(A@np.array(w,dtype=object)))
    print(l,'columns',[[float(x) for x in row]for row in u],flush=True)
    print(l,'bound',float(v),flush=True)
    return v
limit={3:F('.077564'),4:F('.000011374')}
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    from linesmall import checksmall
    checksmall()
    for l in [3,4]:assert 0<bound(l)<limit[l]
    import aggregate
    aggregate.verify()
    import cuts2
    cuts2.verify()
    assert sum(back()[1][2:3])<F('.000702') and back()[1][3]<F('.00009772')
    assert back()[1][1]<F('.003821') and all(x<y for x,y in zip(front()[1][1:],map(F,['.002688','.007934','.000333','.00003164'])))
    import reversecut,json
    assert reversecut.build()==json.loads(reversecut.file.read_text())
    print('PASS dual lines, plane and D3+D4 on both hyperplanes')

