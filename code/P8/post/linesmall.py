"""A common nonnegative Schur comparison for a line or a two-dimensional MDS graph."""
from lineblocks import *
from math import isqrt
def pack(w,x,budget):
    assert len(w)==len(x) and min(w)>=0 and min(x)>=0 and budget>=0
    total=0
    for a,d in sorted(zip(w,x),reverse=True):
        z=min(d,budget)
        total+=a*z;budget-=z
    return total
def search(n,apply):
    seq=[]
    w=[F(1)]*n
    for _ in range(16):
        s=apply(w)
        assert len(s)==n and min(s)>0
        seq.append(max(x/y for x,y in zip(s,w)))
        w=[F(ceil(x*2**48/max(s)),2**48) for x in s]
    return min(seq)
def price(l,w,e,f,m):
    v=sum(x*y for x,y in zip(w,f))
    if l==4:return v
    if l==2:return pack(w,e,m)
    assert l==3
    return min(up(v*pack(w,e,m)),sum(x*up(g*h) for x,g,h in zip(w,e,f)))
def line(l,ids):
    assert l in (2,3,4)
    H=table()
    D=front()[1];E=back()[1]
    def apply(v):
        s=[price(l,v,[t.col for t in H[i]],[t.col4 for t in H[i]],D[i]) for i in ids]
        return [price(l,s,[H[i][h].row for i in ids],[H[i][h].row4 for i in ids],E[h]) for h in K]
    return up(search(4,apply))
def plane(ids):
    H=table()
    D=front()[1]
    def cell(i,t):
        x=sum(min(H[i][h].col*H[i][g].col*up(H[t][h].row4*H[t][g].row4),
            H[i][h].col*H[t][h].row*up(H[i][g].col4*H[t][g].col4),
            H[i][g].col*H[t][g].row*up(H[i][h].col4*H[t][h].col4))
            for g in K for h in K)
        y=pack([up(z.row4) for z in H[t]],[z.col for z in H[i]],D[i])
        return min(x,y*y)
    R=[[cell(i,t) for t in ids] for i in ids]
    U=search(len(ids),lambda w:[sum(x*y for x,y in zip(w,v)) for v in R])
    X=up(U)
    if ids!=two:return X,X
    m=F(4,k)
    return X,min(X,up((1-m)*sum(R[0])+m*sum(R[1])))
def values():
    data={}
    for l,r in [(3,1),(4,1),(4,2)]:
        def col(ids):
            if r==2:return plane(ids)
            v=line(l,ids)
            return v,v
        x=col(low)[0]
        # Every two disjoint information sets cost one column fourth moment apiece per pair.
        f=up(F(1020,q)*backone.fourth()**r)*peaks()[5]**(l-2*r)
        x=min(x,f)
        y,v=col(two)
        j=col(heavy)[0]
        data[l,r]=x,y,v,j
        print(l,r,'one, two, mean, heavy',*map(float,data[l,r]),flush=True)
    return data
limit={(3,1):('.004280','.005761','.005761','.008867'),
       (4,1):('.060738','.061860','.061860','.076754'),
       (4,2):('.00005558','.000202230','.000169457','.000125547')}
limit={t:tuple(map(F,z)) for t,z in limit.items()}
def checksmall():
    data=values()
    assert set(data)==set(limit)
    for k0,v in data.items():assert all(0<x<y for x,y in zip(v,limit[k0]))
    print('PASS two dual lines and the dual plane, with all label groups')
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    checksmall()

