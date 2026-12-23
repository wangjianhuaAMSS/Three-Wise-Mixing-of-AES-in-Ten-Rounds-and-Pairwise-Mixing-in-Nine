"""Pricing the number of nonzero physical coordinates in unmarked lanes."""
from meanfront import *
from cosets import root,weight
from fullprice import table as prices
import translane as tl
from shortback import bounds
from itertools import combinations_with_replacement
@lru_cache(None)
def counts(l,w,h):
    v=w+h
    return F(comb(l,h)*sum((-1)**j*comb(v,j)*(b**max(0,v-l-j)-1) for j in range(v+1)),k**w)
def check():
    for l in (3,4):
        for w in range(1,l+1):
            z=[counts(l,w,h) for h in range(l+1)]
            assert min(z)>=0 and sum(z)==1 and not z[0]
@lru_cache(None)
def estimates(l):
    rows=tl.load()
    out={t:Counter() for t in range(1,l)}
    for same in (True,False):
        def val(i,h,d):
            a=max(r[i] for r in rows if (r[0]==r[1])==same and r[2].bit_count()==h)
            return root(F(a,2**([0,0,0,64,64,48,72,54][i])),d)
        C=[val(10-l,h,l) for h in range(4)]
        D=[val(8-l,h,l) for h in range(4)]
        S=[val(3,h,4)*(root(root(F(k),3),4) if l==3 else 1) for h in range(4)]
        V=[root(z*y*y,3) for y,z in zip(D,S)]
        shape=Counter()
        for row in product(range(8),repeat=l):
            p=tuple(sorted(sum((x>>i)&1 for x in row) for i in range(3)))
            shape[p,tuple(sorted(x.bit_count() for x in row))]+=1
        @lru_cache(None)
        def price(h):
            def charge(ones,other):
                u=0
                for ix in combinations(range(l),ones):
                    u+=prod((other if i in ix else C)[t] for i,t in enumerate(h))
                return u
            zero=charge(0,None)
            cost=[0,zero+charge(l,D)]
            if l==3:
                cost+=[zero+charge(2,S)+up(k)*charge(3,S)]
            else:
                cost+=[zero+charge(3,V)+charge(4,S),
                       zero+charge(2,S)+up(k)*charge(3,S)+k*charge(4,S)]
            return cost
        for (p,h),x in shape.items():
            for t in range(1,l):out[t][p]+=F(x*(1 if same else 3)*4*comb(l,t),b**t)*price(h)[t]
    return out
@lru_cache(None)
def labels(l):
    return [''.join(str(i) for i in r[::-1] if i) or '0' for r in prices(l)]+[str(t)+'*' for t in range(l)]
@lru_cache(None)
def family(l,label):
    assert label in labels(l)
    name=label.rstrip('*')
    if name==label:
        key=tuple(sorted(map(int,name.zfill(4))))
        return [mat(l,name,0)],[[1]],[prices(l)[key]]
    d=4 if name=='0' else 3
    keys=[(z,h) for z in range(d+1) for h in range(l if z<d else 1)]
    A=[]
    for z,h in keys:
        t=1 if not h else (d-z)*max(counts(l,w,h) for w in range(1,l+1))
        A.append(mat(l,name,z)*t)
    if name=='0':
        C={r:v[()] for r,v in bounds(l).items()}
    else:C=estimates(l)[int(name)]
    W=[[comb(e.count(0),z)*(e.count(h) if h else 1) for z,h in keys] for e in C]
    return A,W,list(C.values())
def cost(l,label,v,w):
    A,W,C=family(l,label)
    assert len(w)==len(A) and all(type(x) is int and x>=0 for x in w) and w[0]
    v=np.array(v,dtype=object)
    L=sum(F(x,s) for x,s in zip(C,(sum(a*b for a,b in zip(z,w)) for z in W)))
    return L*sum(int(y)*F(v@X@v) for X,y in zip(A,w))
def certificate(l,sol):
    data=[sol[t][0] for t in sol]
    d=len(shape(l))
    assert all(len(row)==d for row in data)
    assert all(sum(x)==10**12 for x in zip(*data))
    value=F(0)
    for label,(v,w) in sol.items():
        assert all(type(x) is int and x>=0 and (not x or modes(label.rstrip('*'),s)) for s,x in zip(shape(l),v))
        value+=up(cost(l,label,v,w))/10**12
    return value
if __name__=='__main__':
    check()
    for l in (3,4):
        print(l)
        for t in range(l):
            A,W,C=family(l,str(t)+'*')
            print(t,len(W),float(sum(C)),float(sum(sum(A[0]))),flush=True)

@lru_cache(None)
def factor(l):
    import json
    p=json.loads((tl.here/'mean.json').read_text())
    return certificate(l,p[str(l)])
def bound(n,l):return factor(l)*up(weight(n)[0])
