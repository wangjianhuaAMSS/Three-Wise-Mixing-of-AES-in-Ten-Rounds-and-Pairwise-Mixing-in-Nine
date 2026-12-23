"""Direct application of the two-graph identity to the high path."""
from basic import *
from multiple import many
from six import six
types=[(i,t) for i in range(5) for t in range(max(1,i),5)]
multiplicity={(i,t):comb(4,t)*comb(t,i) for i,t in types}
@lru_cache(None)
def macro(i,t,j,v,a,b,l,m,h):
    n=t-i+v-j
    c=multiplicity[i,t]*multiplicity[j,v]
    p=comb(t-i,a)*comb(v-j,b)*comb(4,l)
    return 2**82*up(c*sigma**n)*p*sigma**(4-l)/rootq**(n-a-b+abs(m-h))
@lru_cache(None)
def shapes():
    out=[]
    for (i,t),(j,v) in product(types,repeat=2):
        for a,b in product(range(t-i+1),range(v-j+1)):
            for l in [3,4]:
                for m,h in product(range(5-l),repeat=2):
                    args=(i,j,a,b,l,m,h)
                    s,r,f,d=pars(*args)
                    if min(s,r)<=0:continue
                    c=macro(i,t,j,v,a,b,l,m,h)
                    out.append(((i,t),(j,v),args,c,r,d))
    return out

def estimate(w,n,index,args,z):
    i,j,a,b,l,m,h=args
    s,r,f,d=pars(*args)
    value=z*basic(index,args)
    if i==0:
        y=mass(w,n,args,z)
        if y is not None and y<value:return 'mass',scalar(y)
    if i==1:
        y=onefree(index,args,z)
        if y is not None and y[0]<=value:return 'free',y
        if s==f==1:
            name,y=one(w,n,index,args,z)
            if y and y[0]<=value*F(135,100):return name,(min(y[0],value),*y[1:])
    if i>=2:
        for fn in (many,six):
            item=fn(w,n,index,args,z)
            if item and item[1][0]<value:return item
    return 'basic',scalar(value)
def high(w,n,scheme,fn=estimate):
    records={tp:[F(0)]*10 for tp in types}
    def idx(i,t):return 2*scheme+int(i>=2) if t==4 else 8
    for left,right,args,c,r,d in shapes():
        z=read(w,n,*right,r,d)
        if not z:continue
        name,term=fn(w,n,idx(*left),args,z)
        assert len(term)==10 and min(term)>=0
        for i,t in enumerate(term):
            if t:records[left][i]+=c*t
    out={p:total(idx(*p),rec) for p,rec in records.items()}
    return out,records[1,4]

