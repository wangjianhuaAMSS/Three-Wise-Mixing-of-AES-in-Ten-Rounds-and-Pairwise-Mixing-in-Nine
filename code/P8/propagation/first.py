"""APAH A f2. Raw lengths before 2^29 and support-dependent conversion."""
from start import *
@lru_cache(None)
def end(i,index):
    x,y,z=outer(i,1,index)
    m,g=two_outer(i,index)
    return x,min(m,y),min(g,y),z

@lru_cache(None)
def singleline(i,index,r):
    x,m,g,z=end(i,index)
    y=min(up(m*m+g*g),outer(i,1,index)[1])
    N=E.nu(8)
    return min(z*N,up(x*x+y*y)*N,x*min(up(back[2]),r)+y*N)/z

@lru_cache(None)
def joined(n,i,index,p,l,s,f,pre):
    # Dual readout. All lengths before division by the last-step coefficient.
    assert i>0
    x,m,g,z=end(i,index)
    N=E.nu(8)
    if (p,l,s,f) in ((2,3,2,1),(2,4,3,0)):
        v=(first3[n]/rootq**6 if l==3 else first4[n][1]/rootq**7)
        return (x*v+pre*(m*up(F('.088250'))+g*up(power[2])))/q/z
    if s==1 and f:
        v=F(0)
        for h,c in enumerate(flat(n,f,l),1):
            if p==1:
                a=up(F(1020*size(h)*q,Q**2)) if h<=3 else N
                b=up(F(size(2)*size(h)*q,Q**2)) if h<=2 else N
                scale=min(singleline(i,index,a),(x*a+m*b+g*N)/z)
            else:
                a=up(1020*size(h))*q/Q**2 if h<=3 else up(F(1020,q)*F('.11402'))
                scale=(a*x+two_cuts[1]*m+two_cuts[2]*g)/z
            v+=c*scale
        return v/q**l/rootq**(4-l+p)
    if (s,f,l)==(2,1,4):
        mt=moments(n,f)
        if p==2:
            hi=up(row4/q)
            lo=26**2*up(1020)/q
            C=min(hi,(x*lo+outer(i,1,index)[1]*hi)/z)
            return C*sum(y for _,y,_ in mt)/q**4
        v=F(0)
        for _,y,w in mt:
            j=up(y*w)
            v+=j*singleline(i,index,26*up(1020)*y/j)
        return v/q**4/rootq
    return None
@lru_cache(None)
def finish(i,index,p,d,s,f):
    assert d in (0,1) and p in (1,2)
    if not i:
        assert p==2
        return (up(31)/q if s==1 else tau)/rootq
    if p==1:return (singleline(i,index,N) if d else E.nu(8))/rootq
    return middle(i,index,d,min(s,2),f)/outer(i,d,index)[2]/q

def first(w,n,scheme,trace=None):
    out={tp:F(0) for tp in types}
    for p,u in types:
        if p>2:continue
        for args,c in layout(w,p,u):
            p,a,l,m,h,s,f=args
            pre,full,tp,tf=base6(w,n,p,a,l,m,h)
            for i,t in types:
                index=weight(scheme,i,t)
                for d,y in enumerate(step(index,i,t,p,u)):
                    if not y:continue
                    name='F'+tf
                    cost=full
                    if p and d!=2:
                        z=pre*finish(i,index,p,d,s,f)
                        if z<cost:cost,name=z,'R'+tp
                        if w==1 and i and d:
                            z=joined(n,i,index,p,l,s,f,pre)
                            if z is not None and z<cost:cost,name=z,'J'
                    value=cost*c*y
                    out[i,t]+=value
                    if trace:trace(i,t,p,u,l,a,m,h,s,f,d,name,value)
    return out

