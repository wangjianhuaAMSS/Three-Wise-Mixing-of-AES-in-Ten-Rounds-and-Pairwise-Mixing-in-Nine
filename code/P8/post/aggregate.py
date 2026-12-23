"""Trace estimates of the positive squared-entry matrix on both sides."""
from lineblocks import *
from linesmall import pack
def moment():
    T=table()
    C=peaks()
    d,e=front()[1],back()[1]
    peakrow=[]
    peakcol=[]
    B=F(4157)
    weights=[]
    areas=[]
    entries=[]; pos=F(0)
    for y in K:
        peakrow.append(sum(T[i][y].row4 for i in range(5)))
    for i,t in enumerate(types):
        cost=F(0);A=[]
        for y in K:
            a=T[i][y]
            h=size(y+1)
            g=C[t+1+y]**2
            area=min(dims[i]*a.col,h*a.row,B)
            val=min(dims[i]*a.col4,h*a.row4,g*area)
            A.append((val,q*a.col*a.row))
            weights.append(g)
            areas.append(val/g)
            entries.append(area)
            cost+=a.col4
        peakcol.append(cost)
        pos+=up(sum(min(u*v,u*w,v*z) for u,z in A for v,w in A))
    total=pack(weights,areas,B)
    assert sum(entries)>=B or sum(areas)<B
    def squares(peak,counts):
        return pack(peak,[a*b for a,b in zip(peak,counts)],total)
    return total,max(peakrow),max(peakcol),squares(peakrow,[size(i+1) for i in K]),squares(peakcol,dims),pos
limits=tuple(map(F,['425096','.241','.413','52503','24520','24432']))
def verify():
    out=moment()
    assert len(out)==len(limits) and all(0<x<y for x,y in zip(out,limits))
    print('PASS total, row/col peak, row/col square, qHS',*map(float,out),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    verify()
