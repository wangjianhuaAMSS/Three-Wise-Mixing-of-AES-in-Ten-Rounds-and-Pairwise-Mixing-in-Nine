"""The common [5,2] dual graph, read by two low columns at the next step."""
import json,sys
import dual_joint as d,mask_moments as mm
from dual_joint import F,q,Q,comb,up,supp,pw,sparse
from endone import caps
from pathlib import Path
file=Path(__file__).with_name('first3.json')
def prices():
    g=caps((F(1),)*4,1)[2][1]
    z=mm.two()[0]-F(511,65536)*(mm.sig**2*(1-F(1,256**2)))**2
    t=[mm.one()[7],z,mm.fourth(),mm.fourth()]
    return [g]+[F(1020*comb(4,h)*3**h,256**h)*x for h,x in enumerate(t,1)]
def value(n,i,c):
    choices=[(74,0,22,3,1),(69,0,21,10),(84,0,14,2),(86,0,13,1)]
    out=[]
    for t in [choices[i-1],(1,),d.weights(i,3)]:
        assert 1<=len(t)<=5 and min(t)>=0 and t[0]>0
        W={12-z:sum(t)/sum(comb(z,h)*F(x,c[h]) for h,x in enumerate(t)) for z in range(5)}
        if i==1:v=up(sum(x*W[sum(ky)] for (a,ky),x in sparse.detail(3).items() if a==4))
        elif i==2:v=pw.simple(pw.costs(3)[n],pw.rate,W)
        else:v=d.high(n,i,3,W)
        out.append(v)
    return min(out)
def build():
    c=prices()
    assert len(c)==5 and min(c)>0
    print('prices',*map(float,c),flush=True)
    out={}
    for n in supp:
        u=[d.absent(n,3)*F(3,4)]+[value(n,i,c) for i in range(5-n,5)]
        print(n,*map(float,u),'total',float(sum(u)),flush=True)
        out[str(n)]=str(F(mm.ceil(sum(u)*10**16),10**16))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    v=build()
    if '--generate' in sys.argv:file.write_text(json.dumps(v,indent=1))
    assert json.loads(file.read_text())==v
    print('PASS four first-return dual triples')

