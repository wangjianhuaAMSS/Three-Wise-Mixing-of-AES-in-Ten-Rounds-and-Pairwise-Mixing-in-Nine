"""A diagonal majorant for two-input and three-input absolute Gram powers."""
from wordrows import *
import endcross as ec
import json
def pair_rows(p):
    ans=[]
    for r in [0,1]:
        records=[]
        for i in range(6):
            base=F(0);special=F(0)
            for j in range(6):
                u=power(0,i,j,r,p)
                v=power(0,i,j,r,p,k)
                extra=sum(comb(p,t)*gamma**t*(power(0,i,j,r,p-t,k) if p>t else k)
                          for t in range(1,p+1)) if r else F(0)
                base+=u+extra
                special+=min(u,4*v)+extra
            records.append((base,special))
        ans.extend(map(max,zip(*records)))
    return tuple(ans)
def terminal(w):
    G=ec.grams(2,2,w)
    z=ec.links(w)
    _,_,beta=ec.coupled([ec.means(1,2,w),F(0)],[z[1],ec.one.pair_center(w)])
    return [beta,*(max(sum(sorted(map(abs,row),reverse=True)[:n]) for row in G)/N for n in [1,3])]
def build():
    out={}
    for p in (2,3):
        row=pair_rows(p)
        print('power',p,*map(float,row),flush=True)
        out['p'+str(p)]=row
    for i in [1,3,5,7,8]:
        row=terminal(ec.weights[i])
        print('terminal',i,*map(float,row),flush=True)
        out[str(i)]=row
    return {key:list(map(str,map(lambda x:ec.upper(x,10**20),row))) for key,row in out.items()}
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    dest=here/'pairpowers.json'
    data=build()
    if '--generate' in sys.argv:dest.write_text(json.dumps(data,indent=1))
    ref=json.loads(dest.read_text())
    assert set(data)==set(ref)
    for key,line in data.items():
        assert len(line)==len(ref[key])
        assert all(0<F(x)<=F(y) for x,y in zip(line,ref[key]))
    print('PASS mixed weights for the two-dimensional full graph')

