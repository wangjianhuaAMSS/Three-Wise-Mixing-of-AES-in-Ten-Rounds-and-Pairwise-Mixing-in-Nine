"""Two remaining (w=3,i=t=2) entries. Run after ../dense/check.py.
Uses the support energy and event bounds verified by ../dense/check.py.
"""
from local import F,comb,C,q,k,M,mul,inv,up,combinations,Counter
from pathlib import Path
from prefix_profile import types
import json

d=[None,F('.1283'),F('.00882'),F('.000262'),F('.00001925')]
nu=F('9.514')
cap=[None]*5+list(map(F,['13.25','9.169','4.819','2.499']))
base=Path(__file__).resolve().parent
dense=base.parent/'dense'
def masses():
    E=C[1:,1:]//2
    for i,j in combinations(range(4),2):
        scores=[int((E.T@E[mul[mul[v,inv[u]],1:]-1]).max()) for u,v in M[:,[i,j]]]
        assert sorted(scores,reverse=True)==[130,92,89,89] or max(scores)<=92
    rows=(dense/'sharp_gram_events.txt').read_text().splitlines()
    z={tuple(map(int,r.split()[1].split(','))):int(r.split()[6]) for r in rows[:-1]}
    assert sorted(z[i,j] for i,j in combinations(range(4),2))==[56,56,59,59,60,134]
    assert 'rows 0,1,2 cases 4228250625 extrema 0 45 times 2^-28' in (dense/'new_local_events.txt').read_text().splitlines()
    return {1:[128],2:[130,92,92,92],3:[134]+5*[60],4:[45]*4}
def line(n,B):
    # Upper-count weighted ordered tuples with rank <= stochastic bound.
    r={1:F(1)}
    for _ in range(5):
        s=Counter()
        for j,p in r.items():
            y=min(1,F(2**j-1+2**n-1,B))
            s[j]+=p*y
            s[j+1]+=p*(1-y)
        r=s
    return F(B,8)**6*sum(p*(2**(8-j)-1+2**(7-j)+j-2)**(5-n) for j,p in r.items())
def bound(n,L):
    t=5-n
    h=nu*up(d[t]*sum(line(n,b) for b in L))
    for j in range(t+1,5):
        z=cap[n+j]
        h+=278+nu*up(d[j]*(d[n]+F(1,q-1))*q)*(z*z+z+1)
    return h
if __name__=='__main__':
    x=json.loads((base/'target.json').read_text())
    scores=[bound(n,L) for n,L in masses().items()]
    print('Scaled single-label upper bounds by input weight',*[float(x) for x in scores])
    for n in (0,1):
        limit=F(x[f'3,{n}'][types.index((2,2))])
        u=(scores[0] if n else max(scores))*up(F(6,q**3))
        assert u<=limit
        print('PASS w=3 n=',n,'(2,2)',float(u),'<',float(limit))
