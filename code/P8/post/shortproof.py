"""Exact reassembly of the projected one-byte source on the full right graph."""
from shortsmall import *
import four_sample,shift_mom
import json
den=1<<65
def integer_weights(l,r,w):
    caps=bounds(l)[r]
    assert len(w)==len(caps) and len(w)>0 and all(type(t) is int and t>=0 for t in w)
    assert list(caps)[0]==() and w[0]>0 and min(caps.values())>0
    shares=[(a,F(v,sum(w))*caps[()]/h) for v,(a,h) in zip(w,caps.items()) if v]
    y=[]
    for n in expansion(l):
        total=sum(x*weight(l,r,n,a) for a,x in shares)
        assert total>0
        y.append(isqrt((den**2*total.denominator-1)//total.numerator)+1)
    return np.array(y,dtype=object)
def proof(l):
    import signproof
    H=bounds(l)
    assert set(H)=={r for r in combinations_with_replacement(range(l+1),4) if sum(r)>=l}
    choices=json.loads((here/'short.json').read_text())
    opts={r:choices[str(l)+''.join(map(str,r))] for r in H}
    G=batch(l,[r for r,(a,w) in opts.items() if a])
    modified=signproof.proof() if l==4 else {}
    total=F(0)
    for r,(mode,w) in sorted(opts.items()):
        y=integer_weights(l,r,w)
        if mode:
            v=F(256*int(y@G[r]@y),W0*scl**l)
        else:v=table(l,r,y)
        z=up(H[r][()]*placement(l,r)*v/256**(4*l-sum(r)))/den
        if r in modified:z=min(z,modified[r])
        total+=z
        print(l,''.join(map(str,r)),int(mode),float(z))
    print('combined D1 projected cost',l,float(total))
    assert total<limit(l)
    return total
def limit(l):return F('.013199' if l==3 else '.000093781')
if __name__=='__main__':
    assert __debug__
    shift_mom.check()
    four_sample.conditional_audit()
    four_sample.audit()
    for l in (3,4):proof(l)
    print('PASS projected common source D1, full right graph, weights 3 and 4')

