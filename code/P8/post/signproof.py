"""Joint use of shifted subcodes and exceptional sign events on three layouts."""
from signfront import matrices,betas,sb,scl
from shortproof import integer_weights,den
from shortfront import placement,up,F,here,np
import json
grid=10**12
def cost(d0,m,t,w,x):
    r=sb.shape(d0)
    assert type(m) is int and 1<=m<=4 and type(t) is int and 0<t
    assert len(x)==256 and all(type(i) is int and 0<=i<=grid for i in x)
    assert min(w)>=0
    y=integer_weights(4,r,w)
    eta=sb.relative(d0)
    H=sb.bounds(4)[r][()]
    G=matrices()
    def at(v,a):return F(256*int(v@G[d0,a]@v),scl**4)
    x=np.array(x,dtype=object)
    u=up(at((grid-x)*y,0))/den
    v=up((1+m*t*eta)*sum(c*at(x,a) for a,c in enumerate(betas(m,F(t)))))
    return (u+v)*up(H*placement(4,r)/256**d0)/grid
def proof():
    X=json.loads((here/'sign.json').read_text())
    return {sb.shape(h):cost(h,*X[str(h)]) for h in range(3)}
if __name__=='__main__':
    X=proof()
    print([(r,float(v)) for r,v in X.items()])
    print('three layouts',float(sum(X.values())))
