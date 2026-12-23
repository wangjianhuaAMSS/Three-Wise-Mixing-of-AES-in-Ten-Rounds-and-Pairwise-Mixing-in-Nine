"""Count distinct, actually requested restriction inequalities only."""
import general_read as g, two_read as t, double_read as u, narrow_read as l, physical as ph, dual_read as dr
import phys_read as pr
from fractions import Fraction as F
def check():
    remaining=g.report()
    out={key:min(g.hbound(*key[:4]),g.F(g.Y[f'{w},{n}'][g.types.index((j,t0))]))
         for s in g.R for key in [tuple(map(int,s))] for w,n,j,t0 in [key[:4]]}
    def certify(tests):
        for key,y in tests.items():
            target=F(g.R[''.join(map(str,key))])
            assert 0<=y<=target,(key,float(y/target))
            out[key]=min(out[key],y)
            remaining.discard(key)
        print('distinct covered',len(g.R)-len(remaining),'of',len(g.R))
    d=u.compute()
    certify({(2,n,4,4,r,k):x for (n,k),x in d.items() for r in (1,2,3)})
    t.verify()
    certify({(w,n,2,5-w,1,d):t.bound(w,n,d) for w,n in g.groups if w<=3 for d in (0,1)})
    short=l.cover()
    certify({(1,n,j,4,r,d):g.up(t.factor(1,j))*z for (n,j,r,d),z in short.items()})
    certify(ph.cover_phys())
    certify(dr.certify())
    certify(pr.certify())
    assert not remaining and len(g.R)==164
    print('PASS all 164 proper restrictions')
    assert all(y<=g.F(g.R[''.join(map(str,k))]) for k,y in out.items())
    return out
if __name__=='__main__':check()
