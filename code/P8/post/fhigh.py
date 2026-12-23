"""Direct positive Fourier hyperplane estimate for source weights three and four."""
from backpair import *
from physical import point,stats
from pairweight import rate
@lru_cache(None)
def scales():
    x=single()
    assert all(x[i]<=F(v) for i,v in enumerate(('.032663','.05084','.034808','.008974'),1))
    assert mixed_rows()[2]<F('.002066') and transformed(quad.grades4(),2)<rate[4]
    assert F(int(data2()[1][1].max()),2**44)<rate[2]
    assert sum(quad.grades4().values())<F('.00003164')
    c=F('.000333')
    T={}
    for i in supp:
        two=data2()[1][i-1]
        z=F(int(two.max()),2**44)
        v=sq2(two)
        r=min(F('.00003164'),transformed(quad.grades4(),i))
        T[i]=[None,(x[i],total[1]*x[i]**2),(z,v),(c,c*4157),(r,r*4157)]
    return T
def narrow(i):
    assert i in (3,4)
    if i==3:
        values=(here.parent/'dense'/'sharp_gram_events.txt').read_text().splitlines()[:12]
        e=max(abs(F(int(v.split()[pos]),2**13)-1) for v in values for pos in [8,9])
        assert e<F('.0223')
    else:e=v4
    return 4*(up(e*e/k+a*a*v4/64**(i-2))+up(k)/Q)**2
@lru_cache(None)
def dense(n,i,j):
    t=scales()[i]
    E,V,p,m,f=stats(n,i)
    d=cols[i]
    # Schur estimates split on frequency weight.
    h=max(t[u][0] for u in (2,3,4))
    assert h<t[1][0] and narrow(i)<d
    Y=h*d+(t[1][0]-h)*narrow(i)
    u=sum(t[b][1] for b in supp)
    simple=min(sig*up(u)+up(E*Y),up(f*Y),p*up(u))
    def part(b):
        r,v=t[b]
        z=narrow(i) if b==1 else d
        return min(p*up(v),sig*up(v)+up(E*r*z),up(f*r*z),up(p*m*r*z))
    v=min(simple,up(sum(part(b)**2 for b in supp)))
    return v*up(d**(j-2))
if __name__=='__main__':
    for i in supp:print(i,[(float(r),float(x)) for r,x in scales()[i][1:]])
    for i in (3,4):
        for n in range(5-i,5):
            print(n,i,*[float(dense(n,i,j)) for j in [3,4]])

