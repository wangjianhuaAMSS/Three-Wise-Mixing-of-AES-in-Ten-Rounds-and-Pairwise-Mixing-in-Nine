"""Full-rank joint readouts. Contribution from a missing byte lane."""
import dual_joint as dj,physical as ph
from physical import F,comb,q,sig,up,cols,block,supp,k,stats
from functools import lru_cache
b=256
@lru_cache(None)
def budget(n,a,i):
    # Summed over the missing sets of size a, averaged over all words.
    E,V,P,m,f=stats(n,i)
    D,T=0,0
    peak=0
    for j in range(1,a+1):
        g,r,z,c,h,o=block(i,j)
        scale=F(comb(4-j,a-j),b**a)
        D+=scale*z
        T+=scale*h
        peak=max(peak,c)
    D=min(D,comb(4,a)*F('9.514')**2/b**a)
    T=min(T,D*peak)
    V=min(T*P,sig*T+peak*up(E*T*comb(4,a)/q))
    U=min(P*up(D*T),sig*up(D*T)+up(peak*E*T*comb(4,a)/q))
    return U,V
def pieces(n,l):
    extra=sum(w if l==4 else up(w*t) for t,w in (dj.weighted(n,i) for i in range(5-n,5)))
    # With at least one extra specified intermediate word, leave out terms
    # with all words fixed or all lanes missing. The source is zero there.
    c=up(1020)*sig**l/65536**l
    main=[q*c*sum(budget(n,a,i)[l-3] for i in range(5-n,5)) for a in range(1,4)]
    return main+[(2**l-2)*14*c*extra]
@lru_cache(None)
def missing(n,l):return sum(pieces(n,l))
if __name__=='__main__':
    for l in [4,3]:
        for n in supp:
            print('missing, sizes one to three, extra, total',l,n,*map(float,pieces(n,l)),float(missing(n,l)),flush=True)

