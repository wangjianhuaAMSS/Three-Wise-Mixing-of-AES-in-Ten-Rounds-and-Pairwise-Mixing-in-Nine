"""Positive one-free-word estimates for two marks. Kept in unscaled units."""
from energy import *
from general_read import R
sig=F(q,Q)
supp=range(1,5)
total=[0]+[comb(4,i)*k**i for i in supp]
missing=[F(t*q,Q**2) for t in total]
cols=[0,F('.1283'),F('.007531'),F('.000262'),F('.000019245')]
G=[None,[0,*missing[1:4],cols[1]],
       [0,*missing[1:3],F('.0067'),F('.00073936')],
       [0,missing[1],cols[3],F('.000061'),F('.000022')],
       [0,F('.00000125'),F('.0000064'),F('.0000111'),F('.0000008')]]
rows=[0,F('.1283'),F('.00721'),F('.000694'),F('.000264')]
peak=F('13.25')
def factor(w,j):
    t=5-w
    return F(comb(4,t)*comb(t,j))*F(q)**(5-2*w-j)/Q**(t-j)

def single(n,d):
    L=sig*up(31)
    for x in range(5-n,5):
        if not d:
            V=sum(g*r for g,r in zip(G[x],rows))
        else:
            V=cols[1]*cols[x]
            if x==2:V=cols[1]*F('.004486')+F('.01125')*cols[x]
        T=up(G[n][x]*q*V)
        if x==1:T=min(T,1776*(490 if d else F('12.25'))*up(cols[x]/q))
        L+=T
    return L
def verify_energy():
    D,H,J=physical()
    assert maxval(D)<cols[2] and maxval(H)<G[2][3] and maxval(J)<G[2][4]
    assert maxval(physical(1)[0])<rows[2]
    assert maxval(frequencies()[0])<F('.004486')
def bound(w,n,d):
    z=single(n,d) if w==1 else max(single(t,d) for t in ([1] if n else supp))
    return up(factor(w,2))*z*peak**(w-1)

def verify():
    verify_energy()
    for d in (0,1):
        print('orientation, unnormalized caps',d,*[float(single(n,d)) for n in supp])
    count=0
    for w in range(1,4):
        for n in (supp if w==1 else (0,1)):
            for d in (0,1):
                z=F(R[f'{w}{n}2{5-w}1{d}'])
                h=bound(w,n,d)
                assert h<=z
                count+=1
                print(w,n,d,'ratio',float(h/z))
    assert count==16
    print('PASS all 16 one-free-word two-mark restrictions')
if __name__=='__main__':verify()
