"""Fewer free coordinates at the four-round cut."""
from two_read import *
from trace5 import total as trace5
def terms(n,d):
    for x in range(5-n,5):
        if not d:V=sum(t*r for t,r in zip(G[x],rows))
        elif x==2:V=cols[1]*F('.004486')+F('.01125')*cols[2]
        else:V=cols[1]*cols[x]
        yield x,sig*up(31)+up(G[n][x]*q*V)

def thin(n,j,d):
    c=F('12.25') if not d else 1457
    if d and n<=3:c=450
    if d and n<=2:c=36
    return single(n,d)*F(c,65536)**(j-2)
def pairmass(n):
    return {3:326*2048,4:6*4346*16}[n]
def dual(n):
    parts=[]
    for x,L in terms(n,1):
        if x==1:
            y=1776*(F(7420032331594908,128*q)+36**2*cols[x])
        elif x==2:
            a=pairmass(n)
            y=a*(F('5.06')+36**2*F('.001394')+10**2*F('.000450'))
            y+=peak*F(74949293232578,q)
        else:
            y=65536*(36 if x==3 else 10)*up(cols[x])*L
        parts.append(y)
    print('frequency pair estimate',n,*[float(t) for t in parts],'total',float(sum(parts)))
    return sum(parts)/q
def cover():
    z={}
    for n in supp:
        for j in (3,4):
            for d in (0,1):
                z[n,j,1,d]=thin(n,j,d)
        z[n,4,2,1]=dual(n)
        z[n,4,1,1]=min(z[n,4,1,1],z[n,4,2,1])
    rat=[]
    for (n,j,r,d),x in z.items():
        lim=F(R[f'1{n}{j}4{r}{d}'])
        rat.append(up(factor(1,j))*x/lim)
        if rat[-1]>1:print('OVER',n,j,r,d,float(rat[-1]))
    assert max(rat)<1
    print('one-dimensional and frequency plane',len(rat),'worst ratio',float(max(rat)))
    return z
if __name__=='__main__':cover()
