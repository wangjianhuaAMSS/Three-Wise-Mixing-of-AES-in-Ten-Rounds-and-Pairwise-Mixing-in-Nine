"""Single-label bound for two active input columns. Compare with the four original targets."""
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'prefix'))
from three_sources import F,comb,up,k,q,nu,d,cap,C,M,mul,inv,combinations
Q=q-1
target=json.loads((here.parent/'prefix'/'target.json').read_text())
def rank4(B):
    # Upper bounds on unnormalized weighted quadruple counts by rank.
    t=B+12
    a=B+252
    b=4*B*(B+60)+9*t**2
    c=11*B**2*t
    def f(j):return (2**(8-j)-1+2**(5-j)+j-2)**3
    return F(a*f(1)+b*f(2)+c*f(3)+(B**4-a-b-c)*f(4),8**4)
def short():
    E=C[1:,1:]//2
    best=0
    for i,j in combinations(range(4),2):
        B=[int((E.T@E[mul[mul[v,inv[u]],1:]-1]).max()) for u,v in M[:,[i,j]]]
        best=max(best,sum(map(rank4,B)))
    return nu*up(d[3]*best)
def thin():
    tokens=(here.parent/'dense'/'sharp_gram_third.txt').read_text().split()
    assert int(tokens[2])==3138584439992
    m3=F(int(tokens[2]),2**41)
    c=F('1.265')
    err=F('2.15')-2*c*m3+c*c*F('1.1283')
    return c*up(734900)+nu*up(d[4]*q*err)
def residual(n,a):
    e={(2,4):F('.001790'),(3,3):F('.000061'),(3,4):F('.000022'),
       (4,3):F('.0000111'),(4,4):F('.0000008')}[n,a]
    h=up(q*e)+F(65536,Q)
    return 278+nu*up(d[a])*(1+cap[n+a])*h
def one(j):
    import numpy as np
    E=C[1:,1:]//2
    G=E.T@E
    assert G.max()==130 and 130**4*128**2<2**63
    for t in range(4):
        H=np.ones_like(G)
        for row in M:
            H*=G[np.ix_(mul[row[0],1:]-1,mul[row[t],1:]-1)]
        A=E.T@H@E
        assert int(A.min())*Q>q*2**38
        if t==0:
            assert int(A.diagonal().max())<=F('1.1283')*2**38
            np.fill_diagonal(A,0)
        assert int(A.max())<=F('1.06467' if t==0 else '1.02145')*2**38
    assert 'max squares 3121' in (here.parent/'dense'/'sharp_gram_single.txt').read_text()
    assert 'extrema 0 45' in (here.parent/'dense'/'new_local_events.txt').read_text()
    m=F(65,64)*(3121+375)
    B=F(65,64)*(45**2+375)
    x,y,z=(F(t)**j for t in ('.1283','.06467','.02145'))
    return up(F(61,8)**2*m*(x-y)+B*m*(y-z)+m*m*z)
def main():
    result={}
    from two import estimate
    support_two=estimate()
    two=short()
    thin4=thin()
    for j in (2,3):
        scale2=F(4*comb(3,j),q**(j-1)*Q**(3-j))
        idx={2:9,3:11}[j]
        def at(a,x):return x if j==2 else up(d[a])*x
        single=at(4,thin4)
        pair=at(3,two)+at(4,residual(2,4))
        limits=[F(target[f'2,{z}'][idx]) for z in (1,0)]
        print('j',j,'one-byte source',float(single),'two-byte source',float(pair))
        assert all(x>0 for x in limits)
        result[1,j]=single**2*scale2
        result[0,j]=max(single,pair)**2*scale2
        assert result[1,j]<=limits[0]**2
        assert result[0,j]<=limits[1]**2
        for n in (3,4):
            h=sum(at(a,residual(n,a)) for a in (3,4))+(one(j) if n==4 else 0)
            limit={2:7260,3:F('108.20')}[j]
            assert scale2*limit**2<=limits[1]**2
            full=h+support_two[n,j]
            assert full<limit and full**2*scale2<=limits[1]**2
            result[0,j]=max(result[0,j],full**2*scale2)
            print('n',n,'full',float(full),'threshold',float(limit))
    print('PASS both groups, all source weights, (2,3) and (3,3).')
    return result
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    main()
