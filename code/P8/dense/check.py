"""Two additional entries of the four-round certificate.
Recompute the six local enumerations with --full. No stored TV bound is used.
"""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import subprocess, tempfile, sys, json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'prefix'))
from local import q,Q,k,a,C,W,mul as mt,inv,M as U,F,up,comb,np
rho2=F(520,256**2)
v2=256*rho2-1
v4=F(36077568,256**4)
d0=rho2-F(1,k)
e0=F(1,k)-F(252,256**2)
P=lambda j:F(4**j+126*2**j,256**j)
def table():
    Y=C[1:,1:]
    S=Y.T@Y
    assert set(np.unique(S))=={252,256,260,520} and min(S.diagonal())==520
    V=W[1:,1:]@Y
    assert abs(V).max()<=32 and (V**4).sum(axis=0).max()<=36077568
    assert ((V**2).sum(axis=0)==256**2*v2).all()
    assert max(abs(x-F(1,k)) for x in [F(252,256**2),F(256,256**2),F(260,256**2)])<=e0
    return Y
def regenerate():
    with tempfile.TemporaryDirectory() as temp:
        for name in ('new_local_events','sharp_gram_events','sharp_gram_pair','sharp_gram_single','next_source_means','sharp_gram_third'):
            path=Path(temp)/name
            subprocess.run(['clang++','-std=c++17','-O3',str(here/(name+'.cpp')),'-o',str(path)],check=True)
            result=subprocess.run([str(path)],check=True,capture_output=True,text=True).stdout
            assert result==(here/(name+'.txt')).read_text(), name
            print('Regenerated',name,flush=True)
def events3():
    lines=(here/'sharp_gram_events.txt').read_text().splitlines()
    pair=(here/'sharp_gram_pair.txt').read_text().split()
    assert pair==('inputs 16581375 mass 326 m2 25352 c2 394 center 22303122 v 75372'.split())
    assert len(lines)==13
    tab={}
    for row in lines[:12]:
        A=row.split()
        i,j=map(int,A[1].split(','))
        assert int(A[3])==255**3
        lo,hi,l,h,m=[int(A[t]) for t in (5,6,8,9,14)]
        tab[i,j]=lo,hi,l,h,m
    assert set(tab)=={(i,j) for i in range(4) for j in range(4) if i!=j}
    return tab
def three(tab,parts=False):
    # scale all probabilities by B=2^21 before squaring.
    B=2**21
    V=range(4)
    def pair(i,j):return tab[i,j][:2]
    def one(i):
        j=(i+1)%4
        return tab[i,j][2:4]
    def cond(i,j):return up(F(tab[i,j][4],256))
    def sq(i,j):return pair(i,j)[1]+56
    def act(t,l,h):
        v=F(k**t*B,Q)
        return F(q,k**t*B**2)*max(abs(v-l),abs(v-h))**2
    t1=4*act(1,0,0)
    t2=0
    for i,j in combinations(V,2):
        l,h=pair(i,j)
        t2+=act(2,l,h)
        C=sq(i,j)
        t2+=F(q,B**2)*(2*a*a*C/k + d0*d0*C+e0*e0*h**2)
    t3=0
    p3=[F(0)]*4
    for i in V:
        l,h=one(i)
        p3[0]+=act(3,l-sum(pair(i,j)[1] for j in V if i!=j),h-sum(pair(i,j)[0] for j in V if i!=j))
        for j in V:
            if i==j:continue
            norm=cond(i,j)+sum(up(sq(i,d)) for d in V if d!=i and d!=j)
            p3[1]+=F(q,k**2*B**2)*a*a*norm**2
        p3[2]+=q*P(3)**2*3*a**4/k
        p3[3]+=q*P(3)**2*a**6
    t3=sum(p3)
    t4=act(4,B-sum(one(i)[1] for i in V)+sum(pair(i,j)[0] for i,j in combinations(V,2)),
      B-sum(one(i)[0] for i in V)+sum(pair(i,j)[1] for i,j in combinations(V,2)))
    p4=[t4,F(0)]
    for j in V:
        norm=up(v4/(64*256))+sum(cond(i,j) for i in V if i!=j)/B
        norm+=sum(up(sq(i,i2)) for i,i2 in combinations(V,2) if j not in (i,i2))/B
        p4[1]+=F(q,k**3)*a*a*norm**2
    for j in [2,3,4]:
        b=P(2)**3
        if j==2:
            W=sum(comb(3,r)*v2**(r-1) for r in (2,3))/64
            b=min(P(2)**2,(up(W)/256+2*P(3))**2)
        p4.append(F(q,k**(4-j))*comb(4,j)*a**(2*j)*b)
    t4=sum(p4)
    print('three d split',*map(float,[t1,t2,t3,t4]),float(t1+t2+t3+t4))
    assert t1+t2+t3+t4 < F('.000332')
    E=2048**2*(2*a*a/k**2*75372+d0**2*394+e0**2*25352)
    m2=F(2048,k**4)*(22303122-6*2**21)+6
    t2=min(t2, (E+(k*up(m2)+up(6)*k/Q)**2)/q)
    print('three sharpened from pairs',float(t1+t2+t3+t4))
    assert t1+t2+t3+t4<F('.000262')
    assert t3<F('.000061') and t4<F('.000022')
    assert t2<F(".000262")
    if parts:
        p2=[(k*up(m2)+up(6)*k/Q)**2/q,2048**2*2*a*a/k**2*75372/q,2048**2*(d0**2*394+e0**2*25352)/q]
        assert sum(p2)==t2
        return [[t1,F(0)],p2,p3,p4]
    return [t1,t2,t3,t4]
def events4():
    raw=(here/'new_local_events.txt').read_text()
    assert raw.splitlines()==[
        'rows 0,1 cases 4228250625 extrema 3860 4329 times 2^-28',
        'rows 0,2 cases 4228250625 extrema 3862 4346 times 2^-28',
        'rows 0,1,2 cases 4228250625 extrema 0 45 times 2^-28']
def pair():
    C=table()
    W=1-2*(mt&1)
    V=(W[1:,1:]@C)**2
    def product(x):
        return F(int((V.T@V[mt[x,1:]-1]).max()),q)
    p=up(product(2)*product(3))
    print('one-site bias cap',float(p))
    return p

def point():
    # Maximize two shifted squared-DDT rows simultaneously at each
    # byte multiplier ratio occurring in an inverse MC column.
    C=np.array(table().T.tolist(),dtype=np.int64)
    C=np.pad(C,((0,0),(1,0)))
    E=(C//2)**2
    R=(14,9,13,11)
    ratios={int(mt[i,inv[j]]) for i,j in combinations(R,2)}
    def fwht(A):
        G=A.copy()
        for i in range(8):
            H=G.reshape(-1,2,1<<i)
            x=H[:,0].copy()
            H[:,0]+=H[:,1]
            H[:,1]=x-H[:,1]
        return G
    worst=0
    F0=fwht(E)
    for g in sorted(ratios):
        F1=fwht(E[:,mt[g]])
        for i in range(0,255,15):
            T=fwht(F0[i:i+15,None,:]*F1[None,:,:])
            assert (T%256==0).all()
            worst=max(worst,int(T.max())//256)
    return F(worst,2**28)

def verify_splits():
    # For a single prescribed zero and two character variables, check
    # existence of disjoint pairs inducing independent forms on the two
    # variables after elimination of the zero-position character.
    for z in range(4):
        for r,s in combinations(sorted(set(range(4))-{z}),2):
            def line(i,j):
                return [mt[U[t][i],U[z][j]]^mt[U[t][j],U[z][i]] for t in (r,s)]
            def valid(j):
                h,g=line(0,j)
                x,y=line(*sorted({1,2,3}-{j}))
                return mt[h,y]!=mt[g,x]
            assert any(valid(j) for j in range(1,4))

def cert(parts=False):
    events4()
    B0=pair()
    assert B0<F('.0061')
    verify_splits()
    # m(z): upper mass of z specified zeros. P(j): any prescribed values.
    m=[1,(1+B0)/256,F(4346,2**28),F(45,2**28),F(0)]
    P3=point()
    assert P3==F(101,2**28)
    print("three-position law cap (times 2^28)",P3*2**28)
    dm1=(1-B0)/256
    dm2=F(3860,2**28)
    caps=[(1-4*m[1]+6*dm2-4*m[3],1-4*dm1+6*m[2]),
          (dm1-3*m[2],m[1]-3*dm2+3*m[3]),
          (dm2-2*m[3],m[2]),(F(0),m[3])]
    def act(z):
        ideal=F(k**(4-z),Q)
        return max(ideal-caps[z][0],caps[z][1]-ideal)
    power=lambda j:F(4**j+126*2**j,256**j)
    @lru_cache(None)
    def raw(z,j):
        # Projection to nonconstant characters on all j selected sites.
        if z+j==4:
            return up([power(2)**4,power(2)*power(3)**2,power(4)**2,power(8)][z])
        if z==0:
            T=sum(comb(4,t)*v2**(j+t-4) for t in range(5-j,5))/64**(4-j)
            if j==1:T=min(T,v4/64**2)
            return up(T/256**j)
        if z==j==1:
            return (v2*up(v4)+4*up(v4)/8)/4096
        if z==1 and j==2:
            return (v2**2+4*v2/8+up(12*v4))/65536
        if z==2 and j==1:
            return up(m[2]*P3-dm2**2/256)
        raise ValueError
    total=0
    graded=[]
    for z in reversed(range(4)):
        t=4-z
        A=comb(4,t)*q*act(z)**2/k**t
        S=[A]
        for j in range(1,t+1):
            # Remove the other-zero restrictions by inclusion and exclusion.
            p=sum(comb(t-j,u)*raw(z+u,j) for u in range(t-j+1))
            if z+j==3:p=min(p,up(m[z]*P3))
            S.append(comb(t,j)*comb(4,t)*q*a**(2*j)*p**2/k**(t-j))
        print('t =',t,'parts x 10^6',*[round(float(v*10**6),8) for v in S])
        if t==2:assert sum(S[1:])<F(".0000063")
        if t==3:assert sum(S)<F(".0000111")
        if t==4:assert sum(S)<F(".0000008")
        graded.append(S)
        total+=sum(S)
    print('q times full-active column bound',float(total))
    assert total<F(".000019245")
    return graded if parts else total


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O.')
    if '--full' in sys.argv:regenerate()
    else:print('Using the three saved event histograms.')
    table()
    three(events3())
    cert()
    data=json.loads((here.parent/'prefix'/'target.json').read_text())
    for n,d in [(3,F('.000262')),(4,F('.00001925'))]:
        target=F(data['1,'+str(n)][7])
        assert target>0 and 4*q**3*F('9.514')**2*d/Q**3<target**2
        print('PASS single column n =',n,'four-round (1,4) target')
