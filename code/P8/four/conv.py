"""Final two-column estimates. Run with --full to regenerate the joint histogram."""
from pathlib import Path
from functools import lru_cache
import json,sys,subprocess,tempfile
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base.parent/name) for name in ('prefix','dense','double')]
from local import *
import two,check
S=76800
nu=F('9.514')
N=nu**2
Z=2**32
def ceil(t):return -(-t.numerator//t.denominator)
def root4(x):return up(up(x))
def comparison():
    spec={(0,0):F('6.269'),(0,1):F(0),(0,2):65536*F('.00005747'),(0,3):65536*F('.00004503'),
           (1,1):F('1.094'),(1,2):F('1.945'),(2,2):F('1.426')}
    return [[spec.get(tuple(sorted([i,j])),65536*a**(i+j)) for j in range(5)] for i in range(5)]
@lru_cache(None)
def fullparts():return check.cert(parts=True)
def weight4():
    L=fullparts()
    U=comparison()
    parts=[up(sum(s[j] for s in L if len(s)>j)) for j in range(5)]
    r=sum(sum(x*y for x,y in zip(row,parts))**2 for row in U)
    assert r<F('.000765')
    print('Full support h cap',float(r))
    return r

def regen(name):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'run'
        subprocess.run(['clang++','-std=c++17','-O3',str(base/(name+'.cpp')),'-o',str(exe)],check=True)
        assert subprocess.check_output([str(exe)])==(base/(name+'.txt')).read_bytes()
        print('Regenerated',name,flush=True)

@lru_cache(None)
def hist3():
    rows=(base/'spectrum.txt').read_text().splitlines()
    assert rows[0]==(base.parent/'dense'/'sharp_gram_pair.txt').read_text().strip()
    obs=[tuple(map(int,z.split())) for z in rows[1:]]
    assert all(0<t<=22304146 and n>0 for t,n in obs) and sum(n for t,n in obs)==k**3
    assert obs==sorted(obs)
    e=2048**2*(2*a*a/k**2*75372+check.d0**2*394+check.e0**2*25352)
    assert e<75305
    energies=check.three(check.events3())
    other=sum(energies[j] for j in (0,2,3))
    assert other+e/q<F('.0001011')
    def bound(t):
        M=6+F(2048,k**4)*(t-6*2**21)
        return F('.0001011')+(k*up(M)+up(6)*k/Q)**2/q
    return [(bound(t),n) for t,n in reversed(obs)]
def blocks():
    diag=sum(two.gram_rows(details=True)[0])
    g=two.mulceil(N*Z/two.S,diag).reshape(2,k,k)
    assert g.max()<Z
    T=np.asarray(g,dtype=np.int64)
    line=np.maximum(np.sort(T,axis=1).max((0,2)),np.sort(T,axis=2).max((0,1)))
    all2=np.sort(T.reshape(2,-1),axis=1).max(0)
    def hist(A):
        return [(int(i),int(h)) for i,h in zip(*np.unique(A,return_counts=True))][::-1]
    return {1:[(ceil(Z*N*F('.1283')),k)],2:hist(all2),-2:hist(line),
             3:[(ceil(v*N*Z),n) for v,n in hist3()]}
def envelope():
    B=blocks()
    assert all(sum(n for v,n in B[i])==k**max(1,i) for i in B)
    assert all(v==sorted(v,reverse=True) or all(a[0]>=b[0] for a,b in zip(v,v[1:])) for v in B.values())
    def slot(i,j,r,l):
        H=B[-2 if i==2 and r==1 else i]
        G=B[-2 if j==2 and r==1 else j]
        s=t=0
        n=k**r
        ans=0
        x,j1=H[s];y,j2=G[t]
        while n:
            m=min(n,j1,j2)
            ans+=m*max(0,x-l)*max(0,y-l)
            n-=m;j1-=m;j2-=m
            if not n:break
            if not j1:s+=1;x,j1=H[s]
            if not j2:t+=1;y,j2=G[t]
        return F(ans,Z**2)
    def expense(t,rate):
        l=ceil(rate*Z)
        assert l>=w4*Z
        ans=2*S*F(l,Z)
        for c in range(t,5):
            for i,j in product(range(1,min(c,3)+1),repeat=2):
                r=i+j-c
                if r>=0:
                    ans+=comb(4-t,c-t)*comb(c,i)*comb(i,r)*slot(i,j,r,l)
        return ans*q/S**2
    w4=weight4()
    L=[0]+[expense(t,F(z)) for t,z in enumerate(['.02','.02','.0095','.000765'],1)]
    print('Density caps',*[float(x) for x in L])
    assert all(x<y for x,y in zip(L[1:],[46000,8600,1530,180]))
    return L
@lru_cache(None)
def centered3(m):
    # Unrestricted-character expansion for a 2 -> 3 line. No
    # complementary subtraction for the zero-coordinate events is needed.
    z=m-64
    t=m+12
    w=m+60
    h=m+252
    base=z**4+6*z*z*7*t+4*max(z,0)*(7*m*t+42*w)+7*m*m*t+378*t*t+168*h
    special=sum(comb(3,j)*root4(F(16**j*8**(3-j)*h,256**j)) for j in (1,2,3))
    return (((root4(base)+special)/64+F(1,Q))**4)/256
def j23():
    R=two.input_tables()[:4]
    assert 0<=R.min()<=R.max()<=130
    cap=2**44
    upper=[ceil(cap*centered3(i)) for i in range(131)]
    assert max(upper)*4<2**63
    ans=F(int(np.array(upper,dtype=np.int64)[R].sum(0).max()),cap)
    print('Centered fourth moment n=2, t=3',float(ans))
    assert ans<F('.0812')
    return ans

def verify():
    L=envelope()
    sig=F(q,Q)
    m3=F(3138584439992,2**41)
    j1=F('2.15')-4*m3+6*F('1.1283')-3
    small3=two.mass4()[0]/q+sig**4*6*k*k/q
    small4=F('13.25')**2*(up(F('.00000125'))+sig*up(F(4*k,q)))**2+sig**4*4*k/q
    assert sum(fullparts()[0])<F('.00000125')
    # For n=4,t=2 include the support constant as well.
    assert sum(fullparts()[1])<F('.0000064')
    dense={2:[j23(),F('.001790')],3:[small3,F('.000061'),F('.000022')],
           4:[small4,F('.0000064'),F('.0000111'),F('.0000008')]}
    prices=[(1+root4(L[4]*j1))**4]
    for n,seq in dense.items():
        p=[1,F('9.169')-1,F('4.819')-1,F('2.499')-1]
        h=sum(L[5-n+i]*x*p[i]**2 for i,x in enumerate(seq))
        prices.append((sig+root4(h))**4)
    print('Four weighted prices',*[float(z) for z in prices])
    tab=json.loads((base.parent/'prefix'/'target.json').read_text())
    for n,bound in enumerate(['2613998455245.13','1355202300748.88']):
        z=S**2*(prices[0] if n else max(prices))
        goal=F(tab[f'2,{n}'][13])
        print('w=2 n=',n,'tensor norm squared',float(z),'target',bound)
        assert z<F(bound)<=goal**2*q**3
    print('PASS both two-column (4,4) targets.')
    return {n:S**2*(prices[0] if n else max(prices)) for n in (0,1)}
if __name__=='__main__':
    if '--full' in sys.argv:regen('spectrum')
    verify()
