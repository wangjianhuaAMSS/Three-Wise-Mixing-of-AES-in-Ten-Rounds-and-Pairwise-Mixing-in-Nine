"""Independent-key AES: four-round operator bounds.
Only exact integer and Fraction arithmetic in tests. Prints are approximate.
Standalone mode uses the previous local and mixed sector certificates.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb,isqrt
import certificate as c
import refine as r
import optimize as b
import pure_upper as prev

A,B,Q=prev.A,prev.B,prev.Q
G=F('.99995')
P=c.P
def root(x,p=2):
    assert x>=0
    if not x:return F(0)
    Z=1<<160
    n=x.numerator*Z**p//x.denominator
    if p==2:y=isqrt(n)
    elif p==4:y=isqrt(isqrt(n))
    elif p==8:y=isqrt(isqrt(isqrt(n)))
    else:
        assert p==6
        lo=0
        hi=1<<((n.bit_length()+5)//6)
        while hi-lo>1:
            m=(lo+hi)//2
            if m**p<=n:lo=m
            else:hi=m
        y=lo
    v=F(y+1,Z)
    assert x<=v**p
    return v

def centered_hs(R,pair):
    q=256
    N=q**4
    M=(N-1)*(N-2)
    f=[]
    for tags in product(range(2 if pair else 5),repeat=4):
        z=sum(a*P[i] for i,a in enumerate(tags))
        h=sum((0,1,1,1,2)[x] for x in tags)
        n=q**(8-h)
        a=tuple(q**(tags.count(0)+tags.count(i))-1 for i in (1,2,3))
        f.append((z,h,a,n-1-sum(a)))
    accum=[0]*17
    for x,h,a,b0 in f:
        for y,k,t,e in f:
            v=M*(q**(8-R[x+625*y])-1)-(N-2)*sum(i*j for i,j in zip(a,t))-b0*e
            accum[h+k]+=v*v
    return sum(F(a,M*M*q**(16-i)) for i,a in enumerate(accum))/b.frame(1,pair)**8

def fiber_hs(R):
    # Squared HS of each raw-coordinate incidence matrix, summed before
    # the change of basis. For pair labels remove the free second channel.
    out=[{},{}]
    for j in range(2):out[j][0,0]=centered_hs(R,j)
    for s,t in product(range(5),repeat=2):
        m=s+t
        if not m:continue
        counts=[Counter(),Counter()]
        for a,d,e,n,raw,z in r.entries(R,1,s,t,False):
            h=sum((0,1,1,1,2,0)[k] for k in a+d)
            f=8-R[z]-n
            assert f>=0
            counts[0][n+2*f-2*(8-m)+h]+=1
            if set(a+d)<={0,1,5}:
                # Project the 4-dim independent free second channel
                # onto m raw positions; MDS gives rank min(m,4).
                n1=n-min(4,m)
                f1=4-R[z]-n1
                assert min(n1,f1)>=0
                counts[1][n1+2*f1-(8-m)+h]+=1
        for j,hist in enumerate(counts):
            out[j][s,t]=sum(a*F(256)**e for e,a in hist.items())/b.frame(1,j)**(8-m)
    return out

def multiply(X,Y):
    return [[sum(a*b0 for a,b0 in zip(row,col)) for col in zip(*Y)] for row in X]

def schatten(hstable,pair):
    if pair:
        w,h,alpha=2,F(8383,8192),F(18,256)
        caps={(0,0):F('.000096'),(0,1):0,(0,2):F('.014'),(0,3):F('.177'),
              (1,1):F('.0039'),(1,2):F('.09')}
    else:
        w,h,alpha=5,F(1045181,4096),r.BYTE
        caps=b.LOCAL.copy()
        caps.update({(0,2):F('.014'),(0,3):F('.177')})
    u=[comb(4,i)*w**(4-i)*h**i for i in range(5)]
    res={}
    for k in (2,3,4):
        X=[[F(0)]*5 for i in range(5)]
        for i,j in product(range(5),repeat=2):
            g=caps.get(tuple(sorted((i,j))),F(1))
            op=g*alpha**(i+j)
            hs2=min(hstable[i,j]*alpha**(2*(i+j)),
                    g*g*min(u[i]*alpha**(2*j),u[j]*alpha**(2*i)))
            X[i][j]=root(hs2*op**(2*k-2),2*k)
        # Trace expansion and Holder. X may be nonsymmetric.
        Y=multiply(list(zip(*X)),X)
        Z=Y
        for _ in range(k-1):Z=multiply(Z,Y)
        res[k]=root(sum(Z[i][i] for i in range(5)))
    print('S4^2 S6^3 S8^4, pair =',pair,*(float(res[k]) for k in (2,3,4)),flush=True)
    return res

def one_side(T,S,pair):
    result={}
    for m in (2,3,4):
        terms=[]
        for s,t in [(m,0),(0,m)]:
            count=Counter()
            for a,d,e,n,raw,z in r.entries(T,4,s,t,not pair):
                if pair and not set(a+d)<={0,1,5}:continue
                y=z+sum(4*P[i] for i in raw)
                # log_256 of number of cosets, one marginal at a time
                levels=[T[z+4*P[i]]-T[z]-T[y]+T[y-4*P[i]] for i in raw]
                # A free second channel contributes 4 to both ranks
                # because m<=4, so the same expression works for pairs.
                assert min(levels)>=4
                count[e,min(levels)]+=1
            value=sum(F(num,256**(e+k)) for (e,k),num in count.items())
            terms.append(value/G**(8-m))
        result[0,m]=root(max(terms))*S[m]
    return result

def mixed11(T):
    cnt=Counter()
    for a,d,e,n,raw,z in r.entries(T,4,1,1):
        assert T[sum(P[i] for i in raw)]==8
        if e==12:assert r.redundant([i for i in a+d if i!=5])
        else:assert e>=16
        cnt[e]+=1
    eps=F('.00016')
    assert (1+F(3,65536)+F(1,Q))**3-1<eps
    return (eps**2*root(F(cnt[12],256**12))+
            root(sum(F(num,256**e) for e,num in cnt.items() if e>12)))/G**3

def atom_checks(R):
    from ten_pair import had,ddt
    # Normalized Walsh in both variables of the pair transition.
    # The matrix entries are normalized squared Walsh coefficients of the
    # inverse permutation. Affine input/output changes permute masks.
    H=[had(v) for v in ddt(c.inv)]
    W=[had(v) for v in zip(*H)]
    assert all(W[i][j]==W[j][i] for i,j in product(range(256),repeat=2))
    assert W[0]==[65536]+[0]*255
    for row in W[1:]:
        assert min(row)>=0 and max(row)<=1024 and sum(row)==65536
        assert sum(x*x for x in row)<=520*65536
    assert b.pair_source(256,F(18,256),F(1,64),F(520,65536))<B
    b.mds(R)
    print('PASS point, partial and full Fourier atom inputs',flush=True)

def five(T,S,pair):
    # One star against four. Singletons of three identical labels
    # give a diagonal embedding. Other triples give a mixed marginal.
    alph=range(2 if pair else 5)
    ranks=Counter()
    for f in product(alph,repeat=3):
        if len(set(f))==1:
            ranks[0]+=4
        elif pair:ranks[1]+=4
        elif any(set(f)<={0,j} or set(f)<={4,j} for j in (1,2,3)):
            ranks[1]+=4
        else:ranks[2]+=4
    assert tuple(ranks[i] for i in range(3))==((8,24,0) if pair else (20,144,336))
    # For a repeated label plus a different one, two marginals
    # together are diagonal in the basis fixed by the repeated label.
    two=A**2*B*S[2]**2/Q
    flat4=S[4]**2/Q**2
    cost14=A*root((ranks[0]*A**2*B**3+ranks[1]*two+ranks[2]*flat4)/G**3)
    off=[]
    for s,t in [(2,3),(3,2)]:
        rows=Counter()
        cols=Counter()
        flat=0
        for a,d,e,n,raw,z in r.entries(T,4,s,t):
            if pair and not set(a+d)<={0,1,5}:continue
            tags={i for i in a+d if i!=5}
            if len(tags)==1:
                assert e==0
                flat+=1
            else:
                assert e>=4
                rows[a]+=F(1,16**e)
                cols[d]+=F(1,16**e)
        assert flat==24*len(alph)
        off.append(root(max(rows.values())*max(cols.values())))
    cost23=(root(24*A**4*B**3)+A**5*max(off))/root_down(G**3)
    return {(1,4):cost14,(2,3):cost23}

def root_down(x):
    y=root(x)-F(1,2**160)
    assert 0<y and y*y<=x
    return y

def check_caps(caps,target):
    # caps contains absolute bounds, already including the operators.
    C=[[caps.get(tuple(sorted((i,j))),A**(i+j)) for j in range(5)] for i in range(5)]
    print('matrix / A^5')
    for row in C:print(' '.join('%.6g'%float(x/A**5) for x in row))
    if target:
        b.positive([[(target if i==j else 0)-C[i][j] for j in range(5)] for i in range(5)])
        print('PASS exact positive definiteness',target,flush=True)
    return C

RHO=F('8.05e-22')
SIGMA=F('4.55e-19')

def certify(rho=RHO,sigma=SIGMA):
    R=c.make_matrix()
    atom_checks(R)
    hs=fiber_hs(R)
    T=c.ranklist(R,4)
    matrices=[]
    for p in (False,True):
        S=schatten(hs[p],p)
        caps=one_side(T,S,p)
        caps.update(five(T,S,p))
        if p:
            more=b.GLOBAL.copy()
            more.update({(1,3):F('.00037'),(2,2):F('.0003')})
        else:
            more={(0,0):F('5e-23'),(0,1):F('1e-22'),(1,1):mixed11(T),
                  (1,2):F('1e-12'),(1,3):F('4e-8'),(2,2):F('4e-8')}
        for key,value in more.items():
            if key not in caps:caps[key]=value*A**sum(key)
        matrices.append(check_caps(caps,sigma if p else rho))
    return matrices

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    certify()
