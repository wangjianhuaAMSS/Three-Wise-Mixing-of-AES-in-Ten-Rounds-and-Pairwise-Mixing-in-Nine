"""Check the finite inequalities of the accompanying three-point AES proof.

Python 3.9+, standard library only. No random input, floating point, or external
tables. This program checks the numerical part; it is not a formal proof of
the reduction from AES. All indices use input before output.
"""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from functools import lru_cache
from math import prod
q = 256
P = [5**j for j in range(8)]

def mul(a,b):
    r=0
    while b:
        if b&1: r^=a
        a=(a<<1)^(0x11b if a&128 else 0)
        b>>=1
    return r

mt = [bytes(mul(i,j) for j in range(q)) for i in range(q)]
inv = [0]+[row.index(1) for row in mt[1:]]

def add(B,x):
    # Add a packed 8-entry row over GF(256) to echelon basis B.
    for k,y in enumerate(B):
        c=x&255
        if c:
            if y:
                x ^= int.from_bytes(y.translate(mt[c]),'little')
            else:
                v=x.to_bytes(8,'little').translate(mt[inv[c]])
                return B[:k]+(v,)+B[k+1:]
        x>>=8
    return B

def make_matrix():
    # Eight base-5 digits encode the four input and four output constraints.
    # Digits 0..4: no constraint, a=0, b=0, a+b=0, a=b=0.
    rows=[1<<(8*i) for i in range(4)]+[int.from_bytes(bytes([2,3,1,1][(j-i)%4] for j in range(4)),'little') for i in range(4)]
    R=bytearray(5**8)
    def rec(i,B,a):
        if i<0:
            R[a]=8-B.count(None)
            return
        z=rows[i]
        A=add(B,z)
        for t,D in enumerate((B,A,add(B,z<<32),add(B,z^(z<<32)),add(A,z<<32))):
            rec(i-1,D,a+t*P[i])
    rec(7,(None,)*8,0)
    return R

def ranklist(R,d):
    if d==1: return R
    assert d==4
    # The middle ShiftRows, MixColumns, ShiftRows splits by middle column v.
    a=[0]*(5**8)
    for v in range(4):
        ids=[0]
        for i in range(8):
            j=(i-v)%4 if i<4 else 4+(v-i)%4
            ids=[x+c*P[j] for c in range(5) for x in ids]
        for j,x in enumerate(ids):
            a[j]+=R[x]
    return a

def labels(Q):
    # Symbols 0..4 are inclusive subspaces. 5 is an arbitrary residual.
    sizes=((Q-1)*(Q-2),Q-1,Q-1,Q-1,1,Q**2)
    for p in product(range(6),repeat=4):
        z=sum(P[i]*(c%5) for i,c in enumerate(p))
        raw=tuple(P[i] for i,c in enumerate(p) if c==5)
        weight=prod(sizes[c] for c in p)  # exact pattern, raw variables free
        n=prod((Q**2,Q,Q,Q,1,Q**2)[c] for c in p)
        w=tuple(Q**(p.count(0)+p.count(i))-1 for i in (1,2,3))
        yield z,raw,weight,(1,)+w+(n-sum(w)-1,)

def majorant(R,d):
    # V is the numerator of the bound V[i,j] / sqrt(W[i]*W[j]).
    # Omitted sectors are bounded by 1 separately, never by 0.
    Q=q**d
    L=Q**4
    D=(L-1)*(L-2)
    lab=list(labels(Q))
    N=len(lab)
    W=[l[2]*D for l in lab]
    I=[[i for i,l in enumerate(lab) if len(l[1])==s] for s in range(5)]
    @lru_cache(None)
    def centered(a,b,r):
        # D times |joint count - expectation from global equality classes|.
        return abs(D*q**(8*d-r) - D - (L-2)*sum(a[i]*b[i] for i in (1,2,3))-a[4]*b[4])
    freq=Counter()
    V=[0]*(N*N)
    for i,(a,v,_,ca) in enumerate(lab):
        A=4*sum(v)
        if len(v)>3: continue
        for j,(b,w,_,cb) in enumerate(lab):
            m=len(v)+len(w)
            if m>3 or (d==1 and m==3 and not (w and v)): continue
            x=a+b*625
            r=R[x]
            if not m:
                V[i*N+j]=centered(ca,cb,r)
                continue
            B=4*625*sum(w)
            z=x+A+B
            rr=R[z]
            # Fix every other raw site. If this site's conditional law is
            # uniform on a whole flag subspace, the residual integrates to 0.
            for u in v+tuple(625*k for k in w):
                dim=rr-R[z-4*u]
                if (dim==2*d or (dim==0 and R[x+4*u]==r)
                    or (dim==d and any(R[x+l*u]==r for l in (1,2,3)))):
                    break
            else:
                # Cauchy-Schwarz on the two fiber sizes. Include Q**m since
                # W for each raw coordinate contains an extra Q**2.
                e=16*d+2*d*m-R[x+A]-R[x+B]
                assert e>=0
                V[i*N+j]=D*16**e
                freq[m]+=1
    # Absolute values of the inclusion-exclusion coefficients, on all 8 axes.
    for h in range(8):
        k=6**h
        for t in range(0,N*N,6*k):
            for j in range(t,t+k):
                b,c,e,f=V[j+k],V[j+2*k],V[j+3*k],V[j+4*k]
                V[j]+=b+c+e+2*f
                V[j+k]+=f
                V[j+2*k]+=f
                V[j+3*k]+=f
    print('  retained mixed entries before basis change:', sorted(freq.items()))
    return V,W,I,N

def verify_sector(V,W,I,N,s,t,c):
    # Schur test for B_ij = V_ij/sqrt(W_i W_j). Powers find witnesses only.
    # Positive test vectors are of the form sqrt(W_i)*u_i.
    left,right=I[s],I[t]
    rows=[[] for i in left]
    cols=[[] for j in right]
    for ii,i in enumerate(left):
        for jj,j in enumerate(right):
            v=V[i*N+j]
            if v:
                rows[ii].append((jj,v))
                cols[jj].append((ii,v))
    def apply(A,b):
        return [sum(v*b[k] for k,v in a) for a in A]
    def lift(X,Y):
        b=[x//W[i] for x,i in zip(X,Y)]
        u=max(b)
        return [1+(x<<576)//max(u,1) for x in b]
    Z=1<<576
    b=[Z]*len(right)
    for r in range(24):
        u=apply(rows,b)
        # a strictly dominates diag(1/W_left) V b. No rounded quantity is
        # used as a lower bound for the right-hand side of this test.
        a=[1+x//W[i] for x,i in zip(u,left)]
        v=apply(cols,a)
        if all(x*c.denominator**2 < W[i]*y*c.numerator**2 for x,i,y in zip(v,right,b)):
            print(f'  sector {s},{t} < {c} (step {r})')
            return
        b=lift(v,right)
    raise ArithmeticError((s,t,c))

def certify(d,R,alpha,target):
    V,W,I,N=majorant(ranklist(R,d),d)
    caps=['0.00013','0.00001','0.05','1','0.005','0.15'] if d==1 else ['4e-19','1e-22','3e-9','2.1e-4','1e-13','1e-8']
    C=[[F(1) for _ in range(5)] for _ in range(5)]
    for (s,t),c in zip([(0,0),(0,1),(0,2),(0,3),(1,1),(1,2)],map(F,caps)):
        if c<1:
            verify_sector(V,W,I,N,s,t,c)
            if s!=t: verify_sector(V,W,I,N,t,s,c)
        C[s][t]=C[t][s]=c
    # Positive supervector for the symmetric 5 by 5 comparison matrix.
    x=[1]*5
    M=[[C[s][t]*alpha**(s+t) for t in range(5)] for s in range(5)]
    for k in range(250):
        y=[sum(a*b for a,b in zip(row,x)) for row in M]
        if all(a<target*b for a,b in zip(y,x)):
            print('  block <',target,'Schur step',k)
            return
        x=[a+target*b for a,b in zip(y,x)]
    raise ArithmeticError('block failed')

def elementary():
    # Positive definiteness of b I - [[p,a],[a,a^2]] at both levels.
    a=F(19,256)
    for d,b in [(1,F('0.1034')),(4,F('0.109'))]:
        p=F(12,256**d-1)
        assert b>p and (b-p)*(b-a*a)>a*a
        a=b
    assert 2**255 * a**80 < 1
    print('PASS: elementary bound at 320 rounds')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    elementary()
    R=make_matrix()
    for d,a,b in [(1,F(19,256),F('0.00058')),(4,F('0.00058'),F('1.4e-13'))]:
        print('d =',d)
        certify(d,R,a,b)
    assert 2**256 * b**6 < 1
    print('PASS: 24 rounds, TV < 2^(-129)')
