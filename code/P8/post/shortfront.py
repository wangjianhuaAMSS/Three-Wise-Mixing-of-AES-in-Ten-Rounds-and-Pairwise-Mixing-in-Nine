"""Forward projection on a shortened layout by character orthogonality."""
from shortback import *
from four_sample import tilt
scl=1<<31
def convert(n):
    assert n>=0
    return tuple((n>>i)&1 for i in range(4))
@lru_cache(None)
def axis(l,t,h,j,m,w):
    if j<=1:
        v=read_table(0)[l,t,h,j,m]
        if w<0:return v
        return min(root(k,4)*v,read_table(0)[2,t,h,j,m])
    return source_multi(l,t,h,j,m,w)

@lru_cache(None)
def terms(l,t,mix,J):
    # bit 0..3 = zeros at the first frequency, bit 4..7 at the second
    if J&mix!=mix:return ()
    v=[]
    for s,u in product(range(1,16),repeat=2):
        if (s|u)&J!=J or ((s^u)&(15-J)):continue
        h=(s&u&(15-J)).bit_count()
        m=(s&u&J).bit_count()
        j=J.bit_count()
        w=[(s&u)>>a&1 for a in range(4) if mix>>a&1] or [-1]
        X=min(axis(l,t,h,j,m,t0) for t0 in w)*root(k**(len(w)-1),4)
        if j>=2 and not h:X=min(X,tilt(l,s,u,J,mix))
        v.append(((15-s)+16*(15-u),ceil(scl*X)))
    return tuple(v)
@lru_cache(None)
def canonical(row,mix):
    r=tuple(sorted(row))
    best=None
    for perm in permutations(range(4)):
        def conv(z):return sum(((z>>p)&1)<<i for i,p in enumerate(perm))
        k0=(conv(mix),tuple(sorted(conv(z) for z in r)))
        if best is None or k0<best[0]:best=k0,perm
    return best
def plans(l,ranks):
    out=Counter()
    p0=(1<<l)-1
    for masks in product(*(lane(l,p0,l-v) for v in ranks)):
        ms=tuple(t[0] for t in masks)
        mix=sum(1<<i for i,r in enumerate(ranks) if l==4 and r<=2 and ms[i]==15)
        row=tuple(sorted(sum(((m>>j)&1)<<i for i,m in enumerate(ms)) for j in range(l)))
        key,perm=canonical(row,mix)
        h=sum((m.bit_count()-r)*l-m.bit_count() for m,r in zip(ms,ranks) if m)
        h-=l*mix.bit_count()
        assert h>=0
        out[key,perm]+=ceil(W0*root(k**h,l))
    return out
def indices(l,perm):
    R=np.arange(l**4).reshape((l,)*4)
    return R.transpose(*(3-perm.index(3-i) for i in range(4))).ravel()

def start(l,keys,tmp):
    exe=Path(tmp)/'sums'
    subprocess.run(['clang++','-O3','-std=c++17',str(here/'shortsum.cpp'),'-o',str(exe)],check=True)
    v=[l,len(keys)]
    active={m for m,r in keys}
    for t,m,j in product(range(3),range(16),range(16)):
        z=terms(l,t,m,j) if m in active else ()
        v.extend([len(z),*sum((list(t) for t in z),[])])
    for m,r in keys:v.extend([m,*r])
    assert sys.byteorder=='little'
    buf=Path(tmp)/'sums.txt'
    buf.write_text(' '.join(map(str,v)))
    with buf.open() as f:return subprocess.Popen([str(exe)],stdin=f,stdout=subprocess.PIPE)

def summary(l,R):
    return sorted(set(tuple(sorted(r)) for r in R))
def batch(l,R,float_only=False):
    opts=defaultdict(list)
    for r in R:
        for (key,perm),mult in plans(l,r).items():opts[key].append((r,indices(l,perm),mult))
    print('shift masks',l,len(opts),sum(map(len,opts.values())),flush=True)
    d=l**4
    out={r:np.zeros((d,d),dtype=float if float_only else object) for r in R}
    with tempfile.TemporaryDirectory() as tmp:
        proc=start(l,opts,tmp)
        try:
            for key,rows in opts.items():
                buf=proc.stdout.read(3*d*d*16)
                X=np.frombuffer(buf,dtype='<u8').reshape(3,d,d,2)
                H=X[:,:,:,1].astype(float if float_only else object)*2**64+X[:,:,:,0].astype(float if float_only else object)
                A,D,U=H
                V=np.maximum(D,U)
                v=(111**2-3121)*U+(3121-375)*V+375*np.maximum(A,V)
                if float_only:v*=256/(scl**l*W0)
                for r,idx,m in rows:out[r]+=m*v[np.ix_(idx,idx)]
        finally:
            proc.stdout.close()
            assert proc.wait()==0
    for M in out.values():
        if not float_only:assert np.array_equal(M,M.T) and M.min()>=0
    return out

def expansion(l):
    return np.indices((l,)*4).reshape(4,-1)[::-1].T
def placement(l,r):return order(r)*prod(comb(l,s) for s in r)
def pick(l):
    if l==3:return [r for r in bounds(l) if sum(r)>=9 and min(r)>=1]
    return [r for r in bounds(l) if sum(r)>=10 and r[0]>=1 and r[1]>=2 and r[2]>=3]

