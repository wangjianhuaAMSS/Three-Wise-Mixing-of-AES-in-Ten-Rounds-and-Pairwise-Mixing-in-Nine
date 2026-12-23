"""Character Gram bounds for the dual adjoint on weight-one labels."""
from events import *
from itertools import combinations_with_replacement
sig=F(q,Q)
D=F('.1283')
@lru_cache(None)
def table():
    C,M=at(1,1)
    assert np.array_equal(M[:,0],[2,3,1,1])
    assert all(np.array_equal(np.roll(M,j,0),np.roll(M,-j,1)) for j in range(4))
    for j in range(1,4):
        assert len(set(int(mt[M[i,0],inv[M[i,j]]]) for i in range(4)))==4
    z=C[:,0][mt[1:,1:]-1]
    where={tuple(r):i+1 for i,r in enumerate(z)}
    ix=np.array([where[tuple(r)] for r in C.T])
    assert sorted(ix)==list(range(1,256)) and np.array_equal(z[ix-1],C.T)
    R=mt[np.array(inv)[ix,None],ix[None,:]]-1
    assert 0<=R.min()<=R.max()<k
    G=C.T@C//1024
    assert (G*1024==C.T@C).all() and G.max()==130
    return C,M,z,ix,R,G

def inputs(name):
    C,M,z,ix,R,G=table()
    if name=='one':
        shift=mt[M,1:]-1
        args=[C]+[C[:,x] for x in shift[0]]
        for i,j in combinations_with_replacement(range(4),2):
            args.append(np.prod([G[np.ix_(row[i],row[j])] for row in shift[1:]],axis=0))
    else:args=[C,mt[1:4,1:]-1,R,z]
    return ' '.join(map(str,np.concatenate([x.ravel() for x in args])))

def generate(update=False):
    for name in ('four','mix','rect','one'):
        r=run('back_'+name,inputs(name))
        file=here/f'back_{name}.txt'
        if update: file.write_text(r)
        assert r==file.read_text()
        print('checked',file.stem,flush=True)

def read(name):
    return [list(map(int,x.split())) for x in (here/f'back_{name}.txt').read_text().splitlines()]
@lru_cache(None)
def one():
    t,=read('one')
    assert len(t)==8
    return tuple(F(x,2**p) for x,p in zip(t,[104,104,78,62,80,78,18,52]))
def fourth():
    r=read('four')
    assert len(r)==k and all(len(v)==2 for v in r)
    values=[F(x-4*sig*y,2**60)+6*sig*sig*(sig+D)-3*sig**3 for x,y in r]
    return max(values)


def low_pair():
    a=read('two')
    assert len(a)==4 and all(len(i)==6 for i in a)
    return F(5,8)*fourth()+sum(F(v*t[4],6*k*2**64) for v,t in zip((1,2,2,1),a))
def two(full=False):
    C,M,z,ix,R,G=table()
    t=here/'back_two.txt'
    if full:
        rows=[C]+[C[:,mt[s,1:]-1] for pair in [(1,1,2,3),(1,2,1,3),(1,3,1,2),(2,3,1,1)] for s in pair]
        buf=' '.join(map(str,np.concatenate([x.ravel() for x in rows])))
        with tempfile.TemporaryDirectory() as tmp:
            exe=Path(tmp)/'enum'
            lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
            subprocess.run(['clang++','-O3','-std=c++17',str(here/'back_two.cpp'),*lib,'-o',str(exe)],check=True)
            result=subprocess.run([str(exe)],input=buf,capture_output=True,check=True,text=True).stdout
        assert result==t.read_text()
    a=read('two')
    assert [r[0] for r in a]==list(range(4))
    z=F(max(x for i,x,y,*_ in a),2**56)
    return z+F(511,65536)*sig**4,F(max(y for i,x,y,*_ in a),2**20)


@lru_cache(None)
def peaks():
    C,M,z,ix,R,G=table()
    p=F(65,64);rho=F(520,65536);nu=rho-F(1,k)
    beta=F(81,64)
    Y=W[1:,1:]@C
    assert (Y%16==0).all()
    Y=Y//16
    assert np.abs(Y).max()<=32
    A=F(int(np.abs(Y@C).max()),256*B)
    H=F(int(((Y**2)@C).max()),65536*B)
    E=F(int(((Y**2)@(C**2)).max()),65536*B**2)
    u=(C@C)
    m=F(int(u.max()),65536)
    a0=max(m-sig,sig-F(int(u.min()),65536))
    s0=F(int(((C**2)@(C**2)).max()),2**32)
    m2=F(int((u**2).sum(0).max()),2**40)
    perm=np.argsort(ix)[mt[np.array(inv[1:]),ix[:,None]].T-1]
    for i,h in enumerate(perm):
        assert np.array_equal(C[:,h],C[mt[inv[i+1],1:]-1,:])
    J=C.T@(C*W[1:,1,None])
    assert (J%64==0).all()
    J=J//64
    D0=J-4*(Y[0,:,None]+Y[0])
    assert np.abs(J).max()==440 and np.abs(D0).max()==251
    Jmax=F(440,1024)
    bound=[0]*4
    assert 440**4*B**2<2**63 and 440**4<2**48
    for j,T in enumerate([D0**2,J**2,abs(J)**3,J**4]):
        lo,hi=[x.astype(float) for x in (T%2**24,T//2**24)]
        for order in perm:
            V=C[np.argsort(order)].astype(float)
            u=V.T@(lo@V);v=V.T@(hi@V)
            x=u.astype(np.int64);y=v.astype(np.int64)
            assert (u==x).all() and (v==y).all()
            bound[j]=max(bound[j],int((x+(y<<24)).max()))
    e,g,h,l=[F(x,2**(24+10*r)) for x,r in zip(bound,[2,2,3,4])]
    ratios={1}
    for i,j in product(range(4),repeat=2):
        for a,b0 in product(range(4),repeat=2):
            if a!=b0:ratios.add(mt[mt[M[a,j],inv[M[a,i]]],mt[M[b0,i],inv[M[b0,j]]]])
    assert len(ratios)==17
    T=F(0)
    for t in ratios:
        U=J[perm,perm[:,mt[t,1:]-1]]
        T=max(T,F(int((U**2@C**2).max()),2**44))
    X=beta*up(E*nu)+(H+A)/k
    L2=e+2*A**2+4*X+2*(sig-1)*H+sig**2/q+(p*p-1)*g+3*p*p*T
    L3=p*(h+Jmax*T)+sig*H/4+sig**2/q
    L4=l+sig*H/32+sig**2/q
    theta=2*a0*m/8+beta*s0+(p*p-1)*Jmax*m*m+3*p*p*Jmax*s0
    single=2*a0*up(F(256,k)*A*A+beta*E)+beta*up(s0*rho*2*p)+(p*p-1)*Jmax*m*up(m2)+3*p*p*up(s0*2*p*T)+sig*sig/256**3
    return L2,L3,L4,theta,single**2


@lru_cache(None)
def same():
    C,M,z,ix,R,G=table()
    T=[G[np.ix_(mt[m,1:]-1,mt[m,1:]-1)] for m in M[:,0]]
    assert 6*130**4*B**2*k<2**63
    A={h:sum(C.T@np.prod(group,axis=0)@C for group in combinations(T,h)) for h in [2,3,4]}
    L=F(int(A[4].min()),2**48)-sig
    assert L>F('.060827')
    rows=read('rect')+read('mix')
    assert len(rows)==3*k
    out=[]
    c=sig*sig*(1-F(1,256**3))
    for h in (2,3,4):
        m=comb(4,h)
        tau=F(h,k+h)*c*c
        z0=L*L+F(h,k)*(c-L)**2
        assert L>F(h,k+h)*c and tau<sig**4*(1-F(k**h,256**h))
        rest=[]
        for x,(u,v,w) in enumerate(rows[(h-2)*k:(h-1)*k]):
            fg=F(u,6*2**60 if h==4 else 12*2**68)
            tg=F(v+w,3*2**52 if h==4 else 6*2**60)
            sg=F(int(k*A[h][x,x]+np.trace(A[h])+2*A[h][x].sum()),2**(24+6*h))
            sg+=m*F(int(2*A[4][x].sum()),2**48)
            rest.append(fg-2*sig*tg+sig*sig*sg+m*k*(sig**4-4*sig**3))
        assert min(rest)>m*k*z0
        out.append((4*max(rest)-m*k*(3*tau+z0),max(rest)/m))
    return out
@lru_cache(None)
def support(l,h):
    # Normalized average over all choices of h active coordinate axes.
    assert l in (3,4) and 1<=h<=4
    u=[x[0] for x in same()]
    a,b0,c=[x**(l-2) for x in peaks()[:3]]
    x=one()[5] if l==3 else one()[0]-F('.004120')
    base=F('.06646') if l==3 else F('.004136')
    y=[a*F(comb(2,h-2)) if h>=2 else F(0),b0*F(comb(1,h-3)) if h>=3 else F(0),c if h==4 else F(0)]
    d,e,f=y
    assert min(d-2*e+f,e-f,f)>=0
    return base+h*x+((d-2*e+f)*u[0]+(e-f)*u[1]+f*u[2])/comb(4,h)
def check(full=False):
    if full:generate()
    C,M,z,ix,R,G=table()
    assert k*64**4<2**32 and 2**28*24*B<2**45 and 2**45*64**3<2**64
    assert 2**24*B*2**18<2**64 and 64**2*4096<=2**24
    assert 6*k**4*2**28*24*B*64**3<2**128 and 3*k**3*2**32*6*B*64**2<2**128
    t=2**19;g=130**2*8
    top=1+(max(6*t*t*g*g,4*t**3*g)>>40)
    assert 2*top*24*64*4096<2**64 and 2*top*24*k**4*64*4096*64**2<2**128
    m=2**24;p=130*2**14
    u=max(6*m*m*p*p,4*m**3*p)>>56
    assert 2*u*6*4096<2**64 and 2*u*6*4096*64**2*k**3<2**128
    assert (sig*sig-1)*2**52<2**22
    # Zero-frequency floor, in every row.
    r=[]
    for j in range(4):
        H=np.ones_like(G)
        for t in M:
            H*=G[np.ix_(mt[t[0],1:]-1,mt[t[j],1:]-1)]
        S=C.T@H@C
        Z=(S-2**48-65537)//2**32
        assert int(S.min())*Q>=q*2**48 and 0<Z.min() and Z.max()<9000 and 1020*9000**4<2**63
        r.append((Z**4).sum(1))
    assert F(int(sum(r).min()),2**64)>F('.004120')
    assert one()[6]<F('.273') and one()[7]<F('.01971')
    assert two(full)[0]<F('.0433') and two()[1]<F('4.91') and fourth()<F('.11402')
    assert low_pair()<F('.075162')
    print('conditional absolute third moment squared',float(low_pair()))
    print('individual 1, 2, 3 moments',*map(float,(*one()[6:],*two(),fourth())))
    print('Gram peaks and mixed restrictions',*map(float,peaks()))
    for l in (3,4):
        print('support',l,*[float(support(l,h)) for h in range(1,5)])
        assert support(l,4)<F('.362206' if l==3 else '.006801')
    print('Dual adjoint, all three- and four-word line bounds on D1 verified.')
if __name__=='__main__':check('--full' in sys.argv)

