"""All eight last single-column bounds. Run --full for exhaustive two-byte Gram sums."""
from one_high import *
import platform
# No calls to scripts outside this proof package are needed.
goals=[('5.975615369','.000115028'),('52.048281056','.011850198'),
       ('91.628919995','.162817097'),('260.792802623','13.775739841')]
orbits=[(0,0),(0,1),(0,2),(0,4),(0,5),(4,4),(4,5)]
masks=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)]
D=2**18

def geometry():
    def turn(u,h):
        return next(i for i,v in enumerate(masks) if set(v)=={(j+h)%4 for j in masks[u]})
    covered=set()
    for s,t in orbits:
        block={(turn(x,i),turn(y,i)) for x,y in [(s,t),(t,s)] for i in range(4)}
        assert not block&covered
        covered|=block
    assert covered==set(product(range(6),repeat=2))
    assert 2313**4*k*k<2**63
    a1=128*130**4+2*130**3*128**2
    assert a1*128**2<2**53
    assert (sig+F('.00882'))*2**52<2**53
    assert ceil(F('.00882')*D+F(2,2**34))<=2313

def reduce_rows(filename):
    A=np.loadtxt(filename,dtype=np.int64).reshape(7,2,k*k,4)
    rows=[]
    for (i,j),s in zip(orbits,A):
        assert s.min()>=0 and s[:,:,3].max()<=2313
        for r in [2,3,4]:
            g=s[:,:,r-2]
            assert g.max()<=2313**r*k*k
            for h,z in enumerate(g):
                w=z.astype(object)
                full=int(w.sum())
                v=int((w*w).sum())
                rows.append([i,j,r,h,full,v,int(z.max()),int(s[h,:,3].max())])
                if not h:a=full
                else:assert a==full
            if i==j:assert np.array_equal(g[0],g[1])
    return ''.join(' '.join(map(str,row))+'\n' for row in rows)

def generate():
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)
        compiler=['clang++','-std=c++17','-O3']
        flags=['-DACCELERATE_NEW_LAPACK','-framework','Accelerate'] if platform.system()=='Darwin' else ['-lblas']
        if '--portable' in sys.argv:flags=['-DPORTABLE']
        exe=path/'gram'
        subprocess.run(compiler+[str(base/'pair_gram.cpp')]+flags+['-o',str(exe)],check=True)
        out=path/'data.txt'
        with out.open('w') as f:subprocess.run([str(exe)],check=True,stdout=f)
        assert reduce_rows(out)==(base/'pair_gram.txt').read_text()
    print('PASS recomputed both sides of all seven two-byte orbits, including 21 direct checks.',flush=True)

def pairlengths():
    geometry()
    if '--full' in sys.argv:generate()
    data=[list(map(int,x.split())) for x in (base/'pair_gram.txt').read_text().splitlines()]
    assert [tuple(u[:4]) for u in data]==[(i,j,r,h) for i,j in orbits for r in (2,3,4) for h in (0,1)]
    result={}
    for r in (2,3,4):
        def bound(same):
            triples=[]
            for i,j,l,h,m,v,p,w in data:
                if r!=l or (i==j)!=same:continue
                assert 0<w<=2313 and 0<p<=k*k*w**r and 0<m<=k*k*p and m*m<=v*k*k
                triples.append([F(m,D**r),up(F(v*k*k-m*m,k*k*D**(2*r))),F(p,D**r)])
            return [max(z) for z in zip(*triples)]
        m,s,p=[a+5*b for a,b in zip(bound(True),bound(False))]
        print('Gram row statistics, degree',r,*map(float,[m,s,p]))
        for n,E,B in [(3,75305,F(2048**2*25352,k**4)),(4,F('.0000063')*q,6*F(16*4346,k**2)**2)]:
            result[n,r]=up(m*B+2*s*up(B*E)+p*E)
            print('D2 input n',n,'degree',r,'length',float(result[n,r]))
    return result

def verify():
    y=pairlengths()
    data=json.loads((base.parent/'prefix'/'target.json').read_text())
    totals={}
    for (n,r),(h,s) in entries().items():
        t=(h+y.get((n,r),F(0)))**2+s
        bnd=F(goals[n-1][r-3])
        factor=F(4,Q) if r==3 else F(1,q)
        goal=F(data['1,'+str(n)][r+9])
        print('n r',n,r,'square',float(t),'required',float(bnd))
        assert t<bnd and goal>0 and bnd*factor<=goal**2
        totals[n,r]=t
    print('PASS all eight single-column (3,4) and (4,4) targets.')
    return totals

if __name__=='__main__':verify()
