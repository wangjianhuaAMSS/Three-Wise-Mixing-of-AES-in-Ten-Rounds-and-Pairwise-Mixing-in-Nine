"""Independent moments on the union of one or three lines."""
import gradstats as gs
from cosets import *
D=F(4,128**2)
rho=F(130,128**2)
e=F(1,64)
d=F(65,64)
plus=F(66,64)
E=C[1:,1:]//2
def fourth(x):return up(up(x))
def sizes(n):
    U,Z=weight(n)
    return U,F(2048*326 if n==3 else 6*4346*16),U/N0+Z

def rebuild():
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'test'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        if '--portable' in sys.argv:lib=['-DPORTABLE']
        subprocess.run(['clang++','-std=c++17','-O3',str(here/'intersect.cpp'),*lib,'-o',str(exe)],check=True)
        return digest(io.BytesIO(subprocess.check_output([exe])))
def digest(filename):
    raw=np.loadtxt(filename,dtype=np.int64).reshape(2,k,k,8)
    assert 0<raw.min()<=raw.max()<=N0*640**4<2**63
    assert 16*k<2**24
    for j in [1,2]:
        for x,y in [(0,0),(0,1),(42,37),(91,188),(232,1),(254,254)]:
            T=[]
            for row in M:
                I=mt[mt[row[0],inv[row[j]]],1:]-1
                v=E[:,x]*E[I,y]
                T.append((E*v[:,None]).T@E[I])
            assert np.max(sum(T))<640
            A=T+[sum(T)-x0 for x0 in T]
            assert np.array_equal([(z**4).sum() for z in A],raw[j-1,x,y])
    return [gs.dump(pw.stats([x.astype(object) for x in raw[:,:,:,j:j+4].transpose(0,3,1,2).reshape(-1,k,k)])) for j in (0,4)]
@lru_cache(None)
def lines(n,h):
    T=gs.load(*json.loads((here/'intersect.json').read_text())[h//2])
    assert h in (1,3)
    U,S,H=sizes(n)
    return fourth(min(pw.weight(n,T),T[3]*H)/(128**16*S*S))
@lru_cache(None)
def check():
    assert np.array_equal(E*2,C[1:,1:]) and set(E.ravel())=={0,1,2}
    H=np.ones((b,b),dtype=np.int64)
    H[1:,1:]=np.where(E==2,1,2*E-1)
    assert np.array_equal(H.T@H,b*np.eye(b,dtype=np.int64))
    iv=np.array(inv)
    for i in range(b):assert np.array_equal(H*H[:,i,None],H[:,iv[iv[i]^iv]])
    assert np.array_equal(M,[[[2,3,1,1][(j-i)%4] for j in range(4)] for i in range(4)])
    # Zero at i, compare values at j and t on the six two-byte planes.
    for i,j,t in pw.permutations(range(4),3):
        slopes=set()
        for r,s in combinations(range(4),2):
            c=mt[M[i,r],inv[M[i,s]]]
            x=M[j,r]^mt[c,M[j,s]];y=M[t,r]^mt[c,M[t,s]]
            assert x and y
            slopes.add(mt[x,inv[y]])
        assert len(slopes)==6
    for axis in (0,1):
        assert np.all((E**4).sum(axis)==142) and np.all((E**8).sum(axis)==382)
        assert ((E==2).sum(axis)==1).all()
    X=E**4-15*(E==2)
    assert np.array_equal(X.T@X,64*np.eye(k,dtype=np.int64)+63)
    G=E.T@E
    assert (G.diagonal()==130).all()
    assert np.all(abs(G[~np.eye(k,dtype=bool)]-64)<=1) and k*130**4<2**63
    P=F(int((G**4).sum(1).max())**2,128**16)
    A=Z=0
    for i in range(4):
        u=v=0
        for r,s in combinations(range(4),2):
            I=mt[mt[M[i,r],inv[M[i,s]]],1:]-1
            assert sorted(I.tolist())==list(range(k))
            X=E.T@E[I];Y=(E**2).T@(E[I]**2)
            assert X.max()<=130 and Y.max()<=520
            u+=int((X.astype(object)**8).sum())
            v+=int((Y.astype(object)**4).sum())
        A=max(u,A);Z=max(v,Z)
    import byte
    V=byte.W[:,1:]@E
    assert np.all(V[0]==128) and int(abs(V).max())<=128 and b*128**4<2**63
    match=F(int((V**4).sum(0).max()),128**4*b)
    return P,F(A,128**16),F(Z,128**16),match
@lru_cache(None)
def caps(n):
    U,S,H=sizes(n)
    P,A,Z,lam=check()
    p=min(rho,fourth(up(H*A)/S))
    t=up(up(H*Z)/S)
    f=fourth(up(H*F(6*382**2,128**16))/S)
    lp=fourth(H*P/S**2)
    # L4 norm of two prescribed, varying points on equal supports.
    v=F(2*23**2*142**2,k*k)+F(23**4,k)
    om=up((142**2*up(U)/N0+up(v*weight(n)[1]))/(128**8*S))
    ps=min(p,fourth(up(H*U*A)/S**2))
    pc=min(p*p,fourth(H*A/S**2))
    tc=min(t,fourth(H*Z/S**2))
    return p,t,f,lp,om,ps,pc,tc,lam,fourth(U/S**2)
if __name__=='__main__':
    if '--full' in sys.argv:assert rebuild()==json.loads((here/'intersect.json').read_text())
    for n in [3,4]:
        print(n,*map(float,(*caps(n),lines(n,1),lines(n,3))))
    print('PASS two-byte incidences and the six short-line slopes')
