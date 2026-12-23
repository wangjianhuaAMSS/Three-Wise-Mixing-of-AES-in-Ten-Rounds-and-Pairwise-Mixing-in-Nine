"""Outside several sign events in a layout with two or more full lanes."""
from shortfront import *
import signback as sb
from byte import Q
scale=2**20
@lru_cache(None)
def no_shift():
    # On all participating supports, replace the ordinary product by its
    # difference from a uniform sign product. No constant part yet.
    A,L,M=sb.sign()[:3]
    C=at(0,0)[0]//32
    G=A.T@A//4
    R=A.T@L//4
    assert np.array_equal(G*4,A.T@A) and np.array_equal(R*4,A.T@L)
    assert np.max(abs(G))==66 and np.max(abs(R))==64
    I=mt[M,1:]-1
    T=C.astype(float)
    out=Counter()
    def uni(I,i,j,h):
        H=prod(R[np.ix_(u[i],u[j])] for u in I[:h])
        assert abs(H).max()<=64**h and 128*k*64**h<2**53
        X=(T.T@H.sum(1)).astype(np.int64)
        # floor of each of the two mixed expectations.
        return X*scale//(128*k*64**h)
    for h in (1,2,3,4):
        for mask in combinations(range(4),h):
            sl=I[list(mask)]
            assert 128**2*66**h<2**53 and 128**2*66**h*scale<2**63
            for i,j in combinations_with_replacement(range(4),2):
                Y=prod(G[np.ix_(u[i],u[j])] for u in sl)
                X=(T.T@Y@T).astype(np.int64)*scale//(128**2*64**h)
                for mark in range(1+int(h>=2)):
                    fix=F(mark*(i==j),k)+F(2*((-1)**h-mark),Q)+F(k**h,Q**2)
                    Z=X+int((fix*scale)//1)
                    if mark:Z=Z-uni(sl,i,j,h)[:,None]-uni(sl,j,i,h)[None,:]
                    Z=abs(Z)+4
                    assert Z.max()<2**15
                    if i==j:
                        out[mark,0,h]=max(out[mark,0,h],F(int(Z.diagonal().max()),scale))
                        np.fill_diagonal(Z,0)
                        out[mark,1,h]=max(out[mark,1,h],F(int(Z.max()),scale))
                    else:out[mark,2,h]=max(out[mark,2,h],F(int(Z.max()),scale))
    return out

@lru_cache(None)
def changed(t,h,j,m):
    assert h>=2
    if not j:return no_shift()[1,t,h]
    # Translation in the short lanes. All full lanes are common.
    old=axis(4,t,h,j,m,-1)
    if t==2:
        cross=(F(h,k)*e**(h-1)+e**h)*F(36,256)**j
        tt=F(0)
    else:
        cross=F(1,k)*e**m*F(1,8)**(j-m)+e**h*F(36,256)**j
        tt=F(0) if m else F(1,k*8**j)
    return old+root(k**j,4)*(2*cross+tt+F(2,Q)*F(9,8)**m)
@lru_cache(None)
def signs(d0,t,J):
    full=16-2**d0
    v=[]
    j=J.bit_count()
    for s,u in product(range(1,16),repeat=2):
        a,b0=(s&full)==full,(u&full)==full
        X=F(0)
        if (s|u)&J==J and not ((s^u)&(15-J)):
            h=(s&u&(15-J)).bit_count()
            m=(s&u&J).bit_count()
            assert a==b0
            X=changed(t,h,j,m) if a else (axis(4,t,h,j,m,-1) if j else no_shift()[0,t,h])
        # The original masks continue to index all weights.
        if not J and a and b0:X+=F(1,k*k)
        if (a and u==J) or (b0 and s==J):
            assert j
            X+=up(rho*p**j+e**j+F(3,Q))/k
        if X:v.append(((15-s)+16*(15-u),ceil(scl*X)))
    return v
def items():
    for d0 in range(3):
        for j in range(2**d0):
            for m in range(5):
                yield d0,j,m
@lru_cache(None)
def matrices():
    lst=list(items())
    v=[4,len(lst)]
    for t,d0,j in product(range(3),range(16),range(16)):
        z=()
        if d0<=2 and j%4<2**d0:
            if j==0:z=[((15-u)*17,ceil(scl*no_shift()[0,t,u.bit_count()])) for u in range(1,16)]
            else:z=terms(4,t,0,j) if j<4 else signs(d0,t,j-4) if j<8 else ()
        v.extend([len(z),*sum((list(pair) for pair in z),[])])
    for d0,j,m in lst:v.extend([d0]+[j+4]*m+[j]*(4-m))
    assert sys.byteorder=='little'
    out={}
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'signsum'
        subprocess.run(['clang++','-O3','-std=c++17',str(here/'shortsum.cpp'),'-o',str(exe)],check=True)
        buf=Path(tmp)/'records'
        buf.write_text(' '.join(map(str,v)))
        with buf.open() as f:
            proc=subprocess.Popen([str(exe)],stdin=f,stdout=subprocess.PIPE)
            try:
                for d0,j,m in lst:
                    X=np.frombuffer(proc.stdout.read(3*65536*16),dtype='<u8').reshape(3,256,256,2)
                    A,D,U=X[:,:,:,1].astype(object)*2**64+X[:,:,:,0].astype(object)
                    if not j:
                        # Equality of the two sampled values is common to all four words.
                        Y=np.maximum(A-D,0)
                        A,D=D+(130*Y+16383)//16384,D+(65*Y+16383)//16384
                    V=np.maximum(D,U)
                    t=(111**2-3121)*U+(3121-375)*V+375*np.maximum(A,V)
                    assert np.array_equal(t,t.T)
                    out[d0,m]=out.get((d0,m),0)+t
            finally:
                proc.stdout.close()
                assert proc.wait()==0
    return out
def betas(m,t):
    assert m in range(1,5) and t>=0
    def s(a):return 1/(1+t*a)
    L=[comb(m,j)*sum((-1)**i*comb(j,i)*s(m-j+i) for i in range(j+1)) for j in range(m+1)]
    assert min(L)>=0 and sum(L)==1
    for a in range(m+1):assert s(a)==sum(x*F(comb(m-a,j),comb(m,j)) for j,x in enumerate(L))
    return L
if __name__=='__main__':
    for idx,z in no_shift().items():print('mark',idx,float(z))
    M=matrices()
    for d0 in range(3):
        print('shape',sb.shape(d0),float(sb.relative(d0)),[float(F(int(M[d0,m][0,0])*256,scl**4)) for m in range(5)])
