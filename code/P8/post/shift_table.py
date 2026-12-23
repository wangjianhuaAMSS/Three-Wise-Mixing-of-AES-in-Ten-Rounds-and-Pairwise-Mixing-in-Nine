"""Gram moments for zero or one translated coordinate, in both orientations."""
from events import *
import json
def two_columns(R):
    C,L=at(0,0)
    assert (C%32==0).all()
    T=C//32
    cols=[T[mt[inv[a],1:]-1].astype(float) for a in (1,2,3)]
    # ceil above 2^36 after cutting off low insignificant bits
    cut=max(0,int(R.max()).bit_length()-35)
    U=((R+(1<<cut)-1)>>cut).astype(float)
    assert 2**36*128**2<2**53 and U.max()<2**36
    diag=rest=allval=0
    for A in cols:
        G=A.T@U
        for E in cols:
            Y=G@E
            z=int(Y.max())<<cut
            allval=max(z,allval)
            if A is E:
                diag=max(diag,int(Y.diagonal().max())<<cut)
                np.fill_diagonal(Y,0)
                rest=max(rest,int(Y.max())<<cut)
    return diag,rest,allval

def stats(i,j,f,g,z,m,K):
    h=z.bit_count()
    for p in [3,4]:
        R=K[p]
        if f:
            assert g==m and int(R.max())*k<2**63
            row=max(int(R.sum(0).max()),int(R.sum(1).max()))
            yield f,i,j,g,m,z,p,row,0,0,0
        else:
            a,d,u=two_columns(R)
            yield f,i,j,g,m,z,p,a,d,u,int(R.max())
    if not f and g:
        V=K[2]
        assert int(V.max())**2<2**62
        a,d,u=two_columns(V**2)
        yield f,i,j,g,m,z,2,a,d,u,int(V.max())**2

def make(f):
    C,M=at(f,f)
    X=np.vstack((np.zeros((1,k),dtype='int64'),C))-16
    G=X.T@X//1024
    assert np.array_equal(G*1024,X.T@X) and abs(G).max()==66
    Y=X.astype(float)
    D=C.astype(float)
    idx=mt[M,1:]-1
    assert abs(Y).max()==48 and 66**4*B**2<2**53
    # g=0 no translation, g=1 nonzero; m=1 both words see it
    for i in range(4):
        for j in range(4):
            other=[np.ones_like(G)]
            for ix in idx[1:]:
                U=G[np.ix_(ix[i],ix[j])]
                other+=[r*U for r in other]
            if i<=j:
                allm=other+[a*G[np.ix_(idx[0,i],idx[0,j])] for a in other]
                for z,R in enumerate(allm):
                    if not z:continue
                    Z=D.T@R@D
                    h=z.bit_count()
                    scale=1<<(6*h+24-18)
                    T=(abs(Z.astype(np.int64))+scale-1)//scale+1
                    assert abs(F(2*(-1)**h,Q)+F(k**h,Q**2))<F(1,2**18)
                    assert int(T.max())**4*k<2**63
                    mask=(z>>3)+2*(z%8)
                    yield from stats(i,j,f,0,mask,0,{p:T**p for p in (3,4)})
            for m in ([1] if f else [0,1]):
                if m and i>j:continue
                v0=int(not m)
                L=[{} for _ in other]
                for z in range(v0,8):
                    L[z]={p:np.zeros_like(G) for p in (2,3,4)}
                for start in range(1,256,16):
                    W0=W[start:start+16,:].astype(float)
                    if m:
                        J=(Y[:,idx[0,i]].T*W0[:,None,:])@Y[:,idx[0,j]]
                        assert 48**2*256<2**53 and np.array_equal(J,(J/64).astype(np.int64)*64)
                        J=J/64
                        assert abs(J).max()<=256
                    else:
                        J=(W0@Y[:,idx[0,i]])[:,:,None]/4
                        assert abs(J).max()<=128 and np.array_equal(J,J.astype(np.int64))
                    assert 256*66**3*B**2<2**53
                    for z in range(v0,8):
                        Z=D.T@(J*other[z])@D
                        h=z.bit_count()
                        scale=1<<(6*h+34-18)
                        R=((abs(Z.astype(np.int64))+scale-1)//scale)+1
                        assert (2*F(9,8)**m/Q+F(k**(h+m),Q**2))<F(1,2**18)
                        assert int(R.max())**4*k<2**63
                        for p in (2,3,4):L[z][p]+=(R**p).sum(0)
                for z in range(v0,8):yield from stats(i,j,f,1,z,m,L[z])
            print('one-axis Gram',f,i,j,flush=True)
def run_one(f,build=False):
    data=here/f'shift_{f}.txt'
    if build or '--full' in sys.argv:
        v=''.join(' '.join(map(str,r))+'\n' for r in make(f))
        if build:data.write_text(v)
        else:assert data.read_text()==v
    return [tuple(map(int,row.split())) for row in data.read_text().splitlines()]

def check_rows(A,f):
    assert [r[:7] for r in A]==[(f,i,j,g,m,z,p)
        for i,j in product(range(4),repeat=2)
        for g,m in [(0,0),(1,0),(1,1)]
        if (not f or not g or m) and ((g and not m) or i<=j)
        for z in (list(range(2,16,2))+list(range(1,16,2)) if not g else range(int(not m),8))
        for p in ([3,4,2] if g and not f else [3,4])]
    assert all(len(r)==11 and min(r)>=0 and r[7]>0 for r in A)
if __name__=='__main__':
    for f in (1,0):
        A=run_one(f,'--build' in sys.argv)
        check_rows(A,f)
        print('exact-support Gram moments',f,len(A))

