"""Support-pair Gram rows by frequency weight. Rational reduction."""
from cosets import *
def rows(p,h,centered):
    ids=sg if centered else range(7)
    A=np.fromfile(p,dtype=np.uint64).reshape(len(ids),2,k,k,4)
    assert A.min()>0 and A[:,:,:,:,3].max()<=4000
    for i,S in zip(ids,A):
        for d in (2,3,4):
            L=S[:,:,:,d-2]
            assert int(L.max())<=4000**d*N0<2**64
            assert int(L[0].astype(object).sum())==int(L[1].astype(object).sum())
        if i in sg:
            assert np.array_equal(S[0],S[1])
            if not centered:
                diag=frequencies()[h-1][sg.index(i)]
                assert np.all(S[0,:,:,3]*(2**(32-bits[h]))>=diag)
    return A
def dump(data):
    z,v,w,h,L=data
    return [z,str(v),str(w),h,[[int(x),str(y)] for x,y in L.items()]]
def load(z,v,w,h,L):
    assert 0<int(z)<=N0*h and F(v)>=F(w)>=0
    return int(z),F(v),F(w),int(h),{int(x):F(y) for x,y in L}
def compress(A,h,kind):
    out={}
    for i in (2,3,4):
        L=[x.astype(object) for x in A[:,:,:,:,i-2].reshape(-1,k,k)]
        out[kind+str(h)+str(i)]=dump(pw.stats(L))
    return out
def extract(folder,h,tag):
    path=Path(folder)/f'{tag}{h}.bin'
    X=rows(path,h,tag=='c')
    if tag=='c':return compress(X,h,'c')
    y=compress(X[dg],h,'b')
    y.update(compress(X[sg],h,'a'))
    return y
def generate():
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'graded'
        lib=['-framework','Accelerate'] if sys.platform=='darwin' else ['-lblas']
        if '--portable' in sys.argv:lib=['-DPORTABLE']
        subprocess.run(['clang++','-std=c++17','-O3','-Werror=absolute-value',str(here/'graded.cpp'),*lib,'-o',str(exe)],check=True)
        out={}
        for h in [4,3,2,1]:
            for tag in ['f','c']:
                dst=Path(tmp)/f'{tag}{h}.bin'
                with dst.open('wb') as f:
                    subprocess.run([str(exe),str(h if tag=='f' else -h)],stdout=f,check=True)
                out.update(extract(tmp,h,tag))
                print('verified block',tag,h,flush=True)
        assert out==read()
@lru_cache(None)
def read():
    data=json.loads((here/'gradstats.json').read_text())
    assert sorted(data)==[f'{m}{h}{i}' for m in 'abc' for h in range(1,5) for i in (2,3,4)]
    return data
@lru_cache(None)
def info(m,h,i):
    return load(*read()[f'{m}{h}{i}'])
def value(n,m,h,i):
    return pw.weight(n,info(m,h,i))/2**(i*bits[h])
def hs(h):
    return up(F(info('c',h,2)[0],2**(2*bits[h])))
if __name__=='__main__':
    check_grid()
    if '--full' in sys.argv:
        sys.argv.remove('--full')
        generate()
    for h in range(1,5):
        print(h,'centered HS',float(hs(h)))
        for n in [3,4]:
            for i in (2,3,4):
                print(n,i,*map(float,[value(n,m,h,i) for m in 'abc']))
    print('PASS moment rows for the two weight classes and all two-byte changes of support')

