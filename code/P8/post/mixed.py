"""Mixed word kernel q F (K-Pi) at each pair of byte weights."""
from events import *
from itertools import product,combinations
from fractions import Fraction as F
sigma=F(q,Q)
delta=F(65536,Q)
rb=F(520,65536)
def peaks():
    for f,r,P,L in data():
        V=W[1:,1:]@P//16
        assert np.all(V*16==W[1:,1:]@P) and abs(V).max()<=32
        assert all(int((abs(V)**p).sum(1).max())<=cap for p,cap in
                   [(2,67584),(3,1490944),(4,36077568),(6,25159532544)])
        # Nonzero changes of slope permute one of the two row sets.
        T=P.T if r else V
        assert set(map(tuple,T))==set(map(tuple,T[0][mt[1:,1:]-1]))
        assert int((abs(V)**3@P).max())<=8392*B
        assert int((V**2@(P**2)).max())<F('3.04')*B**2
        assert (P**2).sum(0).max()<=rb*B**2
    for s in range(1,5):
        z=F(36077568,65536)*(rb if s>1 else F(1,64))
        z+=sum(comb(4,j)*F(65536,8**(4-j))*rb*F(1,64)**(j-1) for j in range(1,s))
        assert z+delta<10
    h=F(67584,256)+up(F(36077568,256)*v4)
    s1=F(8392,256)
    s2=(F(1490944,256)+up(F(25159532544,256)*v4))/256+3*F('3.04')
    s3=(F(1490944,256)+up(F(25159532544,256*64)*v4))/256
    s3+=3*(h+1024*rb)/128+3*8192*F(1072,256**3)
    print('three masks',*map(float,(s1,s2,s3)))
    assert max(s1,s2,s3)+delta<36
def exact():
    paths=('mixed','mixedline','mixedone')
    blocks,small,one=[(here/(t+'.txt')).read_text() for t in paths]
    if '--full' in sys.argv:
        for k0,raw in zip(paths,[blocks,small,one]):
            assert run(k0,'')==raw
            print('recomputed',k0,flush=True)
    rows=blocks.splitlines()
    assert len(rows)==11
    covered=set()
    s=0
    for l in rows[:-1]:
        p=l.split()
        X,Y=tuple(map(int,p[1])),tuple(map(int,p[3]))
        def shift(A,c):return tuple(sorted((i+c)%4 for i in A))
        orbit={(shift(X,j),shift(Y,j)) for j in range(4)}
        assert len(orbit)==int(p[5]) and not (covered&orbit)
        covered|=orbit
        assert int(p[7])==k*k and max(abs(int(p[9])),abs(int(p[11])))<26*1024-1
        s+=int(p[13])*len(orbit)
    assert covered==set(product(combinations(range(4),2),repeat=2))
    assert s==74949293232578 and rows[-1]==f'full rows 255 total {s}'
    assert 2*256*257*4096<2**30 and k*k*1025**4<2**57
    assert [s for s in small.splitlines() if not s.startswith('mass ')]==[
        'column 1 fourth single 56238730741756 second 7949593766190',
        'column 1 total per position 14106965068985478 max 64160619782662 max128 7420032331594908 peak21 351',
        'row 1 column 2 per position 423513746405757 min -125312 max 340480']
    assert k**2*(4*k)*351**4<2**63 and k**2*2**48<2**64
    assert 128**2*1020*351**4<2**63
    assert 4*k*1500**4+6*k*k*400**4<2**54
    A=one.splitlines()
    assert len(A)==6
    assert [int(x.split()[1]) for x in A[::3]]==[355622571853743,30376359879042]
    assert [int(x.split()[3]) for x in A[2::3]]==[388600349341998,69826794127518]
    assert F(355622571853743,128**2*q)<F('5.06')
    assert F(30376359879042,128**2*q)<F('.432')
    assert F(4*388600349341998+2*69826794127518,q)<394500
    return True
if __name__=='__main__':
    peaks()
    assert exact()
    print('PASS mixed peaks and fourth powers at all pairs of weights')
