"""Exact AES byte checks for the two mixed orientations of sharp_slice.cap.
Use the independent field and S-box constructor, not the historical byte tables.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'prefix'))
from local import C, M, N, mul, np

if not __debug__:raise RuntimeError('requires assertions')
trace=np.zeros(256,dtype=np.int64)
z=np.arange(256)
for _ in range(8):
    trace^=z
    z=mul[z,z]
W=1-2*trace[mul]
assert set(trace)=={0,1} and np.array_equal(W@W,256*np.eye(256,dtype=np.int64))
scale=4096
for label,table,mix in [('ordinary',C.T*256,N),('dual',W@C.T@W,M.T)]:
    assert 256*256*4<2**63 and np.all(table%16==0)
    D=table//16
    assert D.min()>=0 and D[0,0]==scale
    assert np.all(D.sum(0)==scale) and np.all(D.sum(1)==scale)
    P=D[1:,1:]
    assert P.max()<=64 and np.all((P**2).sum(0)==520*256)
    V=W[1:,1:]@P
    assert np.max(np.abs(V))<=scale//8
    G=V.T@V
    assert np.all(G.diagonal()*32==33*scale**2)
    assert np.max(np.abs(G-33*scale**2//32*np.eye(255,dtype=np.int64)))*64<=scale**2
    assert 255*scale**2<2**63 and np.all(G.sum(0)==scale**2)
    first=second=0
    assert (scale//8)**2*scale<2**63
    for c in set(mix.flat):
        A=V[:,mul[c,1:]-1]
        first=max(first,int(np.max(np.abs(A@P))))
        second=max(second,int(np.max((A**2)@P)))
    assert first*65536<=1456*scale**2 and second*65536<=350*scale**3
    print(label,'first * 65536 =',first*65536,'/',scale**2,'second * 65536 =',second*65536,'/',scale**3)
print('PASS both orientations, Gram diagonal and off-diagonal, every AES slope')
