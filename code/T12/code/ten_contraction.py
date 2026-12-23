"""Six-round estimate used in the exceptional contribution."""
from fractions import Fraction as F
import numpy as np
import fourth as f
import density as d
import ten_pair as p
import certificate as c
from density import N,M,Q,A,B,T0,PT,sqrt

def check_beta():
    # d.byte_checks and f.atom_checks check the byte Fourier inputs.
    beta=F('.024')
    m2=F(520,65536)
    assert F(1,64)+F(63,64)*m2<beta
    assert F(1,64)*(m2-F(1,256))*256*m2<beta**2
    S=[x^p.rot(x,1)^p.rot(x,2)^p.rot(x,3)^p.rot(x,4)^99 for x in c.inv]
    C=np.array(p.ddt(S),dtype=np.int64)
    # Entries and partial Walsh sums have magnitude at most 65536.
    high=0
    for z in (1,2,3):
        L=C@C[list(c.mt[z])]
        assert L.min()>=0 and (L.sum(axis=1)==65536).all()
        for i in range(8):
            X=L.reshape(256,-1,2,1<<i)
            a,b=X[:,:,0].copy(),X[:,:,1].copy()
            X[:,:,0],X[:,:,1]=a+b,a-b
        high=max(high,int(abs(L[1:,1:]).max()))
    assert high==1344 and high<beta*65536
    print('PASS word nonzero single-difference Walsh cap',beta,'one path',high,'/65536')
    return beta

def combine():
    c8=d.byte_checks()
    beta=check_beta()
    weights,dense=d.profiles()
    table=d.s.conditioned(A,B,T0,PT)
    body,rare=d.triple_main(weights,dense,c8,beta)
    exc=d.exceptional(table,weights)
    main=sqrt(F(M,4))*(body+exc)
    six=main+(1+F(3*(N-2),N-4))*rare
    print('six main, rare mass, six residual',*(float(x) for x in (main,rare,six)))
    assert six<F('.00009342') and rare<F('1.641e-25')
