"""Positive Schur weights for the three to two rectangle."""
from quad import *
G=2**27
s=F(q,Q)
def gen():
    C=[ceil(2**38*z) for z in [F(1,16*k*k),2*a*a/k+d0*d0,e0*e0]]
    assert max(C)<2*10**7 and F(127,4)<=F(k*k*2**21,Q)<32
    assert 2*10**7*6*(409**2+8*134+134**2)+2**24<2**63
    assert (65**2*(134**2+24*134)+64*k**2+1)<2**31
    assert (s*s-1)*64*k**2<1
    assert 4*k**3*2**16*(134*4+8)**2<2**63
    return run('row32',' '.join(map(str,C)))
if __name__=='__main__' and '--generate' in sys.argv:
    (here/'row32.txt').write_text(gen())
@lru_cache(None)
def table():
    v=(here/'row32.txt').read_text()
    if '--full' in sys.argv:assert gen()==v
    vals=[tuple(map(int,row.split())) for row in v.splitlines()]
    z=vals[2:]
    assert tuple(map(sum,zip(*(w[1:] for w in z))))==(4*k**3,2*k**3,k**3)
    assert sum(h*(u+v-z) for h,u,v,z in z)==0
    assert F(4*k**3,q)*(s*s-1)*F(65536,2**27)<F(1,10**14)
    A=[F(w[0],64*q*G)+F(1,10**14) for w in vals[:2]]
    return A,z
if __name__=='__main__':
    h,z=table()
    print('rows',*map(float,h))
    print('PASS marginal and joint histograms for D3 to D2')

