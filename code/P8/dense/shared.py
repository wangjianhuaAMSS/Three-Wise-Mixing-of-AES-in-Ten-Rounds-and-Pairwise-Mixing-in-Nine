"""Single-source, two-mark estimates, n=1,2. Reuses local.py byte table."""
from check import *
from math import lcm

def n1():
    tokens=(here/'sharp_gram_third.txt').read_text().split()
    assert tokens=='third min 3138584439992 max 3152087334872 scale 2^41'.split()
    m3=F(int(tokens[2]),2**41)
    alpha,beta,z=F('1.47'),F('.4'),F('3.02')
    s=z/((2*z-alpha)*(z*z-alpha*z+beta))
    h=z*z-s*(z*z-alpha*z+beta)**2
    assert h>0 and s>0 and z>=alpha
    j=F('2.15')-2*alpha*m3+(alpha**2+2*beta)*F('1.1283')-2*alpha*beta+beta**2
    W=h*76800+s*q*j*F('9.514')**2*F('.00001925')
    print('n = 1, W2 upper',float(W))
    assert 0<W<734900
    return W

def n2():
    # Joint extrema across all four missing positions, for every two-byte input.
    r=F(520,256**2)
    x=r-1/F(k)
    y=F(1,k)-F(252,256**2)
    t1=3*a*a/k**2
    t2=sum(comb(3,j)*min(a**(2*j),x**j+(k-1)*y**j)/k**(3-j) for j in (2,3))
    c1=(1+v4)/256
    s1=4*a*a/k**3
    s2=6*a**4/k**2
    u0=q*(s1*c1+s2*r*r)
    uB=s2
    for j in (3,4):
        scale=F(comb(4,j),k**(4-j))
        u0+=q*scale*(r*r*x**j+j*c1*x*y**(j-1)+y**j)
        uB+=scale*x**j
    # Here A is the full support probability numerator at scale 256^2.
    # Remainder on full support including the constant term.
    c0=u0+F(q*k**4,Q**2)
    ca=-F(2*256**2,Q)
    caa=F(1,k**4)-s1/k-s2/k**2
    den=lcm(*[v.denominator for v in [c0,ca,caa,uB,t1,t2]])
    c0,ca,caa,uB,t1,t2=[int(v*den) for v in [c0,ca,caa,uB,t1,t2]]
    C0=table()
    maxima=[0,0,0]
    for i,j in combinations(range(4),2):
        R=J=B=0
        for row in U:
            X=C0[mt[inv[row[i]],1:]-1]
            Y=C0[mt[inv[row[j]],1:]-1]
            Z=X.T@Y
            assert Z.max()<=520
            R+=Z
            J+=Z*Z
            B+=(X**2).T@(Y**2)
        A=(256**2-R).astype(object)
        J=J.astype(object)
        B=B.astype(object)
        maxima[0]=max(maxima[0],int(J.max()))
        maxima[1]=max(maxima[1],int(((t1+t2)*k*B-t1*J).max()))
        maxima[2]=max(maxima[2],int((c0+ca*A+caa*A*A-uB*B).max()))
    m=F(q*maxima[0],4*k**6)
    l=F(maxima[1],k*den)
    v=F(maxima[2],den)
    print('mean square, three centered, four',*map(float,[m,l,v]))
    assert 0<m<F('1.984') and 0<l<F('.002466') and 0<v<F('.001790')
    W=(up(76800*max(1,m))+F('9.514')*up(q*l*F('.000262')+(up(q*v)+F(k*k,Q))**2*F('.00001925')))**2
    print('n = 2, W2 upper',float(W))
    assert 0<W<837100
    return W

if __name__=='__main__':
    if not __debug__:raise RuntimeError
    data=json.loads((here.parent/'prefix'/'target.json').read_text())
    for n,W in [(1,n1()),(2,n2())]:
        goal=F(data['1,'+str(n)][10])
        assert goal>0 and 6*q*W/Q**2<goal**2
        print('PASS single column n =',n,'four-round (2,4) target')
