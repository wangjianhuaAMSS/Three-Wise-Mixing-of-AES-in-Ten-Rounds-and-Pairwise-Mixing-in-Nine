"""PSD comparison on the weight-two part of the adjoint tensor."""
from triples import *
pairs=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)]
S=2**28
a2=a*a
p0=(1-a2)/k
def core():
    mult=np.zeros(16,dtype=np.float64)
    for z in range(2):
        for j in range(5-z):
            w=S*q*(p0+a2)**j*p0**(4-z-j)
            mult[z*5+j]=w.numerator//w.denominator
    assert int(mult.max())*B<2**53
    return mult

def projected(P,L,s,t):
    # Here P is the 255 by 255 table, column=source.
    lookup=core()
    labels=np.arange(1,256)
    I=mt[np.array(inv[1:]),1:]-1
    U=[mt[d[s[0]],1:]^d[s[1]] for d in L]
    V=[(mt[d[t[0]],1:,None]^mt[d[t[1]],None,1:]).reshape(-1) for d in L]
    T=np.empty((k,k*k),dtype=np.float64)
    for i in range(k):
        # local costs coded by matched, double zero, or forbidden
        r=np.zeros(k*k,dtype=np.uint8)
        for x,y in zip(U,V):
            r+=np.where(y==0,5 if not x[i] else 16,16 if not x[i] else (x[i]==y)).astype(np.uint8)
        T[i]=lookup[np.minimum(r,15)]
    G=P.astype(np.float64)
    w=P[mt[1:,1:]-1,0].astype(np.float64)
    A=np.floor((w@T)/B).reshape(k,k,k)
    for i in range(k):
        A[i]=A[i][np.ix_(I[i],I[i])]
    R=np.floor((G.T@A.reshape(k,k*k))/B).reshape(k,k,k)
    del T,A
    V=np.floor((G.T@R)/B)
    Z=np.floor((V@G)/B).astype(np.int64)
    # Floor before and after each of four probability averages.
    raw=abs(Z-S)+6
    Y=(raw+1023)//1024
    assert Y.max()<=4000 and k*k*4000**4<2**64
    Y=Y.astype(np.uint64)
    return [int((Y**p).sum((1,2),dtype=np.uint64).max()) for p in (2,3,4)]

def allrows(f):
    P,L=at(f,1)
    rescale(P)
    table=[]
    for s in (0,4):
        for t in range(6):
            table.append([f,s,t]+projected(P,L,pairs[s],pairs[t]))
    return table

def save(rows):return ''.join(' '.join(map(str,row))+'\n' for row in rows)
if __name__=='__main__':
    for f in (0,1):
        print(save(allrows(f)),end='',flush=True)
