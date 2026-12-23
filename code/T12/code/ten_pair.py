"""Byte arithmetic used in the column estimates."""
def had(x):
    v=list(x)
    b=1
    while b<len(v):
        for h in range(0,len(v),2*b):
            for k in range(h,h+b):
                v[k],v[k+b]=v[k]+v[k+b],v[k]-v[k+b]
        b*=2
    return v

def rot(a,n):return (a<<n&255)|(a>>(8-n))
def ddt(S):
    C=[[0]*256 for _ in range(256)]
    for a in range(256):
        for x in range(256):C[a][S[x]^S[x^a]]+=1
    return C
