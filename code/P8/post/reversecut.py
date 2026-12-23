"""Two independent column pairs and the transposed rank-one case."""
from lineblocks import *
from linesmall import pack,search
from math import isqrt
import endone, endcaps
import json
from pathlib import Path
def positive(p):
    # ||M.T diag(e_y^p) M|| on all rows (p=0) or D2+ (p>0)
    ys=list(range(int(p>0),4))
    H=table()
    D=front()[1]
    E=back()[1]
    def apply(w):
        v=[pack(w,[t[y].col for y in ys],d) for t,d in zip(H,D)]
        return [pack(v,[t[y].row for t in H],E[y])*E[y]**p for y in ys]
    return search(len(ys),apply)
def transposed():
    H=table()
    R,S=back()
    L=[list(row) for row in zip(*H)]
    # Reverse the roles of the two classes in the four-by-two Gram calculation.
    def part(a,b):
        x=sum(min(L[a][i].row*L[a][j].row*up(L[b][i].col4*L[b][j].col4),
              L[a][i].row*L[b][i].col*up(L[a][j].row4*L[b][j].row4),
              L[a][j].row*L[b][j].col*up(L[a][i].row4*L[b][i].row4))
              for i in range(5) for j in range(5))
        y=pack([up(z.col4) for z in L[b]],[z.row for z in L[a]],S[a])
        return min(x,y*y)
    G=[[part(i,j) for j in K] for i in K]
    return up(search(4,lambda w:[sum(x*y for x,y in zip(w,v)) for v in G])/q)
def rates():
    H=table()
    e=back()[1]
    x,y,z=[positive(i) for i in range(3)]
    h=sum(t[0].row4 for t in H)
    # Restricted reverse row mass, left weight <= 2.
    b=max(min(sum(t[j].row for t in H[:3]),e[j]) for j in K)
    vals=(x,up(y+F(1020,q)*h*e[0]),up(z+F(1020,q)*h*e[0]**2),
          min(transposed(),up(F(26**2,q)*y+F(1020,q*q)*h*h)),b)
    return vals
def build():
    a=rates()
    b=endone.caps((F(1),)*4,1)
    h=[b[0],*(v for row in b[1:] for v in row)]
    out=[endone.upper(x,10**22) for x in (*a,*h)]
    assert all(x>0 for x in out)
    print('two planes, right lines, short row',*map(float,out[:5]),flush=True)
    print('unweighted low columns adjoint',*map(float,h),flush=True)
    return list(map(str,out))
file=here/'reversecut.json'
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    rows=build()
    if '--generate' in sys.argv:file.write_text(json.dumps(rows,indent=1))
    assert rows==json.loads(file.read_text())
    print('PASS two planes, transposed hyperplanes and the adjoint Gram blocks')

