"""A single table of full, restricted and joint lengths for propagation."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
import general_read as g,check_read as cr
import dual_read,dual_joint,phys_joint,fulljoint
import provenance
def save(out,key,x):
    assert x>=0
    u=''.join(map(str,key))
    assert u not in out
    # At least 48 relative bits. Rounding up keeps all subsequent expressions small.
    out[u]=str(F(-((-x.numerator*2**180)//x.denominator),2**180))
def source():
    data={}
    # Each threshold must be proved for this very class and projection first.
    for key,z in provenance.verified().items():
        save(data,key,z)
    assert len(data)==140
    return data
def build():
    src=source()
    res={}
    for key,x in cr.check().items():
        full=F(src[''.join(map(str,key[:4]))])
        save(res,key,min(full,x))
    joint={}
    for n in range(1,5):
        for j in (3,4):
            save(joint,['d',n,j],dual_joint.value(n,j))
            save(joint,['h',n,j],sum(dual_read.bound(n,j,True)))
            save(joint,['f',n,j],fulljoint.rounded(n,j))
        save(joint,['p',n],phys_joint.bound(n))
    assert len(res)==164 and len(joint)==28
    return [src,res,joint]
if __name__=='__main__':
    assert build()==json.loads((g.base/'post'/'input.json').read_text())
    print('PASS 140 source lengths, 164 subcode lengths, 20 joint and 8 high-support estimates')
