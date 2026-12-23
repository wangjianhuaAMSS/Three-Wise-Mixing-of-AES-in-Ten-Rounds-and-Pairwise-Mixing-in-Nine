"""A pair of dual constraints and two transposed line restrictions."""
from linesmall import *
import json
def values2():
    return [line(2,ids) for ids in (low,two,heavy,two+heavy)]
def verify():
    out=values2()
    vals=[str(F(ceil(v*10**18),10**18)) for v in out]
    if '--generate' in sys.argv:(here/'cuts2.json').write_text(json.dumps(vals,indent=1))
    assert vals==json.loads((here/'cuts2.json').read_text())
    print('PASS dual positive two-position kernels',*map(float,out),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    verify()
