"""Rebuild and verify P8 in the independent-key model."""
from pathlib import Path
import sys,subprocess,os,time
from argparse import ArgumentParser
base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Run without -O.')
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
def run(name,*args):
    start=time.monotonic()
    print('START',name, *args,flush=True)
    path=base/name
    v=subprocess.run([sys.executable,'-B',str(path),*args],cwd=path.parent,text=True,
                     check=True,stdout=subprocess.PIPE)
    print('PASS',name,v.stdout.strip().splitlines()[-1],round(time.monotonic()-start,2),'s',flush=True)

def main():
    p=ArgumentParser()
    p.add_argument('--full',action='store_true',help='rebuild all local enumerations, then run the recurrence and propagation checks')
    args=p.parse_args()
    run('prefix/local.py')
    run('prefix/column.py')
    run('dense/check.py',*(['--full'] if args.full else []))
    run('post/byte.py')
    for path in ('four/conv.py','four/one.py','post/heavy.py','post/tensor.py','post/energy.py','post/trace5.py','post/linefour.py','post/physical.py','post/mixed.py','post/backpair.py','post/sparse.py'):
        run(path,*(['--full'] if args.full else []))
    for path in ('post/gram23.py','post/row24.py','post/row32.py','post/one_physical.py','post/backone.py','post/phys_joint.py','post/shift_table.py','post/shortproof.py','post/cosets.py','post/gradstats.py','post/intersect.py','post/translane.py','post/axisone.py','post/wordrows.py',
                 'post/hyperfour.py','post/hypergrid.py','post/hyperspread.py',
                 'post/lineener.py','post/linecost.py','post/opposite.py','post/physline.py'):
        run(path,*(['--full'] if args.full else []))
    for path in ('post/general_read.py','post/patterns.py','post/check_read.py','post/dual_joint.py','post/fulljoint.py','post/profile8.py',
                 'post/endcross.py','post/readpair.py','post/pairpowers.py','post/readhigh.py','post/twomoment.py',
                 'post/low43.py','post/hyperslice.py','post/hyperpair.py','post/hyperheavy.py','dense/shared.py','dense/twomarked.py','prefix/three_sources.py','double/check.py',
                 'propagation/check_geometry.py','propagation/check_slice.py',
                 'post/firstmom.py','post/first3.py','post/first4.py'):
        run(path)
    run('prefix/provenance.py')
    run('propagation/check_interfaces.py')
    run('propagation/derive.py')
    run('terminal/verify.py')
    run('terminal/hand.py')
    print('PASS P8 and nine rounds.', 'All enumerations rebuilt.' if args.full else 'Cached local enumerations used.')
if __name__=='__main__':main()
