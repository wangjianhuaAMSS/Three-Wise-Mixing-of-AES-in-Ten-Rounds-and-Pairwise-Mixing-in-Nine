from byte import *
import platform,subprocess,tempfile
here=Path(__file__).resolve().parent
orbits=[(0,0),(0,1),(0,2),(0,4),(0,5),(4,4),(4,5)]
def run():
    assert 16384*130**3*B<2**53
    assert 2960**4*k*k<2**63
    _,_,P,L=next(row for row in data() if row[:2]==(1,0))
    with tempfile.TemporaryDirectory() as temp:
        exe=Path(temp)/'gram'
        flags=['-DACCELERATE_NEW_LAPACK','-framework','Accelerate'] if platform.system()=='Darwin' else ['-lblas']
        if '--portable' in sys.argv:flags=['-DPORTABLE']
        subprocess.run(['clang++','-std=c++17','-O3',str(here/'dual.cpp')]+flags+['-o',str(exe)],check=True)
        buf=' '.join(str(x) for a in (L,mt,P.T) for x in a.ravel())
        return subprocess.run([str(exe)],input=buf,stdout=subprocess.PIPE,check=True,text=True).stdout
if __name__=='__main__':
    print(run(),end='')
