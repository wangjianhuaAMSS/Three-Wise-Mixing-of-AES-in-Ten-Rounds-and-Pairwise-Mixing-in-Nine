from byte import *
from functools import lru_cache
import tempfile,subprocess
here=Path(__file__).resolve().parent
@lru_cache(None)
def at(f,adj):return next(x[2:] for x in data() if x[:2]==(f,adj))

def run(name,buf):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'verify'
        subprocess.run(['clang++','-O3','-std=c++17',str(here/(name+'.cpp')),'-o',str(exe)],check=True)
        return subprocess.run([str(exe)],input=buf,text=True,check=True,capture_output=True).stdout
def tables(f,adj):
    P,L=at(f,adj)
    G=P.T@P//1024
    assert np.array_equal(G*1024,P.T@P)
    V=W[1:,1:]@P
    assert (V%16==0).all() and abs(V//16).max()<=32
    return ' '.join(map(str,np.concatenate((P.ravel(),G.ravel(),(V//16).ravel(),L.ravel()))))
if __name__=='__main__':
    for f,adj in ((1,0),(0,1)):
        print(f,adj,run('events',tables(f,adj)).strip(),flush=True)

def event_bounds(f,adj):
    P,L=at(f,adj)
    def power(j):return F(int((P**j).sum(0).max()),B**j)
    entry=next(s for s in (here/'events.txt').read_text().splitlines() if s.startswith(f'{f} {adj} '))
    if '--full' in sys.argv:assert f'{f} {adj} '+run('events',tables(f,adj)).strip()==entry
    cnt,m2,c2,center,s1,t3,t4=map(int,entry.split()[2:])
    assert cnt==k**3
    Z=B**3
    def activity(t,z):
        return F(q,k**t*Z**2)*(up(z)+up(comb(4,t))*F(16*k**t,Q))**2
    H=higher(3,power,True)
    H[2,0]=activity(2,center)
    H[3,0]=activity(3,t3)
    H[4,0]=activity(4,t4**2)
    d=F(520,65536)-F(1,k)
    e=F(1,k)-F(252,65536)
    H[2,1]=F(q,k*Z**2)*2*a*a*c2
    H[2,2]=F(q,Z**2)*(d**2*c2+e**2*m2)
    return [sum(v for (s,y),v in H.items() if s==t) for t in range(1,5)]
