"""Ten rounds. Run as a standalone script in a fresh interpreter.
The prior absolute bounds are inherited at their original scale.
"""
from fractions import Fraction as F
import os,sys,pickle,tempfile,subprocess
from pathlib import Path

A=F('0.0001462')
K=F('0.000046')
Z=2**128
groups=('0a','0b','0c','1a','1b','1c','2','3')

def bind():
    # Only these imports depend on the previous normalization.
    assert not any(x in sys.modules for x in ('fourth','bridge_ops','repeated_atoms','plane_ten'))
    import pure_upper as prev
    A0=prev.A
    assert A0==F('.0001631') and K<A<A0
    prev.A=A
    import local_pure as lp
    lp.PURE=K
    import bridge_ops as b
    b.prior={(i,j):F(b.units[i][j])*A0**5 for i,j in b.prior}
    import repeated_atoms as ra
    ra.AXIS=F('.393')*A0/A
    import plane_ten as p
    import fourth,axis_blocks,axis_join,power_slices,repeated_bridge,split_bridge
    assert all(m.A==A for m in (fourth,axis_blocks,b,ra,p,p.ft,p.lb,p.lt,p.pb,
               p.cp,p.mw,p.w,p.cp.ap,axis_join,power_slices,repeated_bridge,split_bridge))
    assert p.cp.PURE==p.mw.PURE==power_slices.PURE==K and p.lt.fraction==K/A
    assert p.pb.AXIS==p.ax.AXIS==ra.AXIS and p.ax.r==K/A
    assert b.scale>=b.pairgain**2 and b.a.BP<A*A
    ra.single_axis()
    print('PASS scale A, K, fixed absolute one-byte cap',float(A),float(K),float(A*ra.AXIS))
    return p,A0

def rebuild(p,base,A0):
    args,old,_=base
    data,aux,g,three,_=args
    # x_s/A^s bounds the norm before D3. Keep this bound fixed.
    # Preserve the old y_s and intersect with the new trivial bound.
    for vec,_ in old:
        for x,y in vec:
            assert x is not y
            for s in range(1,5):
                x[s]*=(A/A0)**s
                y[s]=min(x[s],y[s])
    tables=p.pb.tables()
    original=old[0][0][0]
    data,pe=p.base.column.revise(p.base.six.update(data))
    data,pe=p.plane.tighten(data,pe)
    spec=p.base.spectrum.moments(data[1],aux)
    new,en=p.w.rebuild(data,spec,g,old,pe,three)
    rows,energy=p.change(new,en,data,pe,spec,g,original)
    return rows,energy,tables

def print_upper(tag,values):
    def ceil(x):
        v=Z*10**15*x
        return -(-v.numerator//v.denominator)
    print(tag,*(ceil(x) for x in values),flush=True)

def finish(p,rows,energies,tables):
    ft,lb,j,el=p.ft,p.lb,p.j,p.el
    assert len(rows)==len(energies)==len(groups)
    assert ft.N==Z and p.FPAIR==F(3*(Z-2),Z-4)
    assert p.PAIRS*Z==F('.0822') and (p.FPAIR/p.PAIRS)**100<2**13319
    restart,multi=ft.six(rows),ft.six(rows[3:])
    print('six and multiple',float(restart),float(multi))
    main,rem=j.cuts(tables)
    good=el.revise(rem)
    pure=F(0)
    print('Integers rounded UP in units 10^-15 x 2^-128')
    print_upper('six caps',[restart,multi])
    for name,(vec,rare),en in zip(groups,rows,energies):
        old=ft.norms(ft.propagate(vec,tables[0],True,p.pb))
        full=lb.propagate(vec,main,True,en,p.ax)
        leakage=lb.propagate(vec,good,False,en,el)
        small=lb.propagate(vec,rem,False,en,lb)[0]*el.small
        residual=p.lt.loss*old
        retained=F(ft.N,2)*sum(ft.norms(y) for x,y in vec)
        other=ft.SMALL*ft.rt.o.a.RHO*retained+small
        d,e,shift=j.coupled(full,leakage,residual,other)
        t=j.restart_cost(rare,restart,multi)
        val=d+e+t
        pure=max(pure,val)
        print_upper('prefix '+name,[rare,retained,small])
        print_upper('main '+name,full+[residual])
        print_upper('leak '+name,leakage+[other])
        print_upper('sum '+name,[d,e,t,val,val+p.PAIRS])
        assert val+p.PAIRS<F(1,Z)
    total=pure+p.PAIRS
    print('worst pure, pair, total x 2^128',*(float(x*Z) for x in (pure,p.PAIRS,total)))
    assert pure*Z<F('.9178') and total*Z<1
    if K==F('.0000505'):
        print('PASS threshold using the previous mixed-sector inequalities (assuming Ren-Yu)')
        return pure,total
    assert K==F('.000046') and pure*Z<F('.790088') and total*Z<F('.872288')
    assert F('.872288')**1000*2**197<1
    print('PASS eta3(10) < 0.790088 x 2^-128')
    print('PASS epsilon3(10) < 0.872288 x 2^-128 < 2^-128.197 assuming Ren-Yu')
    return pure,total

def prepare(full):
    # Older certificates run unmodified in their own process.
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'parameters'
        command='import sys,pickle,marked_ten as m; pickle.dump(m.prepare('+repr(full)+'),open(sys.argv[1],"wb"))'
        subprocess.run([sys.executable,'-B','-u','-c',command,str(dest)],
                       check=True,cwd=Path(__file__).resolve().parent)
        with dest.open('rb') as f:return pickle.load(f)

def run(base):
    p,A0=bind()
    return finish(p,*rebuild(p,base,A0))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    for script in ('line_gram.py','sector_gram.py'):
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name(script))],check=True)
    run(prepare('--full' in sys.argv))
