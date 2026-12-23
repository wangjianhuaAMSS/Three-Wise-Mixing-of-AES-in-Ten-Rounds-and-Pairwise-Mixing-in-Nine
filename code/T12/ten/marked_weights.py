"""Weighted second-column responses, cut by the number of active bytes."""
from fractions import Fraction as F
from math import comb
from marked_column import q,st,v,cp,fa,sqrt,P,PEAK,cc
from profile_average import populations,mean_env
from cross_prefix import Q,L,B,A,ap,PURE,T0
import linked_ten as prior
from linked_ten import lb
D=v.D

def two_bytes():
    # Same two-site calculation as cross_prefix.powers.
    z=ap.two_bytes()
    p,d,e=v.p2,v.t2,fa.off
    x=ap.U2*ap.V2*ap.R2**2
    x+=8*p*(d**3+e*ap.R2)*sqrt(ap.US*ap.V2*p**2)
    x+=12*p**2*(d**2+(q-2)*e**2)*ap.UP**2*ap.V2
    z[1]=min(x,z[1])
    return z

def powers(data,g,weight,two,H4):
    table,T,H,W,R=data
    w={h:max(x for a,x in weight.items() if len(a)>=h) for h in W}
    results={}
    def contracted(t,z,k):
        masses={h:comb(4,h)*z[4-h] for h in range(k,5)}
        m=sum(u*sqrt(w[h]) for h,u in masses.items())
        axis=min(B*w[k],m*m,sum(sqrt(min(B,u*u)*w[h]) for h,u in masses.items())**2)
        pair=min(t,3*axis/(Q-4))
        return sqrt(m*m/D+PURE**2*t+(A**2-PURE**2)*pair)
    for single in (True,False):
        if not single:
            z=populations(False)[0]
            total=H4/L
            assert B*max(B,prior.mixed)<=total and cp.P**2<T0
            low=4*z[3]**2*(F(1,255*254)+v.BYTE**2*v.p2)
            high=min(total*w[j]+sum(comb(4,i)*z[i]*T0*w[4-i] for i in range(5-j,3))
                     for j in range(2,5))
            results[single]=(sqrt(g*low*w[1])+contracted(high,z,2))**2
            continue
        low=sqrt(g*cp.marked()*ap.U2*w[1])
        medium=[sqrt(two[n]*max(v for a,v in weight.items()
                                if len(a)==2 and a.count(0)==n)) for n in range(3)]
        def part(all_joint):
            top=36*F(50 if all_joint else 320,q**4)
            base=max(medium[1],medium[2])
            return 6*populations(True)[2][2]*base+top*max(F(0),medium[0]-base)
        candidates=[]
        for f,row in table.items():
            z=populations(True)[max(0,len(f)-2)]
            def high(k):
                return contracted(sum(x*weight[a] for a,x in row.items() if len(a)>=k),z,k)
            one=low if len(f)==4 and not any(f) else F(0)
            cost=high(2)
            if len(f)==4:
                cost=min(cost,high(3)+part(not any(f)))
            if f==(0,0,0):
                cost=min(cost,high(3)+fa.short(3)[0]*medium[2])
            candidates.append(((one+cost)**2,f))
        results[single],f=max(candidates)
        print('marked single prefix maximizing profile',f)
    return results

def four(data,g,U,spectrum):
    _,T,H,W,R=data
    h4={h:max(x for (j,l,r),(x,y) in spectrum.items() if j==h) for h in W}
    M=max(h4.values())
    assert M<319
    two=two_bytes()
    def calc(fn):return powers(data,g,{a:fn(a,t) for a,t in T.items()},two,M)
    F3=calc(lambda a,t:t**3)
    point=calc(lambda a,t:t*H[a])
    origin=calc(lambda a,t:t*U[a]/PEAK**2)
    en={}
    vals={}
    for single,f in F3.items():
        same=(Q*B*mean_env(single,W))**2/L**2
        diff=mean_env(single,{h:w*sqrt(h4[h]) for h,w in W.items()})**2/L**2
        lb.record(en)(single,f,point[single],same,diff)
        y=cp.two_axes(f,point[single],same,diff)
        vals[single]=sqrt(A**8*f),sqrt(y)
        print('marked four stars',single,'pre, post x 2^154, pair ratio',
              *(float(x*2**154) for x in vals[single]),float(en[single][1]/f))
    return en,vals,origin

def exceptions(data,three,g,V6,rows):
    _,T,H,W,R=data
    tables=cp.exceptions(W,g,V6)
    one,_=st.special_events(W)
    tight=cp.distinct(three)
    low=[0,W[4],W[3],W[3],W[3]]
    multi=sqrt(T0*319/L)
    general=max(P**2,PEAK*F(14,q)**4)
    mixed=(sqrt(F(656,q*q))+F(1,64))**8
    assert max(B*B,B*mixed)<F(319,L) and P**2<multi
    small=max(P**2,P*F(14,q)**4)
    args=[([0,0,0,0,one[4]],[0,0,0,0,F(23,65536)**4],tight[0],36,True),
          ([0,0,0,W[2],W[2]],[0,0,0,W[2],W[2]],tight[1],36,True),
          (low,low,tight[2],36,True),
          ([multi]*5,[multi]*5,min(general,multi),36,False),
          ([0]*5,[small]*5,0,12,False)]
    for i,arg in enumerate(args,1):
        other=st.exceptions(tables,*arg,refined=True,enhanced=i==4,fiber=R[1],rare_joint=True)
        vec=rows[i][0]
        assert len(other)==len(vec)-1
        for prev,new in zip(vec[1:],other):
            for v0,v1 in zip(prev,new):
                v0[:]=map(min,v0,v1)
    return tables
