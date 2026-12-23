"""Count the off-diagonal terms after excluding a singleton lane."""
from itertools import combinations,product
from collections import Counter
def coefficients(b):
    masks=list(map(set,combinations(range(4),b)))
    totals=Counter()
    for row in product(masks,repeat=4):
        if any(sum(i in S for S in row)==1 for i in range(4)):continue
        if all(x==row[0] for x in row):continue
        options=[]
        for j in (1,2,3):
            a,c=[i for i in (1,2,3) if i!=j]
            if row[0]!=row[j] and row[a]!=row[c]:
                options.append((len(row[0]&row[j]),len(row[a]&row[c])))
        r,t=min(options,key=sum)
        assert r==t
        totals[r]+=1
    result={}
    for r,n in totals.items():
        m=sum(x!=y and len(x&y)==r for x,y in product(masks,repeat=2))
        assert m and n%m==0
        result[r]=n//m
    return result
def verify():
    assert coefficients(1)=={0:3} and coefficients(2)=={0:15,1:9}
    print('PASS physical support pair multiplicities')
if __name__=='__main__':verify()

