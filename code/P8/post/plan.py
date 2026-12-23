"""Common final weights and eight-round targets. All decimals denote rationals."""
from fractions import Fraction as F
weights=tuple(tuple(map(F,row.split())) for row in (
'.0008 .018 .30 1','.006 .080 .99 1',
'.0006 .015 .22 1','.002 .04 .54 1',
'.0004 .009 .17 1','.0018 .038 .50 1',
'.0018 .039 .49 1','.02 .32 1 1','1 1 1 1'))
cases={(w,n):2 for w in range(1,5) for n in (range(1,5) if w==1 else range(2))}
general=tuple(map(F,['52','21','.58','.008']))
thin=tuple(map(F,['52','18','.52','.008']))
types=tuple((i,t) for i in range(5) for t in range(max(1,i),5))
gamma=(0,F(1,2**47),F(5,2**33),F(1,2**15),F(1))
assert len(types)==14 and len(cases)==10 and weights[-1]==(1,)*4

