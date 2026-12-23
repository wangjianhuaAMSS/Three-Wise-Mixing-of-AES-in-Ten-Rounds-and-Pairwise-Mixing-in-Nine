// Counts of ordered zeros in a pair of exact frequency supports.
#include <cstdint>
#include <iostream>
#include <cassert>
#include <vector>
#include <utility>
using namespace std;
using Wide=unsigned __int128;
using Word=uint64_t;
static_assert(sizeof(Wide)==16);
struct Term {int s,mask; Word x;};
int main(){
    int l,N;
    if(!(cin>>l>>N))return 1;
    assert(l==3||l==4);
    int n=1<<l,d=l*l*l*l,D=d*d;
    int digits[256],zeros[65536];
    for(int i=0;i<256;i++){
        int r=0;
        for(int j=7;j>=0;j--)r=r*l+(i>>j&1);
        digits[i]=r;
    }
    for(int j=0;j<D;j++){
        int m=0,t=j;
        for(int i=0;i<8;i++,t/=l)m|=(t%l==l-1)<<i;
        zeros[j]=m;
    }
    vector<Term> list[3][16][16];
    for(int t=0;t<3;t++)for(int m=0;m<16;m++)for(int j=0;j<16;j++){
        int count; cin>>count;
        Word sum=0;
        for(int i=0;i<count;i++){
            int a;Word v;cin>>a>>v;
            assert(a>=0&&a<256&&v>0&&v<(Word(1)<<32));
            list[t][m][j].push_back({digits[a],a,v});
            sum+=v;
        }
        assert(sum<(Word(1)<<32));
    }
    vector<Wide>A(D),B(D);
    vector<int>S;
    for(int u=0;u<N;u++){
        int mix;cin>>mix;
        int row[4]; for(int i=0;i<l;i++)cin>>row[i];
        assert(cin);
        for(int t=0;t<3;t++){
            fill(A.begin(),A.end(),0); A[0]=1;
            for(int i=0;i<l;i++){
                fill(B.begin(),B.end(),0);
                S.clear();
                for(int j=0;j<D;j++)if(A[j])S.push_back(j);
                for(auto v:list[t][mix][row[i]]){
                    if(i+1<l){
                        for(int j:S)B[j+v.s]+=A[j]*v.x;
                    }else for(int j:S)if(!(zeros[j]&v.mask))B[j+v.s]+=A[j]*v.x;
                }
                A.swap(B);
            }
            cout.write((char*)A.data(),D*sizeof(Wide));
        }
    }
}

