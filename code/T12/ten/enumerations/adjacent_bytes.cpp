// Exact collision statistics for S, a byte multiplier, then S.
// The two difference coordinates use a shared random base in each S.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <limits>
#ifdef NDEBUG
#error "Enable assertions"
#endif
using namespace std;
using Byte=uint8_t;
Byte mul(int a,int b){
    int v=0;
    while(b){
        if(b&1) v^=a;
        b>>=1;
        a=(a<<1)^((a&128)?283:0);
    }
    return Byte(v);
}
Byte rot(int a,int k){return Byte((a<<k)|(a>>(8-k)));}
Byte box[256],d[256][256],x[256][256];
int main(){
    for(int a=0;a<256;a++){
        int i=0;
        if(a)while(i<256 && mul(i,a)!=1) ++i;
        assert(i<256);
        box[a]=i^rot(i,1)^rot(i,2)^rot(i,3)^rot(i,4)^99;
    }
    assert(box[0]==99 && box[1]==124 && box[83]==237);
    for(int a=0;a<256;a++)for(int t=0;t<256;t++)
        d[a][t]=box[a^t]^box[t];
    for(int m:{1,2,3}){
        for(int a=0;a<256;a++)for(int t=0;t<256;t++)x[a][t]=mul(m,d[a][t]);
        uint64_t peak=0,square=0,four=0,fiber=0;
        int num=0;
        for(int a=1;a<256;a++)for(int b=a+1;b<256;b++)if(b<(a^b)){
            ++num;
            uint16_t row[256][256]={};
            for(int t=0;t<256;t++){
                auto p=d[x[a][t]],q=d[x[b][t]];
                for(int u=0;u<256;u++)++row[p[u]][q[u]];
            }
            uint64_t sum=0,s2=0,s4=0,G[3][256]={};
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                uint64_t v=row[i][j];
                sum+=v;
                peak=max(peak,v);
                s2+=v*v;s4+=v*v*v*v;
                G[0][i]+=v*v;
                G[1][j]+=v*v;
                G[2][i^j]+=v*v;
            }
            assert(sum==65536 && peak<=1024);
            square=max(square,s2);four=max(four,s4);
            for(auto &a:G){
                uint64_t r=0;
                for(auto v:a)r+=v*v;
                fiber=max(fiber,r);
            }
        }
        printf("factor %d reps %d peak %llu second %llu fourth %llu slice %llu\n",
               m,num,(unsigned long long)peak,(unsigned long long)square,
               (unsigned long long)four,(unsigned long long)fiber);
        fflush(stdout);
        assert(num==10795 && peak==13 && square==134610);
        assert(four==1185384 && fiber==72020852);
    }
    puts("PASS adjacent bytes");
}
