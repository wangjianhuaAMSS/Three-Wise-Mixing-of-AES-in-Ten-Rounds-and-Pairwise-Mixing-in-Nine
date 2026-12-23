// Enumerate scaled byte overlaps for the AES S-box. Run with assertions.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <set>
#include <utility>
using namespace std;
#ifdef NDEBUG
#error "Enable assertions"
#endif
using Byte = unsigned char;
using Pair = unsigned short;
Byte mul(int a,int b){
    int v=0;
    while(b){
        if (b&1) v ^= a;
        b>>=1;
        a=(a<<1)^((a&128)?283:0);
    }
    return Byte(v);
}
Byte rot(int a,int k){return Byte((a<<k)|(a>>(8-k)));}
Byte inv[256],sbox[256],rev[256],diff[256][256];
int main(){
    static_assert(numeric_limits<Byte>::digits==8);
    for(int a=1;a<256;a++){
        for(int b=1;b<256;b++)if(mul(a,b)==1)inv[a]=b;
        assert(mul(a,inv[a])==1);
    }
    for(int a=0;a<256;a++){
        int x=inv[a];
        sbox[a]=x^rot(x,1)^rot(x,2)^rot(x,3)^rot(x,4)^99;
        rev[sbox[a]]=a;
    }
    for(int a=0;a<256;a++){
        assert(rev[sbox[a]]==a);
        for(int b=0;b<256;b++)diff[a][b]=rev[a^b]^rev[b];
    }
    set<int> ratios;
    for(int a:{1,2,3})for(int b:{1,2,3})ratios.insert(mul(a,inv[b]));
    assert(ratios.size()==7);
    set<pair<int,int>> cases;
    for(int u:ratios)for(int v:ratios){
        if(u==1&&v==1)continue;
        auto p=make_pair(min(u,v),max(u,v));
        auto q=make_pair(int(min(inv[u],inv[v])),int(max(inv[u],inv[v])));
        cases.insert(min(p,q));
    }
    assert(cases.size()==15);
    cases.insert({7,7});
#ifdef INVERSE_MINORS
    // Two distinct line outputs, using a pair of inverse matrix rows.
    cases={{53,53},{38,113},{38,236},{93,247}};
#endif
    for(auto [u,v]:cases){
        Byte A[256][256],B[256][256];
        for(int a=0;a<256;a++)for(int b=0;b<256;b++){
            A[a][b]=mul(u,sbox[a^b]^sbox[b]);
            B[a][b]=mul(v,sbox[a^b]^sbox[b]);
        }
        int top=0;
        for(int a=1;a<256;a++)for(int b=1;b<256;b++){
            // When factors agree, only distinct triples are needed.
            // The smallest two of a, b, a^b represent the entire orbit.
            if(u==v && !(a<b && b<(a^b)))continue;
            // When factors differ include a=b in both orders of the map.
            // For fixed k the first difference has multiplicity <=4,
            // so a counter is at most 256*4.
            Pair row[65536]={};
            for(int k=0;k<256;k++){
                auto x=diff[A[a][k]],y=diff[B[b][k]];
                for(int j=0;j<256;j++)++row[x[j]+256*y[j]];
            }
            top=max(top,int(*max_element(row,row+65536)));
        }
        printf("scaled Gram %d %d %d\n",u,v,top);fflush(stdout);
#ifdef INVERSE_MINORS
        assert(top<=(u==v?15:20));
#endif
        assert(top<=(u==7 ? 64 : (u==v?36:23)));
    }
    puts("PASS all scaled overlaps");
}
