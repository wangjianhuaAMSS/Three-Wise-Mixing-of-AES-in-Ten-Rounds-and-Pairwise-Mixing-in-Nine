// Maximal affine-line mass of one AES difference pair.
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
Byte inv[256],sbox[256],rev[256];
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

    for(int a=0;a<256;a++)assert(rev[sbox[a]]==a);
    Byte D[256][256],scaled[256][256];
    for(int x=1;x<256;x++)for(int k=0;k<256;k++)
        D[x][k]=sbox[k]^sbox[k^x];
    int top=0,energy=0;
    set<int> tested;
    for(int c=2;c<256;c++){
        if(tested.count(c))continue;
        for(int r:{c,int(inv[c]),int(inv[c^1])}){
            tested.insert(r);
            tested.insert(r^1);
        }
        for(int x=1;x<256;x++)for(int k=0;k<256;k++)
            scaled[x][k]=mul(c,D[x][k]);
        for(int a=1;a<256;a++)for(int b=1;b<256;b++)if(a!=b){
            Pair row[256]={};
            for(int k=0;k<256;k++)++row[D[a][k]^scaled[b][k]];
            top=max(top,int(*max_element(row,row+256)));
            int sum=0;
            for(int n:row)sum+=n*n;
            energy=max(energy,sum);
        }
    }
    assert(tested.size()==254);
    printf("maximal affine-line multiplicity %d\n",top);
    printf("maximal mixed projection collision count %d\n",energy);
    assert(top==13);
    assert(energy<=1024);
}
