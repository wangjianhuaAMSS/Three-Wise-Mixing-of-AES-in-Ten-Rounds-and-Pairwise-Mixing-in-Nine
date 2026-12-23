// Cross-counts of forward AES and inverse-field triple differences.
// Build with C++17 and assertions enabled.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
using B=std::uint8_t;
using W=std::uint16_t;
B mul(unsigned x,unsigned y){
    unsigned z=0;
    while(y){
        if(y&1)z^=x;
        x=(x<<1)^((x&128)?283:0);
        y>>=1;
    }
    return B(z);
}
B rot(unsigned x,unsigned k){return B((x<<k)|(x>>(8-k)));}
B inv[256],sbox[256],back[256][256],fw[256][256];
W code(B a,B b){return W(a+256*b);}
std::array<unsigned,65536> count,seen;
std::array<bool,65536> heavy[2];
int main(){
    for(int a=1;a<256;++a){
        for(int b=1;b<256;++b)if(mul(a,b)==1)inv[a]=B(b);
        assert(mul(a,inv[a])==1);
    }
    for(int x=0;x<256;++x){
        B a=inv[x];
        sbox[x]=B(a^rot(a,1)^rot(a,2)^rot(a,3)^rot(a,4)^99);
    }
    for(int a=1;a<256;++a)for(int x=0;x<256;++x){
        back[a][x]=inv[x]^inv[x^a];
        fw[a][x]=sbox[x]^sbox[x^a];
    }
    for(int j=0;j<2;++j){
        auto d=j?back:fw;
        for(int a=1;a<256;++a)for(int b=1;b<256;++b)if(a!=b){
            int h=0;
            for(int x=0;x<256;++x){
                W k=code(d[a][x],d[b][x]);
                if(++count[k]==4){++h;heavy[j][k]=true;}
            }
            for(int x=0;x<256;++x){
                W k=code(d[a][x],d[b][x]);
                assert(count[k]==0||count[k]==1||count[k]==4);
                count[k]=0;
            }
            assert(h<=1);
        }
        int n=0;
        for(int a=1;a<256;++a)for(int b=1;b<256;++b)if(heavy[j][code(B(a),B(b))]){
            ++n;
            for(int r=1;r<256;++r)assert(!heavy[1-j][code(mul(a,r),mul(b,r))]);
        }
        assert(n==510);
        std::printf("heavy outputs %d count %d\n",j,n);
    }
    unsigned peak=0,weighted=0,rows=0;
    for(int a=1;a<256;++a)for(int b=a+1;b<256;++b)if(b<(a^b)){
        ++rows;
        for(int x=0;x<256;++x){
            B u=fw[a][x],v=fw[b][x];
            for(int t=0;t<256;++t){
                W k=code(back[u][t],back[v][t]);
                ++count[k];
            }
        }
        weighted=std::max(weighted,*std::max_element(count.begin(),count.end()));
        count.fill(0);
        // Count distinct shared support points, with repetitions at
        // either end removed. Every distinct (u,v) has a fresh stamp.
        std::array<bool,65536> used{};
        seen.fill(0);
        for(int x=0;x<256;++x){
            B u=fw[a][x],v=fw[b][x];
            if(used[code(u,v)])continue;
            used[code(u,v)]=true;
            for(int t=0;t<256;++t){
                W k=code(back[u][t],back[v][t]);
                if(seen[k]!=unsigned(1+x)){
                    seen[k]=unsigned(1+x);
                    ++count[k];
                }
            }
        }
        peak=std::max(peak,*std::max_element(count.begin(),count.end()));
        count.fill(0);
    }
    std::printf("rows %u support %u weighted %u\n",rows,peak,weighted);
    assert(rows==10795 && peak==13 && weighted==13);
}
