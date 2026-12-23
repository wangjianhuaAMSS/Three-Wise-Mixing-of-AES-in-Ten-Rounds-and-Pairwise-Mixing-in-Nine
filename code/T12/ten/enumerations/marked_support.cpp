// Weighted sums for the four one-byte output supports of MixColumns.
// Inputs are ordered pairs of distinct, nonzero differences. C++17.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <vector>
#ifdef NDEBUG
#error "Enable assertions"
#endif
using namespace std;
using B=uint8_t;
using W=uint16_t;
using V=vector<W>;
B mul(int a,int b){
    int z=0;
    for(;b;b>>=1){
        if(b&1)z^=a;
        a=(a<<1)^((a&128)?283:0);
    }
    return B(z);
}
B rot(int a,int k){return B((a<<k)|(a>>(8-k)));}
W code(B a,B b){return W(a+(b<<8));}
B inv[256],S[256],R[256];
W fwtab[65536][256],back[65536][256],mapto[4][4][65536],hit[65536];
V reps;
void setup(){
    for(int i=1;i<256;i++)for(int j=1;j<256;j++)if(mul(i,j)==1)inv[i]=j;
    for(int i=0;i<256;i++){
        int a=inv[i];
        S[i]=a^rot(a,1)^rot(a,2)^rot(a,3)^rot(a,4)^99;
        R[S[i]]=i;
    }
    int row[]={14,11,13,9};
    static int counts[65536];
    for(int a=1;a<256;a++)for(int b=1;b<256;b++)if(a!=b){
        W p=code(a,b);
        if(a<b && b<(a^b))reps.push_back(p);
        for(int x=0;x<256;x++){
            W y=code(S[x]^S[x^a],S[x]^S[x^b]);
            fwtab[p][x]=y;
            back[p][x]=code(R[x]^R[x^a],R[x]^R[x^b]);
            if(++counts[y]==4){assert(!hit[p]);hit[p]=y;}
        }
        for(W y:fwtab[p]){
            assert(counts[y]==0||counts[y]==1||counts[y]==4);
            counts[y]=0;
        }
        for(int r=0;r<4;r++)for(int i=0;i<4;i++){
            B c=mul(row[(r-i+4)%4],inv[row[r]]);
            mapto[r][i][p]=code(mul(c,a),mul(c,b));
        }
        for(int i=1;i<4;i++)for(int r=1;r<4;r++)
            assert(mapto[r][i][p]!=mapto[0][i][p]);
    }
    assert(reps.size()==10795);
}

// No chosen mark. Test whether nine distinct points can occur. Take
// output support r=0 and two input positions 0,2, by cyclic symmetry.
void ordinary(){
    static W count[65536],next_count[65536];
    int top=0,large=0;
    assert(mapto[0][2][code(1,2)]%256==53);
    for(W p:reps){
        for(W y:fwtab[p])
            for(W a:back[mapto[0][2][y]])++count[a];
        for(int a=0;a<65536;a++)if(count[a]>=9){
            ++large;
            V shared;
            for(W y:fwtab[p]){
                const auto &list=back[mapto[0][2][y]];
                if(find(begin(list),end(list),a)!=end(list))shared.push_back(y);
            }
            sort(shared.begin(),shared.end());
            shared.erase(unique(shared.begin(),shared.end()),shared.end());
            if(shared.size()<9)continue;
            for(W y:shared)for(W b:back[mapto[0][1][y]])++next_count[b];
            for(W y:shared)for(W b:back[mapto[0][1][y]]){
                if(next_count[b]>=9){
                    int c=0;
                    for(W z:shared){
                        const auto &list=back[mapto[0][1][z]];
                        c+=(find(begin(list),end(list),b)!=end(list));
                    }
                    top=max(top,c);
                }
                next_count[b]=0;
            }
        }
        fill(begin(count),end(count),0);
    }
    printf("ordinary: pairs with weight >= 9 %d, largest flagged triple intersection %d\n",large,top);
    assert(top<9);
}

// One participating mark. Rotate it to input position 0, enumerate the
// index r0 of its support, and restrict the other three inputs to its
// inverse images. Only tuples admitting a second summand need visiting.
void marked(){
    static W label[4][65536],mult[4][256];
    static array<W,4> sums[1<<24];
    int marked_rows=0,peak=0,energy=0;
    long long checked=0;
    for(W p:reps)if(W star=hit[p]){
        ++marked_rows;
        for(int r0=0;r0<4;r0++){
            for(int i=1;i<4;i++){
                int n=0;
                for(W b:back[mapto[r0][i][star]]){
                    if(!label[i][b])label[i][b]=++n;
                    ++mult[i][label[i][b]-1];
                }
            }
            vector<int> touched;
            for(int r=0;r<4;r++)for(W y:fwtab[p]){
                if(y==star && r==r0)continue;
                V ids[4];
                for(int i=1;i<4;i++){
                    for(W b:back[mapto[r][i][y]])
                        if(label[i][b])ids[i].push_back(label[i][b]-1);
                    if(ids[i].empty())break;
                }
                for(int a:ids[1])for(int b:ids[2])for(int c:ids[3]){
                    int k=a+(b<<8)+(c<<16);
                    auto &v=sums[k];
                    if(v[r0]==0){
                        touched.push_back(k);
                        v[r0]=4*mult[1][a]*mult[2][b]*mult[3][c];
                        assert(v[r0]<=16);
                    }
                    assert(v[r]<16384);
                    ++v[r];
                }
            }
            checked+=touched.size();
            for(int k:touched){
                int d=0;
                for(int x:sums[k]){peak=max(peak,x);d+=x*x;}
                energy=max(energy,d);
                sums[k]={};
            }
            // Untouched tuples have just the marked summand.
            int alone=4;
            for(int i=1;i<4;i++){
                alone*=*max_element(begin(mult[i]),end(mult[i]));
                fill(begin(mult[i]),end(mult[i]),0);
                for(W b:back[mapto[r0][i][star]])label[i][b]=0;
            }
            assert(alone<=16);
            peak=max(peak,alone);
            energy=max(energy,alone*alone);
        }
    }
    printf("marked: representatives %d, touched %lld, peak %d, sum of squares %d\n",
           marked_rows,checked,peak,energy);
    assert(marked_rows==85 && peak==17 && energy==289);
}
int main(){
    setup();
    marked();
    fflush(stdout);
    ordinary();
}
