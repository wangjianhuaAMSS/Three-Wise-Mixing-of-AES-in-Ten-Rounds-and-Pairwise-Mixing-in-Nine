// Exact AES two-coordinate zero and point probabilities, scaled by 128^4.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#ifdef NDEBUG
#error "assertions required"
#endif
using B=uint8_t;
using H=int16_t;
const int top=256;
B mul(int a,int b){
    int x=0;
    for(;b;b>>=1,a=(a<<1)^((a&128)?0x11b:0)) if (b&1)x^=a;
    return B(x);
}
B inv[top],box[top],unmask[top],masks[top],E[top][top];
B rol(int a,int k){return B((a<<k)|(a>>(8-k)));}
B aff(B v){return v^rol(v,1)^rol(v,2)^rol(v,3)^rol(v,4);}
int tr(B x){B s=0;for(int i=0;i<8;i++){s^=x;x=mul(x,x);}assert(s<2);return s;}
void init(){
    for(int i=1;i<256;i++){
        for(int j=1;j<256;j++)if(mul(i,j)==1)inv[i]=j;
        assert(inv[i]);
        for(int bit=0;bit<8;bit++)masks[i]|=tr(mul(inv[i],1<<bit))<<bit;
        assert(masks[i]);unmask[masks[i]]=i;
    }
    for(int i=0;i<256;i++)box[i]=aff(inv[i])^99;
    for(int x=1;x<256;x++){
        assert(unmask[masks[x]]==x);
        int c[256]={};
        for(int v=0;v<256;v++)c[box[v]^box[v^x]]++;
        for(int z=1;z<256;z++){
            B y=aff(inv[z]);
            E[x][y]=c[y]/2;
            assert(c[y]==2*(!__builtin_parity(z&masks[x])+(z==x)));
        }
        int total=0;for(int y=0;y<256;y++)total+=E[x][y];assert(total==128);
    }
}
inline int mc(int i,int j){static const int a[4]={2,3,1,1};return a[(4+j-i)%4];}
struct Codes{
    B x[65536],y[65536];
    void set(int opposite){
        if(opposite==2){
            memset(x,0,sizeof x);memset(y,0,sizeof y);
            B dual[256]={};for(int i=1;i<256;i++)dual[aff(inv[i])]=i;
            for(int v=1;v<256;v++){
                // Inverse MixColumns, only the fourth output nonzero.
                B h=mul(9,v),k=mul(13,v),a=mul(11,v),b=mul(14,v);
                for(int i=0;i<4;i++)assert((mul(mc(i,0),h)^mul(mc(i,1),k)^
                  mul(mc(i,2),a)^mul(mc(i,3),b))==(i==3?v:0));
                int id=dual[a]*256+dual[b];assert(!x[id]);
                x[id]=h;y[id]=k;
            }
            return;
        }
        int t=1+opposite;
        B det=mul(mc(0,0),mc(t,1))^mul(mc(t,0),mc(0,1));
        assert(det);
        for(int i=0;i<65536;i++){
            B a=aff(inv[i/256]),b=aff(inv[i%256]);
            B u=mul(mc(0,2),a)^mul(mc(0,3),b);
            B v=mul(mc(t,2),a)^mul(mc(t,3),b);
            B h=x[i]=mul(inv[det],mul(mc(t,1),u)^mul(mc(0,1),v));
            B k=y[i]=mul(inv[det],mul(mc(t,0),u)^mul(mc(0,0),v));
            assert((u^mul(mc(0,0),h)^mul(mc(0,1),k))==0);
            assert((v^mul(mc(t,0),h)^mul(mc(t,1),k))==0);
            if(!a||!b)x[i]=0; // active inputs cannot yield a zero byte here
        }
    }
};
void wht(H *W){
    for(int d=1;d<256;d*=2)
        for(int base=0;base<256;base+=d*2){
            H* __restrict a=W+256*base;
            H* __restrict b=W+256*(base+d);
            for(int i=0;i<256*d;i++){
                int x=a[i],y=b[i];a[i]=x+y;b[i]=x-y;
            }
        }
}
struct Result {int lo=1<<30,hi=0;int n=0;};
struct Work {
    alignas(64) H A[65536],F[65536],T[65536];
    void run(const Codes& C,int x0,int x1,Result& R){
        for(int a=x0;a<x1;a++)for(int b=1;b<256;b++){
            for(int i=0;i<65536;i++)A[i]=E[a][C.x[i]]*E[b][C.y[i]];
            memcpy(F,A,sizeof A);wht(F);
            // Compute the first DDT contraction, then transpose for the other axis.
            for(int x=0;x<256;x+=16)for(int y=0;y<256;y+=16)
             for(int u=x;u<x+16;u++){
               const H* __restrict w=F+masks[u]*256;
               const H* __restrict v=A+u*256;
               H row[16];
               for(int j=0;j<16;j++)row[j]=(F[y+j]+w[y+j])/2+v[y+j];
               for(int j=0;j<16;j++)T[(y+j)*256+u]=row[j];
             }
            memcpy(F,T,sizeof T);wht(F);
            for(int u=1;u<256;u++){
                const H* __restrict w=F+masks[u]*256;
                const H* __restrict v=T+u*256;
                int lo=R.lo,hi=R.hi;
                for(int i=1;i<256;i++){
                    int h=(F[i]+w[i])/2+v[i];
                    lo=std::min(lo,h);hi=std::max(hi,h);
                }
                R.lo=lo;R.hi=hi;
            }
            if((a%63==1)&&(b%57==1)){
                int p=(a+b)%255+1,q=(a+3*b)%255+1;
                int check=0;
                for(int r=1;r<256;r++)for(int s=1;s<256;s++)
                    check+=A[256*r+s]*E[p][aff(inv[r])]*E[q][aff(inv[s])];
                int fast=(F[p]+F[256*masks[q]+p])/2+T[q*256+p];
                assert(check==fast);
            }
            R.n++;
        }
    }
};
int main(int argc,char** argv){
    init();
    int nchunks=4,n=argc==2?atoi(argv[1]):255;
    assert(n>=1&&n<=255);
    for(int j=0;j<3;j++){
        Codes C;C.set(j);
        bool seen[65536]={};
        for(int i=0;i<65536;i++)if(C.x[i]&&C.y[i]){
            assert(i/256>0&&i%256>0);
            int id=256*C.x[i]+C.y[i];
            assert(!seen[id]);seen[id]=true;
        }
        std::vector<Result> out(nchunks);
        std::vector<std::thread> threads;
        for(int t=0;t<nchunks;t++)threads.emplace_back([&,t]{
            Work w;
            w.run(C,1+n*t/nchunks,1+n*(t+1)/nchunks,out[t]);
        });
        for(auto& th:threads)th.join();
        Result S;
        for(auto r:out){
            S.n+=r.n;S.lo=std::min(S.lo,r.lo);S.hi=std::max(S.hi,r.hi);
        }
        assert(S.n==n*255);
        printf("rows %s cases %lld extrema %d %d times 2^-28\n",j==0?"0,1":j==1?"0,2":"0,1,2",
            1LL*S.n*255*255,S.lo,S.hi);fflush(stdout);
    }
    return 0;
}
