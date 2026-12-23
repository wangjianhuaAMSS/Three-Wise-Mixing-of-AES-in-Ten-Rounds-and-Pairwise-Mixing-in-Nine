// Direct conditional collision sums, first three input positions active.
#define main unused_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
struct Pair {
    B x[65536]={},y[65536]={};
    void set(int i,int j) {
        int h=mc(i,0),k=mc(i,1),r=mc(j,0),s=mc(j,1);
        int d=inv[mul(h,s)^mul(k,r)];
        assert(d);
        for (int z=1;z<256;z++) {
            int c=aff(inv[z]);
            int p=mul(mc(i,2),c);
            for(int t=0;t<256;t++) {
                int b=mul(mc(j,2),c)^t;
                int idx=z*256+t;
                int v=x[idx]=mul(d,mul(s,p)^mul(k,b));
                int w=y[idx]=mul(d,mul(r,p)^mul(h,b));
                assert((mul(h,v)^mul(k,w))==p);
                assert((mul(r,v)^mul(s,w))==b);
            }
        }
    }
};
struct Sums {
    int h0=0,l0=100000,h1=0,l1=100000,h=0,l=100000,cmax=0,n=0;
    void update(const Sums& y){
        h0=std::max(h0,y.h0);l0=std::min(l0,y.l0);
        h1=std::max(h1,y.h1);l1=std::min(l1,y.l1);
        h=std::max(h,y.h);l=std::min(l,y.l);
        cmax=std::max(cmax,y.cmax);n+=y.n;
    }
};
struct Layer {
    alignas(64) H A[65536],F[65536];
    void run(const Pair& C,int x0,int x1,Sums& R){
        for(int a=x0;a<x1;a++)for(int b=1;b<256;b++){
            for(int i=0;i<65536;i++)A[i]=E[a][C.x[i]]*E[b][C.y[i]];
            memcpy(F,A,sizeof A);wht(F);
            for(int u=1;u<256;u++){
                const H* __restrict w=F+masks[u]*256;
                const H* __restrict v=A+u*256;
                int s=0,t=0,l=R.l,h=R.h;
                for(int j=0;j<256;j++){
                    int m=(F[j]+w[j])/2+v[j];
                    s+=m;t+=m*m;
                    l=std::min(l,m);h=std::max(h,m);
                }
                int v0=(F[0]+w[0])/2+v[0];
                R.h0=std::max(R.h0,v0);R.l0=std::min(R.l0,v0);
                R.h1=std::max(R.h1,s);R.l1=std::min(R.l1,s);
                R.h=h;R.l=l;
                int64_t y=256LL*t-1LL*s*s;
                assert(y>=0&&y<(1LL<<31));
                R.cmax=std::max(R.cmax,int(y));
                R.n++;
            }
        }
    }
};
int main(){
    init();
    Sums S;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)if(i!=j){
        Pair C;C.set(i,j);
        Sums out[4];
        std::vector<std::thread> threads;
        for(int t=0;t<4;t++)threads.emplace_back([&,t]{
            Layer w;
            w.run(C,1+255*t/4,1+255*(t+1)/4,out[t]);
        });
        for(auto& th:threads)th.join();
        Sums K;
        for(auto r:out)K.update(r);
        assert(K.n==255*255*255);
        printf("rows %d,%d cases %d two %d %d one %d %d any %d %d centered %d\n",
            i,j,K.n,K.l0,K.h0,K.l1,K.h1,K.l,K.h,K.cmax);fflush(stdout);
        S.update(K);
    }
    printf("total %d two %d %d one %d %d any %d %d centered %d\n",S.n,S.l0,S.h0,S.l1,S.h1,S.l,S.h,S.cmax);
}
