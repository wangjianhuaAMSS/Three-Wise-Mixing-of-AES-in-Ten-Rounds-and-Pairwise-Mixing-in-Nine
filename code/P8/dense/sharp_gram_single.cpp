// Joint maximum sum of squared weight-one support masses, ordinary AES.
#define main unused_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
struct Table {
    B A[256][256],L[256][256],V[256][256];
    void set(int j){
        // v is the fourth byte in the source, v=aff(inv[z]).
        int r[4]={14,9,13,11};
        for(int z=0;z<256;z++){
            int d=aff(inv[z]);
            int t=mul(inv[r[(3-j+4)%4]],d);
            int q[4];for(int i=0;i<4;i++)q[i]=mul(r[(i-j+4)%4],t);
            assert(q[3]==d);
            for(int i=0;i<4;i++)assert((mul(mc(i,0),q[0])^mul(mc(i,1),q[1])^mul(mc(i,2),q[2])^mul(mc(i,3),q[3]))==(i==j?t:0));
            for(int i=1;i<256;i++){
                A[i][z]=E[i][q[0]];L[i][z]=E[i][q[1]];V[i][z]=E[i][q[2]];
            }
        }
    }
};
Table T[4];
struct Record{
    alignas(64) H X[65536],Y[65536],G[65536];
    int m2=0;
    long long cases=0;
    void run(int lo,int hi){
        for(int a=lo;a<hi;a++)for(int b=1;b<256;b++){
            memset(G,0,sizeof G);
            for(int j=0;j<4;j++){
                B R[256];
                for(int i=0;i<256;i++)R[i]=T[j].A[a][i]*T[j].L[b][i];
                for(int i=0;i<256;i++)for(int c=1;c<256;c++)X[i*256+c]=R[i]*T[j].V[c][i];
                memcpy(Y,X,sizeof Y);wht(Y);
                for(int d=1;d<256;d++){
                    const H* __restrict w=Y+masks[d]*256;
                    const H* __restrict v=X+d*256;
                    H* __restrict p=G+d*256;
                    for(int c=1;c<256;c++){
                        int r=(Y[c]+w[c])/2+v[c];
                        p[c]+=r*r;
                    }
                }
            }
            for(int d=1;d<256;d++)for(int c=1;c<256;c++)
                m2=std::max(m2,int(G[d*256+c]));
            cases+=255*255;
        }
    }
};
int main(){
    init();
    for(int j=0;j<4;j++)T[j].set(j);
    Record* out=new Record[4]();
    std::vector<std::thread> threads;
    for(int t=0;t<4;t++)threads.emplace_back([&,t]{
        out[t].run(1+255*t/4,1+255*(t+1)/4);
    });
    for(auto& th:threads)th.join();
    long long cases=0;int m2=0;
    for(int t=0;t<4;t++){
        cases+=out[t].cases;
        m2=std::max(m2,out[t].m2);
    }
    printf("inputs %lld max squares %d\n",cases,m2);
}
