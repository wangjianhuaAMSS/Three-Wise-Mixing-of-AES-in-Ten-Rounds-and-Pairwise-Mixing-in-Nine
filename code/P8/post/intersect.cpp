#include <limits>
// Fourth moments of the diagonal overlap on three short lines or a single line.
#ifndef PORTABLE
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#define main unused_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using L=int64_t;
constexpr int k=255,N=k*(k+1)/2,block=32;
alignas(64) int lo[N],hi[N];
alignas(64) float P[N][256],R[256][N],W[4][block][N];
alignas(64) L S[256][256][8];
void prep(){
    int i=0;
    for(int a=1;a<=k;a++)for(int b=a;b<=k;b++){
        lo[i]=a;hi[i]=b;
        for(int u=1;u<=k;u++)P[i][u]=int(E[a][u])*E[b][u];
        i++;
    }
    assert(i==N && N%block==0);
}
void part(int j){
    memset(S,0,sizeof S);
    for(int u=1;u<=k;u++)for(int t=0;t<N;t++)R[u][t]=P[t][u];
    for(int start=0;start<N;start+=block){
        for(int h=0;h<4;h++){
            alignas(64) float V[block][256]{};
            int slope=mul(mc(h,0),inv[mc(h,j)]);
            for(int i=0;i<block;i++)for(int u=1;u<=k;u++)V[i][mul(slope,u)]=P[start+i][u];
#ifndef PORTABLE
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,block,N,256,1,&V[0][0],256,&R[0][0],N,0,&W[h][0][0],N);
#else
            for(int i=0;i<block;i++)for(int t=0;t<N;t++){
                int v=0;for(int u=1;u<=k;u++)v+=int(V[i][u])*int(R[u][t]);
                W[h][i][t]=v;
            }
#endif
        }
        for(int i=0;i<block;i++){
            int p=start+i;
            L acc[256][8]={};
            for(int t=0;t<N;t++){
                L a[8],sum=0;
                for(int h=0;h<4;h++)sum+=(a[h]=L(W[h][i][t]));
                assert(sum>=0 && sum<640);
                for(int h=0;h<4;h++)a[h+4]=sum-a[h];
                auto add=[&](int v){
                    for(int h=0;h<8;h++)acc[v][h]+=a[h]*a[h]*a[h]*a[h];
                };
                add(lo[t]);
                if(lo[t]!=hi[t])add(hi[t]);
            }
            for(int t=1;t<=k;t++)for(int h=0;h<8;h++){
                S[lo[p]][t][h]+=acc[t][h];
                if(lo[p]!=hi[p])S[hi[p]][t][h]+=acc[t][h];
            }
        }
    }
}
int main(){
    init();prep();
    for(int j=1;j<=2;j++){
        part(j);
        for(int a=1;a<=k;a++)for(int b=1;b<=k;b++){
            for(int h=0;h<8;h++)printf("%lld%c",(long long)S[a][b][h],h==7?'\n':' ');
        }
        fflush(stdout);
    }
}
