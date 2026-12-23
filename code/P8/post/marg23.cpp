// Conditional second moment of the D2 to D3 squared column. Exact uncentred integer dot products.
#include "intersections.hpp"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
using int64=int64_t;
constexpr int cells=127*128/2;
static double A[k*cells],D[cells*k],DOT[k*k];
int B0[256][256],G[256][256];
int main(){
    prepare();
    for(int i=1;i<=k;i++)for(int j=1;j<=k;j++)
       for(int r=1;r<=k;r++)G[i][j]+=E[i][r]*E[j][r];
    for(int r=0;r<4;r++){
        int c=mul(mc(r,0),inv[mc(r,1)]);
        for(int x=1;x<=k;x++){
            int idx[127],h=0;
            for(int i=1;i<=k;i++)if(E[x][i]){assert(h<127);idx[h++]=i;}
            assert(h==127);
            int pos=0;
            for(int a=0;a<h;a++)for(int b=a;b<h;b++,pos++){
                int i=idx[a],j=idx[b],u=mul(c,i),v=mul(c,j);
                int v0=E[x][i]*E[x][j]*(a==b?1:2)*G[i][j]*G[i][j];
                for(int t=1;t<=k;t++){
                    A[pos*k+t-1]=E[t][u]*E[t][v];
                    D[pos*k+t-1]=v0*E[i][t]*E[j][t];
                }
            }
            assert(pos==cells);
            cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,k,k,cells,1.,A,k,D,k,0.,DOT,k);
            for(int y=1;y<=k;y++){
                int t[256]={};
                for(int i=1;i<=k;i++)if(E[x][i]&&E[y][mul(c,i)]){
                    int w=E[x][i]*E[y][mul(c,i)];
                    for(int z=1;z<=k;z++)t[z]+=w*E[i][z];
                }
                int64 S=0;
                X U=0;
                for(int z=1;z<=k;z++){
                    double v=DOT[(y-1)*k+z-1];assert(v==double(int64(v)));
                    int64 m=int64(v)-16LL*128*128*t[z]+64*k*k;
                    assert(m>=0 && m<1LL<<30);
                    // Changing the centre to q/Q adds less than one.
                    S+=m;U+=X(m+1)*(m+1);
                }
                printf("%lld ",static_cast<long long>(S));emit(U);putchar('\n');
            }
        }
        fflush(stdout);
    }
}
