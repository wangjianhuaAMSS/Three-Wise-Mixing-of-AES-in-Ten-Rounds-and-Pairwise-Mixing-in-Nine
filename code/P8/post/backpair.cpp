// Row energies by exact physical weight for all two-byte Fourier masks.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
using I=int64_t; using T=__int128;
constexpr int k=255,m=k*(k+1)/2,rows=256;
int V[256][256],P[256][256],L[4][4],prod[256][256];
int a[m],b[m]; // unordered nonzero pairs of latent labels
int Y[4][256][256];
alignas(64) double input[m*k];
alignas(64) double Z[4][rows*m];
alignas(64) double H[4][m*k];
int read(){int t;assert(scanf("%d",&t)==1);return t;}
void init(){
    for(auto &r:L)for(auto &x:r)x=read();
    for(auto &r:prod)for(auto &x:r)x=read();
    for(int i=1;i<=k;i++)for(int j=1;j<=k;j++)P[i][j]=read();
    P[0][0]=4096;
    for(int i=0;i<=k;i++)for(int j=0;j<=k;j++){
        int g=0;
        for(int h=0;h<=k;h++)g+=P[h][i]*P[h][j];
        assert(g%1024==0);
        V[i][j]=g/1024-64;
        assert((i+j==0)||std::abs(V[i][j])<=66);
    }
    int t=0;
    for(int i=1;i<=k;i++)for(int j=i;j<=k;j++,t++){
        a[t]=i;b[t]=j;
        for(int v=0;v<k;v++)input[t*k+v]=P[i][v+1]*P[j][v+1];
    }
    assert(t==m);
}
void run(int d){
    for(int l=0;l<4;l++)
        for(int x=1;x<=k;x++)for(int u=1;u<=k;u++)
            Y[l][u][x]=prod[L[l][0]][x]^prod[L[l][d]][u];
    for(int t=0;t<m;t+=rows){
        int n=std::min(rows,m-t);
        for(int q=0;q<n;q++){
            int u=a[t+q],v=b[t+q];
            // For a fixed pair of second coordinates collect both orders of
            // the first coordinate, keeping a diagonal once.
            int c=0;
            for(int i=1;i<=k;i++)for(int j=i;j<=k;j++,c++){
                auto f=[&](int h,int x,int y){return V[Y[h][u][x]][Y[h][v][y]];};
                auto w=[&](int x,int y){
                    I h=f(0,x,y),g=f(1,x,y),p=f(2,x,y),r=f(3,x,y);
                    return std::array<I,4>{h+g+p+r,h*g+(h+g)*(p+r)+p*r,h*g*(p+r)+p*r*(h+g),h*g*p*r};
                };
                auto A=w(i,j);
                if(i<j){
                    auto B=w(j,i);
                    for(int h=0;h<4;h++)A[h]+=B[h];
                }
                for(int h=0;h<4;h++)Z[h][q*m+c]=A[h];
            }
        }
        for(int h=0;h<4;h++){
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,k,m,1,Z[h],m,input,k,0,H[h]+t*k,k);
        }
    }
    // Perform the second sum as signed 128-bit integers. Exact outward
    // rounding only at the last division. Emit upper counts with grid 2^-44.
    for(int x=0;x<k;x++){
        T ans[4][k]{};
        for(int t=0;t<m;t++){
            I G[4];
            for(int h=0;h<4;h++){
                double r=H[h][t*k+x];assert(-(I(1)<<53)<r&&r<(I(1)<<53)&&r==std::floor(r));
                G[h]=I(r)*(a[t]==b[t]?1:2);
            }
            for(int j=0;j<k;j++){
                I r=I(input[k*t+j]);
                for(int h=0;h<4;h++)ans[h][j]+=T(G[h])*r;
            }
        }
        for(int j=0;j<k;j++){
            // One zero in the output of mixing, before the last byte kernel.
            I lost=0;
            for(int l=0;l<4;l++)for(int i=1;i<=k;i++){
                for(int u=1;u<=k;u++)if(!Y[l][u][i]){
                    lost+=P[i][x+1]*P[u][j+1];break;
                }
            }
            printf("%lld",static_cast<long long>(lost));
            for(int h=0;h<4;h++){
                int shift=4+6*(h+1);
                assert(ans[h][j]>=0);
                T v=(ans[h][j]+(T(1)<<shift)-1)>>shift;
                assert(v<(T(1)<<44));
                printf(" %lld",static_cast<long long>(v));
            }
            puts("");
        }
    }
    fflush(stdout);
}
int main(){init();run(1);run(2);}
