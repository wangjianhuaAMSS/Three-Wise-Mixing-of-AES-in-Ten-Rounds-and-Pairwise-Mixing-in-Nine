// Bound the L2 norm of the density after fixing two nonzero coordinates.
#include <cstdint>
#include <cassert>
#include <cstdio>
#include <algorithm>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#ifdef NDEBUG
#error assertions required
#endif
using namespace std;
using I=uint64_t;
using W=unsigned __int128;
alignas(64) static uint32_t C[256][256],v[256][256],u[256][256];
static void show(W x){if(x>9)show(x/10);putchar('0'+(x%10));}
alignas(64) static double A[256][256],D[256][256],X[256][256],Y[256][256];
constexpr I target=10u<<16; // 5/8 with denominator 2^20
static W excess(const uint32_t *p, const uint32_t *r,I g){
    for(int a=0;a<255;a++)
        for(int h=0;h<255;h++)
            X[a][h]=A[a][h]*(p[h]*r[h]);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,255,255,255,1.0,
            &X[0][0],256,&D[0][0],256,0.0,&Y[0][0],256);
    W sum=W(511)*(W(1)<<28|1)*(W(1)<<28|1)*(W(1)<<28|1);
    for(int a=0;a<255;a++)for(int b=0;b<255;b++){
        I n=I(Y[a][b]);
        assert(n==Y[a][b] && n<27ull<<28);
        W v=(n<(1ull<<28)?(1ull<<28)-n:n-(1ull<<28))+1;
        sum+=v*v*v;
    }
    W m=(sum+(W(1)<<76)-1)>>76;
    assert(m<(W(1)<<39) && g<(I(1)<<24));
    return (m*m*(g-target)+g-1)/g;
}
int main(){
    for(int i=0;i<255;i++)for(int j=0;j<255;j++){
        int a;int r=scanf("%d",&a);assert(r==1&&a>=0&&a<=64);
        C[j][i]=a;
    }
    for(int h=0;h<4;h++){
        for(int i=0;i<255;i++)for(int j=0;j<255;j++){
            int a;int r=scanf("%d",&a);assert(r==1&&a>=0&&a<=64);
            u[i][j]=a;
        }
        for(int i=0;i<255;i++)for(int j=0;j<255;j++){
            int a;int r=scanf("%d",&a);assert(r==1&&a>=0&&a<=64);
            v[i][j]=a;
        }
        for(int i=0;i<255;i++)for(int j=0;j<255;j++){
            int a;assert(scanf("%d",&a)==1&&a>=0&&a<=64); A[i][j]=a;
        }
        for(int i=0;i<255;i++)for(int j=0;j<255;j++){
            int a;assert(scanf("%d",&a)==1&&a>=0&&a<=64); D[i][j]=a;
        }
        W mx=0,upper=0,all=0; I peak=0,hits=0;
        for(int x=0;x<255;x++){
            W s=0,e=0;
            for(int i=0;i<255;i++){
                uint32_t p[256];
                for(int r=0;r<256;r++)p[r]=C[x][r]*u[i][r];
                for(int j=0;j<255;j++){
                    uint32_t m=0;
                    I t=0;
                    for(int r=0;r<256;r++){
                        uint32_t w=p[r]*v[j][r];
                        m+=w;t+=I(w)*w;
                    }
                    // m/2^20 is the density. Bound the conditional second
                    // moment with the diagonal and off-diagonal Gram entries.
                    assert(m<1u<<23 && t<(1ull<<44));
                    I g=I(m)*m*65*65+t*(130*130-65*65)+(1ull<<52)+(1ull<<22)-(I(m)<<33);
                    assert(g<(1ull<<60));
                    I y=(g+(1ull<<32)-1)>>32;
                    s+=W(y)*y;peak=max(peak,y);if(y>target){e+=excess(p,v[j],y);hits++;}
                }
            }
            mx=max(mx,s);upper=max(upper,e);all+=e;
        }
        printf("%d ",h);show(mx);putchar(' ');show(peak);putchar(' ');show(upper);putchar(' ');show(all);putchar(' ');show(hits);putchar('\n');
    }
}
