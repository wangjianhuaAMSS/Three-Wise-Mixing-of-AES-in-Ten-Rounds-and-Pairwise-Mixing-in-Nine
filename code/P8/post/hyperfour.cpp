// Exact D4 -> specified D2 probabilities, one slice at a time.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#ifdef NDEBUG
#error Assertions required
#endif
using namespace std;
using I=int64_t;
using U=__uint128_t;
constexpr int k=255,n=k*k;
static double P[256][k],X[n],Y[n],Z[n];
static unsigned char a[n],b[n];
static void put(U u){if(u>=10)put(u/10);putchar('0'+u%10);}
int main(){
    for(int i=1;i<=k;i++)for(double& v:P[i]){
        int t=getchar();assert(0<=t&&t<=64);v=t;
    }
    for(int r=1;r<=2;r++){
        assert(fread(a,1,n,stdin)==n&&fread(b,1,n,stdin)==n);
        I lo=I(1)<<50,hi=0;
        U sum4=0;
        for(int u=0;u<k;u++){
            for(int v=0;v<k;v++){
                for(int i=0;i<n;i++)X[i]=P[a[i]][u]*P[b[i]][v];
                cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,k,k,k,1,P[1],k,X,k,0,Y,k);
                cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,k,k,k,1,Y,k,P[1],k,0,Z,k);
                for(double d:Z){
                    I t=I(d);assert(d==t&&0<=t&&t<(I(1)<<33));
                    lo=min(lo,t);hi=max(hi,t);
                    I g=t-I(65536)*n; I x=((g<0?-g:g)+4096)>>12;
                    U y=U(x)*x;sum4+=y*y;
                }
            }
            if(u%64==62)fprintf(stderr,"D4 to {0,%d},%d of %d\n",r,u+1,k);
        }
        printf("%d %lld %lld ",r,(long long)lo,(long long)hi);
        put(sum4);putchar('\n');fflush(stdout);
    }
    assert(getchar()==EOF);
}
