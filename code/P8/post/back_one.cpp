// Gram on two different columns after integrating three free output bytes.
// Input counts / 4096, row = output. Product tables from Python.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#ifdef NDEBUG
#error need assertions
#endif
using I=int64_t;
using Z=unsigned __int128;
const I unit=I(1)<<50;
const I roundFactor=I(1)<<18;
alignas(64) int32_t p[256][256],a[4][256][256],g[10][256][256];
static int read(int bound){
    int x=-1;
    int n=scanf("%d",&x);
    assert(n==1&&0<=x&&x<=bound);
    return x;
}
struct Stats{
    I upper=0,upper2=0;
    Z A[1024]={},B[1024]={},C[1024]={},D[1024]={},E[1024]={},S[1024]={};
    alignas(64) int M[256][256][256]; // ceil error < 1 in units 2^-18
    alignas(64) int H[256][256],K[256][256];
    alignas(64) I T[256][256],Y[256][256];
    void compute(int n,int i,int j){
        for(int x=0;x<255;x++)for(int y=0;y<255;y++)M[x][y][0]=int(roundFactor);
        for(int t=0;t<255;t++){
            int u[256]={},v[256]={};
            for(int x=0;x<255;x++)for(int y=0;y<255;y++){
                H[x][y]=p[x][y]*a[i][t][x]; u[y]+=H[x][y];
                K[x][y]=p[x][y]*a[j][t][x]; v[y]+=K[x][y];
            }
            for(int x=0;x<255;x++){
                assert(u[x]<(1<<17)&&v[x]<(1<<17));
                for(int y=0;y<256;y++)T[x][y]=0;
                // Compute g times K. Nonnegative absolute bound < 2^39.
                for(int z=0;z<255;z++){
                    I r=g[n][x][z];
                    for(int y=0;y<256;y++)T[x][y]+=r*K[z][y];
                }
            }
            for(int x=0;x<255;x++){
                for(int y=0;y<256;y++)Y[x][y]=0;
                // H^T times the previous product. Absolute bound < 2^56.
                for(int z=0;z<255;z++){
                    I r=H[z][x];
                    if(!r)continue;
                    for(int y=0;y<256;y++)Y[x][y]+=r*T[z][y];
                }
                for(int y=0;y<255;y++){
                    I val=Y[x][y]+unit-I(u[x]+v[y])*(I(1)<<34);
                    assert(-2*unit<val&&val<2*unit);
                    M[x][y][t+1]=int(val/(unit/roundFactor));
                }
            }
        }
        for(int x=0;x<255;x++)for(int y=0;y<255;y++){
            int *r=M[x][y];
            Z p2=0,p3=0,p4=0;
            for(int t=1;t<256;t++){
                Z z=std::abs(r[t])+2;
                p2+=z*z;p3+=z*z*z;p4+=z*z*z*z; upper=std::max(upper,I(z));
            }
#ifdef PHYSICAL_AXIS
            A[255*i+x]+=p3; B[255*i+x]+=p2*p2; C[255*i+x]+=p4;
            if(i!=j){A[255*j+y]+=p3; B[255*j+y]+=p2*p2; C[255*j+y]+=p4;}
            continue;
#endif
            for(int d=1;d<256;d*=2)
                for(int k=0;k<256;k+=d*2)for(int h=k;h<k+d;h++){
                    int z=r[h]+r[h+d];r[h+d]=r[h]-r[h+d];r[h]=z;
                }
            // Pointwise error < 2^-17, hence error after normalized
            // byte Fourier transform < 2^-17.
            Z sum2=0,sum4=0,sum3=0,nz=0;
            for(int h=0;h<256;h++){
                Z r0=std::abs(r[h])+512;
                Z sq=r0*r0;
                sum2+=sq;sum4+=sq*sq;sum3+=sq*r0;if(h) nz+=sq*r0;
            }
            upper2=std::max(upper2,I(sum2));A[255*i+x]+=sum4;B[255*i+x]+=sum2*sum2;
            C[255*i+x]+=sum3;D[255*i+x]+=p3;E[255*i+x]+=p4;S[255*i+x]+=nz;
            if(i!=j){A[255*j+y]+=sum4;B[255*j+y]+=sum2*sum2;
            C[255*j+y]+=sum3;D[255*j+y]+=p3;E[255*j+y]+=p4;S[255*j+y]+=nz;}
        }
    }
};
Stats R[3];
static void show(Z x){if(x>=10)show(x/10);putchar('0'+x%10);}
int main(){
    for(int x=0;x<255;x++)for(int y=0;y<255;y++)p[x][y]=read(64);
    for(int i=0;i<4;i++)for(int x=0;x<255;x++)for(int y=0;y<255;y++)a[i][x][y]=read(64);
    for(int i=0;i<10;i++)for(int x=0;x<255;x++)for(int y=0;y<255;y++)g[i][x][y]=read(130*130*130);
    std::thread th[3];
    for(int h=0;h<3;h++)th[h]=std::thread([h]{
        int n=0;
        for(int i=0;i<4;i++)for(int j=i;j<4;j++,n++)if(n%3==h)R[h].compute(n,i,j);
    });
    for(auto &t:th)t.join();
    Z a[6]={};
    for(int i=0;i<1020;i++){
        Z b[6]={};
        for(auto &r:R){
          b[0]+=r.A[i];b[1]+=r.B[i];b[2]+=r.C[i];b[3]+=r.D[i];b[4]+=r.E[i];b[5]+=r.S[i];
        }
        for(int j=0;j<6;j++) a[j]=std::max(a[j],b[j]);
    }
#ifdef PHYSICAL_AXIS
    for(int j=0;j<3;j++){if(j)putchar(' ');show(a[j]);}puts("");
#else
    for(int j=0;j<6;j++){if(j)putchar(' ');show(a[j]);}
    I z=0,r=0;for(auto &e:R){z=std::max(z,e.upper);r=std::max(r,e.upper2);} printf(" %lld %lld\n",(long long)z,(long long)r);
#endif
}
