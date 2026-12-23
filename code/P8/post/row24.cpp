// Exact moments of a 4 -> 2 reverse marginal: one fixed output position pair.
#define PURE_INT
#define AXIS_INCLUDE
#include "intersections.hpp"
using U64=uint64_t;
static B product[256][256];
static int rc[4][256];
static int M2[256][256];
static int R1[256][256],R0[256][256],revA[256][256],revZ[256][256],revW[256][256],revP[256][256];
static int root(int x){
    int y=int(std::cbrt(double(x))+.5);
    assert(y<=142&&y*y*y==x);
    return y;
}
static void wht(int (*v)[256]){
    for(int d=1;d<256;d*=2)for(int i=0;i<256;i+=2*d)
        for(int h=i;h<i+d;h++)for(int j=1;j<256;j++){
            int a=v[h][j],b=v[h+d][j];v[h][j]=a+b;v[h+d][j]=a-b;
        }
}
// E[x][aff(1/z)] = 1_{Tr(z/x)=0}+1_{z=x}; for E^2 take +3.
static void transform(int (*src)[256],int (*dst)[256],int extra){
    for(int i=1;i<=k;i++)for(int j=1;j<=k;j++)revZ[masks[i]][j]=src[i][j];
    for(int i=0;i<256;i++)revZ[0][i]=0;
    wht(revZ);
    for(int v=1;v<=k;v++)for(int j=1;j<=k;j++){
        int w=revZ[0][j]+revZ[v][j];assert(!(w&1));
        dst[j][aff(inv[v])]=w/2+extra*src[v][j];
    }
}
static void exact(int d){
    int count=0;
    for(int u=1;u<=k;u++)for(int v=1;v<=k;v++){
        int x[4];
        for(int h=0;h<4;h++)x[h]=product[mc(h,0)][u]^product[mc(h,d)][v];
        if(!(x[0]&&x[1]&&x[2]&&x[3]))continue;
        assert(!R0[x[2]][x[3]]);count++;
        R0[x[2]][x[3]]=x[0];R1[x[2]][x[3]]=x[1];
    }
    assert(count==k*(k-4));
    X fourth=0,powers=0;
    int low=100000,high=0,max2=0;
    for(int a=1;a<=k;a++){
        for(int i=1;i<=k;i++)for(int j=1;j<=k;j++){
            int x=R0[i][j],y=R1[i][j];
            revA[i][j]=E[x][1]*E[y][a];
        }
        for(int h:{1,3}){
            if(h==3)for(int i=1;i<=k;i++)for(int j=1;j<=k;j++)revA[i][j]*=revA[i][j];
            transform(revA,revW,h);transform(revW,revP,h);
            for(int i=1;i<=k;i++)for(int j=1;j<=k;j++){
                L z=revP[i][j];
                if(h==1){
                    L t=16*z-k*k;
                    low=std::min(low,int(z));high=std::max(high,int(z));
                    X v=(t<0?-t:t)+1;fourth+=v*v*v*v;
                }else{max2=std::max(max2,int(z));powers+=X(z)*z;}
            }
        }
    }
    printf("joint %d %d %d %d ",d,low,high,max2);emit(fourth);putchar(32);emit(powers);putchar(10);fflush(stdout);
    memset(R0,0,sizeof R0);memset(R1,0,sizeof R1);
}
static int triple(int n0){
    // Omit coordinate 3 and vary all labels on the other three.
    int best=0;
    for(int i=1;i<=k;i++){
        for(int v=0;v<n0;v++){
            int a=rc[0][v],b=rc[1][v],c=rc[2][v];
            for(int j=1;j<=k;j++)revA[c][j]=E[a][i]*E[b][j];
        }
        transform(revA,revW,1);
        for(int j=1;j<=k;j++)for(int z=1;z<=k;z++)best=std::max(best,revW[j][z]);
    }
    return best;
}
static void marg(int d){
    int n0=0;
    for(int v=1;v<=k;v++){
        int t[4];bool ok=true;
        for(int i=0;i<4;i++)if(!(t[i]=mc(i,0)^product[mc(i,d)][v]))ok=false;
        if(ok){for(int i=0;i<4;i++)rc[i][n0]=t[i];n0++;}
    }
    assert(n0==k-4);
    memset(revA,0,sizeof revA);int peak=triple(n0);
    U64 sums[5]={};sums[1]=U64(n0)*128*128*128*128;
    for(int h=0;h<n0;h++){
        B D[4][256];
        for(int i=0;i<4;i++)for(int j=h;j<n0;j++)D[i][j]=ratio[rc[i][h]][rc[i][j]];
        for(int j=h;j<n0;j++){
            U64 prod=1;
            for(int i=0;i<4;i++)prod*=T2[D[i][j]];
            sums[2]+=prod*(1+(j!=h));
            for(int u=j;u<n0;u++){
                int mult=h==u?1:(h==j||j==u?3:6);
                const int *r[4];
                prod=1;
                for(int i=0;i<4;i++){
                    r[i]=T4[D[i][j]][D[i][u]];
                    prod*=T3[D[i][j]][D[i][u]];
                }
                sums[3]+=prod*mult;
                for(int v=u;v<n0;v++){
                    int n=mult*4/(1+(u==v)+(j==v)+(h==v));
                    int t=r[0][D[0][v]]*r[1][D[1][v]]*r[2][D[2][v]]*r[3][D[3][v]];
                    sums[4]+=U64(t)*n;
                }
            }
        }
    }
    printf("marg %d %d",d,peak);
    for(int i=1;i<=4;i++){putchar(32);emit(sums[i]);}
    putchar(10);fflush(stdout);
}
int main(){
    prepare();
    for(int i=1;i<=k;i++){
        T2[i]=root(T2[i]);
        for(int j=1;j<=k;j++){
            product[i][j]=mul(i,j);T3[i][j]=root(T3[i][j]);
            for(int h=1;h<=k;h++)T4[i][j][h]=root(T4[i][j][h]);
        }
    }
    for(int d=1;d<=2;d++)exact(d);
    for(int d=1;d<=3;d++)marg(d);
}
