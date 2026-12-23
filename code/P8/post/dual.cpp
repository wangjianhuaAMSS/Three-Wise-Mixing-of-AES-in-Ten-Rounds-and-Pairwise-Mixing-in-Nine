// D2 against D2 for the forward dual. Every dgemm multiplies
// nonnegative integers and every dot product is <2^53. After
// each dot product divide by 4096, rounding down explicitly.
#define main unused_gram_main
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <chrono>
#ifndef PORTABLE
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#undef main
using I=uint64_t;
using B=uint8_t;
constexpr int k=255,n=k*k,m=k*n;
using Clock=std::chrono::steady_clock;
constexpr I scale=I(1)<<24;
struct Stats{
    I v2=0,v3=0,v4=0,hi=0;
    void add(I z) {
        const I h=z*z;
        v2+=h;v3+=h*z;v4+=h*h;hi=std::max(hi,z);
    }
    void maxima(const Stats &s) {
        v2=std::max(v2,s.v2);v3=std::max(v3,s.v3);
        v4=std::max(v4,s.v4);hi=std::max(hi,s.hi);
    }
};
int pairs[6][2]={{0,1},{1,2},{2,3},{3,0},{0,2},{1,3}};
int orbit[7][2]={{0,0},{0,1},{0,2},{0,4},{0,5},{4,4},{4,5}};
int gram[256][256],L[4][4],E[256][256],inv[256];
B prod[256][256],Z[6][n][4];
alignas(64) double D[n],DT[n];
int readint(){
    int x;int status=scanf("%d",&x);assert(status==1);return x;
}
void tables() {
    for(auto &r:L)for(auto &x:r)x=readint();
    for(auto &r:prod)for(auto &x:r)x=readint();
    for(int x=1;x<=k;x++)for(int y=1;y<=k;y++){
        E[x][y]=readint();
        D[(x-1)*k+y-1]=DT[(y-1)*k+x-1]=E[x][y];
        if(prod[x][y]==1)inv[x]=y;
    }
    gram[0][0]=16384;
    for(int u=1;u<=k;u++)for(int v=1;v<=k;v++){
        int g=0;
        for(int z=1;z<=k;z++)g+=E[u][z]*E[v][z];
        assert(g%1024==0 && g<=130*1024);
        gram[u][v]=g/1024;
        assert(gram[u][v]==gram[1][prod[inv[u]][v]] || u==1);
    }
    for(int h=0;h<6;h++)for(int s=0;s<n;s++)for(int j=0;j<4;j++)
        Z[h][s][j]=prod[L[j][pairs[h][0]]][s/k+1]^prod[L[j][pairs[h][1]]][s%k+1];
}
inline I dot(int a,int b,int x,int y) {
    I p=1;
    for(int j=0;j<4;j++)p*=gram[Z[a][x][j]][Z[b][y][j]];
    return p;
}
void mat(int rows,int cols,const double *A,const double *R,double *T){
#ifndef PORTABLE
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,cols,k,1,A,k,R,cols,0,T,cols);
#else
    for(int i=0;i<rows;i++)for(int j=0;j<cols;j++){
        I p=0;for(int u=0;u<k;u++)p+=I(A[i*k+u])*I(R[u*cols+j]);
        assert(p<(I(1)<<53));T[i*cols+j]=p;
    }
#endif
    for(int i=0;i<rows*cols;i++)T[i]=std::floor(T[i]*(1.0/4096));
}
void go(int a,int b,int batch) {
    auto clock=Clock::now();
    std::vector<double> T(m),R(m),F(m),X(n),O(batch*m);
    std::vector<Stats> right(n);
    Stats left,other;
    for(int u=0;u<k;u++)for(int j=0;j<n;j++)T[u*n+j]=dot(a,b,u*k,j);
    std::vector<double> weight(batch*n);
    for(int h=0;h<k;h+=batch){
        int count=std::min(batch,k-h);
        for(int x=0;x<count;x++)for(int v=0;v<k;v++)for(int u=0;u<k;u++)
            weight[(x*k+v)*k+u]=E[h+x+1][prod[v+1][u+1]];
        mat(count*k,n,weight.data(),T.data(),O.data());
        for(int i=0;i<count;i++){
            for(int v=0;v<k;v++){
                int ix[255];
                for(int j=0;j<k;j++)ix[j]=prod[inv[v+1]][j+1]-1;
                for(int j=0;j<k;j++){
                    auto y=O.data()+i*m+v*n+ix[j]*k;
                    auto r=R.data()+v*n+j*k;
                    for(int l=0;l<k;l++)r[l]=y[ix[l]];
                }
            }
            mat(k,n,D,R.data(),F.data());
            for(int j=0;j<k;j++){
                mat(k,k,D,F.data()+j*n,R.data());
                mat(k,k,R.data(),DT,X.data());
                Stats s;
                for(int r=0;r<n;r++) {
                    I raw=I(X[r]);
                    assert(X[r]==double(raw) && raw<2*scale);
                    I v=(raw>=scale?raw-scale:scale-raw)+5;
                    I z=(v+63)>>6;
                    assert(z<=2960);
                    s.add(z);
                    right[r].add(z);
                }
                left.maxima(s);
            }
        }
        if((h+count)%64==0 || h+count==k)
            fprintf(stderr,"%d,%d %d/255, %.2fs\n",a,b,h+count,
                 std::chrono::duration<double>(Clock::now()-clock).count());
    }
    for(auto &s:right)other.maxima(s);
    for(auto s:{left,other})
        printf("%d %d %llu %llu %llu %llu\n",a,b,(unsigned long long)s.v2,(unsigned long long)s.v3,
            (unsigned long long)s.v4,(unsigned long long)s.hi);
    fflush(stdout);
}
int main(int argc,char **argv){
    tables();
    int lo=argc>1?atoi(argv[1]):0,hi=argc>2?atoi(argv[2]):7;
    assert(0<=lo && lo<hi && hi<=7);
    for(int r=lo;r<hi;r++)go(orbit[r][0],orbit[r][1],2);
}
