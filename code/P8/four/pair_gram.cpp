#include <limits>
// Two-byte against two-byte Gram sums, with no floating point rounding.
// All matrix products below are products of nonnegative integers with final
// dot products below 2^53. The fallback uses a scalar integer dot product.
#ifndef PORTABLE
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#define main unused_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
#include <chrono>
#include <cmath>
using I=uint64_t;
using Clock=std::chrono::steady_clock;
constexpr int k=255,n=k*k,m=n*k;
constexpr I Q=I(1)<<52;
constexpr I unit=I(1)<<18;
struct Stats{
    I v3=0,v4=0,hi=0,v2=0;
    void add(I z) {
        const I h=z*z;
        v2+=h;
        v3+=h*z;
        v4+=h*h;
        hi=std::max(hi,z);
    }
};
int pairs[6][2]={{0,1},{1,2},{2,3},{3,0},{0,2},{1,3}};
int orbit[7][2]={{0,0},{0,1},{0,2},{0,4},{0,5},{4,4},{4,5}};
int gram[256][256];
B prod[256][256],Z[6][n][4];
alignas(64) double D[n],DT[n];
void tables() {
    init();
    for(int u=0;u<256;u++)for(int v=0;v<256;v++) {
        prod[u][v]=mul(u,v);
        for(int z=1;z<256;z++)gram[u][v]+=E[u][z]*E[v][z];
    }
    gram[0][0]=128*128;
    for(int u=1;u<256;u++)for(int v=1;v<256;v++) {
        assert(gram[u][v]==gram[1][prod[inv[u]][v]]);
        D[(u-1)*k+v-1]=DT[(v-1)*k+u-1]=E[u][v];
    }
    for(int h=0;h<6;h++)for(int s=0;s<n;s++)
        for(int j=0;j<4;j++)
            Z[h][s][j]=prod[mc(j,pairs[h][0])][s/k+1]^prod[mc(j,pairs[h][1])][s%k+1];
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
}

// A second, direct formula for selected test cases. No orbit compression,
// matrix product, or substitution of a fixed coordinate is used here.
I direct(int a,int b,int x,int y) {
    std::vector<std::pair<int,int>> L,R;
    for(int j=0;j<n;j++){
        int u=E[x/k+1][j/k+1]*E[x%k+1][j%k+1];
        int v=E[y/k+1][j/k+1]*E[y%k+1][j%k+1];
        if(u)L.emplace_back(j,u);
        if(v)R.emplace_back(j,v);
    }
    assert(L.size()==127*127 && R.size()==127*127);
    I sum=0;
    for(auto [u,s]:L)for(auto [v,t]:R)sum+=s*t*dot(a,b,u,v);
    return sum;
}
void fill(int a,int b,double *T){
    // Fix the second source input to 1, all other indices vary freely.
    for(int u=0;u<k;u++)for(int j=0;j<n;j++)T[u*n+j]=dot(a,b,u*k,j);
}
void start(const double *T,int from,int count,double *O){
    std::vector<double> R(count*n);
    for(int x=0;x<count;x++)for(int v=0;v<k;v++)for(int u=0;u<k;u++)
        R[(x*k+v)*k+u]=E[from+x+1][prod[v+1][u+1]];
    mat(count*k,n,R.data(),T,O);
}
void second(const double *O,double *R,double *F){
    for(int v=0;v<k;v++){
        int ix[255];
        for(int j=0;j<k;j++)ix[j]=prod[inv[v+1]][j+1]-1;
        for(int j=0;j<k;j++){
            auto y=O+v*n+ix[j]*k;
            auto r=R+v*n+j*k;
            for(int l=0;l<k;l++)r[l]=y[ix[l]];
        }
    }
    mat(k,n,D,R,F);
}
void third(const double *F,double *T,double *X){
    mat(k,k,D,F,T);
#ifndef PORTABLE
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,k,k,k,1,T,k,DT,k,0,X,k);
#else
    mat(k,k,T,DT,X);
#endif
}
void go(int a,int b,int limit,int batch,FILE *file) {
    auto clock=Clock::now();
    std::vector<double> T(m),R(m),F(m),X(n),O(batch*m);
    std::vector<Stats> left(n),right(n);
    fill(a,b,T.data());
    double t1=0,t2=0,t3=0,t4=0;
    auto since=[&](Clock::time_point &t){auto s=Clock::now();double d=std::chrono::duration<double>(s-t).count();t=s;return d;};
    auto t=Clock::now();
    for(int h=0;h<limit;h+=batch){
        int count=std::min(batch,limit-h);
        start(T.data(),h,count,O.data());
        t1+=since(t);
        for(int i=0;i<count;i++){
            second(O.data()+i*m,R.data(),F.data());
            t2+=since(t);
            for(int j=0;j<k;j++){
                int p=(h+i)*k+j;
                third(F.data()+j*n,R.data(),X.data());
                t3+=since(t);
                if((p==0 || p==n/2 || p==n-1)) {
                    int z=(p*13+a*257+b*3+2)%n;
                    assert(X[z]==double(direct(a,b,p,z)));
                }
                Stats s;
                for(int r=0;r<n;r++) {
                    I raw=I(X[r]);
                    assert(X[r]==double(raw) && raw<2*Q);
                    // |raw/2^52 - 2^32/(2^32-1)|. Replace the shift of
                    // 2^52/(2^32-1) by a one-unit outward interval.
                    I v=(raw>=Q+(1<<20)?raw-Q-(1<<20):Q+(1<<20)-raw)+1;
                    I z=(v+(I(1)<<34)-1)>>34;
                    assert(z<=2313);
                    s.add(z);
                    right[r].add(z);
                }
                left[p]=s;
                t4+=since(t);
            }
        }
        if((h+count)%32==0 || h+count==limit) {
            fprintf(stderr,"%d,%d %d/255, %.2fs (%.2f %.2f %.2f %.2f)\n",a,b,h+count,
                 std::chrono::duration<double>(Clock::now()-clock).count(),t1,t2,t3,t4);
        }
    }
    for(auto *side:{&left,&right})for(const auto &s:*side)
        fprintf(file,"%llu %llu %llu %llu\n",(unsigned long long)s.v2,(unsigned long long)s.v3,
            (unsigned long long)s.v4,(unsigned long long)s.hi);
}
int main(int argc,char **argv){
    tables();
    int lo=argc>1?atoi(argv[1]):0,hi=argc>2?atoi(argv[2]):7;
    int limit=argc>3?atoi(argv[3]):k,batch=argc>4?atoi(argv[4]):2;
    assert(0<=lo && lo<hi && hi<=7 && 0<limit && limit<=255 && batch>0 && batch<=8);
    for(int r=lo;r<hi;r++)go(orbit[r][0],orbit[r][1],limit,batch,stdout);
}
