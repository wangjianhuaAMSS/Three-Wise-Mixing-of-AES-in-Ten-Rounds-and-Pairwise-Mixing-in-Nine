// Ordered support-pair row moments. On the exceptional 4*255 rows
// perform all four contractions, on the remaining rows use a mean and variance.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifndef PORTABLE
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
#ifdef NDEBUG
#error Assertions are necessary
#endif
using I=int64_t;
using Wide=__int128_t;
using U=uint8_t;
using Clock=std::chrono::steady_clock;
constexpr int k=255,n=k*k,m=n*k;
constexpr I grid=I(1)<<25,unit=I(1)<<48,B=4096;
int p[k][k],G[256][256],tag[6][n];
U pos[6][4][n];
int hot[n],special[4*k];
alignas(64) double D[n],E[n];
alignas(64) double X[m],Y[m];
I total[m],square[m];
int32_t rare[4*k*n];
constexpr int list[]={1,3,7,15,31,63,127,255};
constexpr int results=4+3*8;
struct Max {
    Wide value[results]={};
    void update(const Wide *rows, I *peak){
        for(int i=0;i<4;i++)value[i]=std::max(value[i],rows[i]);
        std::sort(peak,peak+k,std::greater<I>());
        int r=4,previous=0;
        Wide s[3]={};
        for(int count:list){
            for(int i=previous;i<count;i++){
                Wide t=peak[i];
                for(int j=0;j<3;j++)s[j]+=t,t*=peak[i];
            }
            for(auto j:s){value[r]=std::max(j,value[r]);r++;}
            previous=count;
        }
        assert(r==results);
    }
};
int read(int l,int h){int x;assert(scanf("%d",&x)==1&&l<=x&&x<=h);return x;}
void emit(Wide v){assert(v>=0);if(v>=10)emit(v/10);putchar('0'+v%10);}
void load(){
    for(int i=0;i<k;i++)for(int j=0;j<k;j++){
        p[i][j]=read(0,64);
        D[i*k+j]=E[j*k+i]=p[i][j];
    }
    for(int u=1;u<=k;u++)for(int v=1;v<=k;v++){
        I z=0;
        for(int a=0;a<k;a++)z+=p[a][u-1]*p[a][v-1];
        assert(z%1024==0&&z<=130*1024);
        G[u][v]=int(z/1024);
    }
    G[0][0]=16384;
    for(auto &support:pos)for(auto &row:support)for(auto &x:row)x=read(0,255);
    for(auto &support:tag)for(auto &x:support)x=read(-1,3);
}
inline I mag(I z){return z<0?-z:z;}
inline I rnd(I z,I d){return z>=0?(z+d/2)/d:-((-z+d/2)/d);}
inline I divup(I z,I d){assert(z>=0);return (z+d-1)/d;}
void mat(int rows,int cols,const double *A,const double *B,double *Z){
#ifndef PORTABLE
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,cols,k,1,A,k,B,cols,0,Z,cols);
#else
    for(int i=0;i<rows;i++)for(int j=0;j<cols;j++){
        I v=0;
        for(int u=0;u<k;u++)v+=I(A[i*k+u])*I(B[u*cols+j]);
        assert(mag(v)<(I(1)<<53));Z[i*cols+j]=double(v);
    }
#endif
}
I root(I z){
    assert(z>=0);
    I d=I(std::sqrt(double(z)))+1;
    assert(d>0&&d<2*grid&&d*d>=z);
    return d;
}
void atoms(int t,int s,int a,int offset){
    auto &v=pos[t];
    for(int j=0;j<k;j++){
        const int *h[4];
        for(int p=0;p<4;p++)h[p]=G[pos[s][p][a*k+j]];
        double *row=X+n*j;
        for(int i=0;i<n;i++){
            I u=I(h[0][v[0][i]]-offset)*(h[1][v[1][i]]-offset);
            I w=I(h[2][v[2][i]]-offset)*(h[3][v[3][i]]-offset);
            row[i]=double(u*w);
        }
    }
    mat(n,k,X,D,Y);
    for(int j=0;j<k;j++)mat(k,k,E,Y+j*n,X+j*n);
}
void partial(int t,int s,int offset){
    int count=0;
    for(int i=0;i<n;i++){
        if(tag[t][i]<0)hot[i]=-1;
        else{assert(count<4*k);hot[i]=count;special[count++]=i;}
    }
    assert(count==4*k);
    std::fill_n(total,m,I(0));
    std::fill_n(square,m,I(0));
    I bias=offset?unit/(offset==56?4096:256):unit+65536;
    auto tic=Clock::now();
    for(int a=0;a<k;a++){
        atoms(t,s,a,offset);
        for(int j=0;j<m;j++){
            I v=I(X[j]);
            assert(mag(v)<=18*unit&&double(v)==X[j]);
            X[j]=double(rnd(v-bias,unit/grid));
        }
        mat(k,n,E,X,Y);
        for(int j=0;j<k;j++){
            for(int u=0;u<n;u++){
                I i=j*n+u,v=I(Y[i]);
                assert(double(v)==Y[i]&&mag(v)<2*grid*B);
                I z=rnd(v,B);
                total[i]+=z;square[i]+=z*z;
            }
            for(int h=0;h<count;h++)
                rare[(h*k+a)*k+j]=int32_t(rnd(I(Y[j*n+special[h]]),B));
        }
        if(a%64==63||a==k-1){
            double elapsed=std::chrono::duration<double>(Clock::now()-tic).count();
            fprintf(stderr,"%d %d %d %d/255, %.1fs\n",offset,t,s,a+1,elapsed);
        }
    }
}
void solve(int t,int s,int offset,I coeff){
    partial(t,s,offset);
    int err=offset==56?4:offset==48?3:2;
    Max maxima[2];
    for(int i=0;i<n;i++){
        if(hot[i]>=0)continue;
        I peak[k];Wide sum[4]={};
        for(int j=0;j<k;j++){
            int ix=j*n+i;
            I u=total[ix],v=square[ix];
            I d=root(v-I(Wide(u)*u/k))+16*err;
            assert(d<grid);
            I mu=divup(mag(u),k)+err;
            I w=mu+divup(66432*d,1048576);
            peak[j]=w;
            I var=divup(324*d*d,65536);
            assert(0<=w&&w<grid/16&&0<=var&&var<grid*grid);
            Wide e=mu,s=var,r=w;
            sum[0]+=k*e+root(I(k*var));
            sum[1]+=k*e*e+s;
            sum[2]+=k*e*e*e+s*(r+2*e);
            sum[3]+=k*e*e*e*e+s*(r*r+2*r*e+3*e*e);
        }
        maxima[0].update(sum,peak);
    }
    for(int h=0;h<4*k;h++){
        I peak[k]={};Wide sum[4]={};
        for(int j=0;j<n;j++)X[j]=double(rare[h*n+j]);
        mat(k,k,E,X,Y);
        for(int j=0;j<n;j++){
            I v=I(Y[j]);assert(double(v)==Y[j]&&mag(v)<2*B*grid);
            I sub=tag[t][special[h]]==tag[s][j]?coeff:0;
            I w=mag(rnd(v,B)-sub)+err+1;
            assert(w<grid/16);
            peak[j%k]=std::max(peak[j%k],w);
            Wide z=w;
            for(int r=0;r<4;r++){sum[r]+=z;if(r<3)z*=w;}
        }
        maxima[1].update(sum,peak);
    }
    for(int j=0;j<2;j++){
        printf("%d %d %d %d",offset,t,s,j);
        for(Wide x:maxima[j].value){putchar(' ');emit(x);}
        puts("");fflush(stdout);
    }
}
int main(int argc,char **argv){
    load();
    for(int i=1;i<argc;i++){
        int o=std::atoi(argv[i]),t=o%100/10,s=o%10;
        int z=o/100;
        assert((z==0||z==48||z==56)&&t<6&&s<6);
        solve(t,s,z,z?0:read(1,grid));
    }
}

