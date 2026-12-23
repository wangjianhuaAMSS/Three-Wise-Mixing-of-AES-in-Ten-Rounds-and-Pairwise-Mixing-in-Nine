// Exact action on all six input supports for one fixed missing output position.
// Generator. Default uses binary64 only for exact sums of integer products.
#define PURE_INT
#define AXIS_INCLUDE
#include "intersections.hpp"
#ifndef PORTABLE
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif
constexpr int nr=129,chunkM=16;
static_assert(n==k*nr,"orbit dimensions");
constexpr L scale=65536;
static B mult[256][256],sl[nr],alpha[6][3],rel[6][6][3];
static int id[256][256];
struct Vec{L v[2];};
struct Large{X v[2];};
static Vec weights[6][k*k],Z0[6][n+1];
static Large rows[6][n+1],out[6][k*k];
static int prob[6];
static void setup(){
    prepare();
    for(int u=1;u<=k;u++)for(int v=1;v<=k;v++)mult[u][v]=mul(u,v);
    int nm=0;
    for(int v=1;v<=k;v++)if(v<=inv[v])sl[nm++]=v;
    assert(nm==nr-1);sl[nm++]=0;
    for(int m=0;m<nr;m++)for(int u=1;u<=k;u++){
        int v=mult[u][sl[m]];
        id[u][v]=id[v][u]=m*k+u-1;
    }
    for(int j=0;j<6;j++){
        int a=j%4,b=(a+1+(j>=4))%4;
        prob[j]=mul(mc(0,a),inv[mc(0,b)]);
        for(int i=1;i<=3;i++){
            int z=alpha[j][i-1]=mc(i,a)^mul(mc(i,b),prob[j]);
            assert(z);
        }
    }
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)for(int r=0;r<3;r++)
        rel[i][j][r]=mul(alpha[j][r],inv[alpha[i][r]]);
}
template<bool back> static void sparse13(int j){
    int c=prob[j];
    for(int a=1;a<=k;a++)for(int b=1;b<=k;b++){
        int x=(a-1)*k+b-1;
        auto add=[&](int n0,int v){
            for(int e=0;e<2;e++){
                if constexpr(back)out[j][x].v[e]+=rows[j][n0].v[e]*v;
                else Z0[j][n0].v[e]+=weights[j][x].v[e]*v;
            }
        };
        add(n,64);
        int p=0,ix[256],d[256],total=0;
        for(int u=1;u<=k;u++){
            int r=E[a][u]*E[b][mult[c][u]];
            if(!r)continue;
            ix[p]=u;d[p++]=r;total+=r;
            add(id[u][0],-16*r);
        }
        assert(total<=130);
        for(int u=0;u<p;u++)for(int v=u;v<p;v++)
            add(id[ix[u]][ix[v]],(u==v?1:2)*d[u]*d[v]);
    }
}
static int avg(int m){return sl[m]?third(T2[sl[m]]):third(128);}
static int kernel(int a,int u,int v){
    if(!a)return v?T3[u][v]:T2[u];
    return v?T4[a][u][v]:T3[a][u];
}
// Undo the cube in the inherited kernel. Each output coordinate now has its own slope.
static int exact_root(int v){
    int a=int(std::cbrt(double(v))+0.5);
    assert(a>=0&&a<=142&&third(a)==v);
    return a;
}
static void undo(){
    for(int a=1;a<=k;a++){
        T2[a]=exact_root(T2[a]);
        for(int b=1;b<=k;b++){
            T3[a][b]=exact_root(T3[a][b]);
            for(int c=1;c<=k;c++)T4[a][b][c]=exact_root(T4[a][b][c]);
        }
    }
}
static double mat[6*nr*chunkM*k],w[chunkM*k*k*4],res[6*nr*k*4];
static void product13(int src){
    auto &z=Z0[src];
    memset(res,0,sizeof res);
    const int height=6*nr,width=4*k;
    for(int mi=0;mi<nr;mi+=chunkM){
        int m=std::min(chunkM,nr-mi);
        int length=m*k;
        for(int b=0;b<m;b++)for(int v=1;v<=k;v++)for(int u=1;u<=k;u++){
            int col=(mi+b)*k+mult[u][v]-1;
            for(int e=0;e<2;e++){
                L t=z[col].v[e];assert(t>-(1LL<<32)&&t<(1LL<<32));
                int p=(b*k+v-1)*width+4*(u-1)+2*e;
                w[p]=t%scale;w[p+1]=t/scale;
            }
        }
        for(int dst=0;dst<6;dst++){
            auto ratio=rel[dst][src];
            for(int h=0;h<nr;h++)for(int b=0;b<m;b++)for(int v=1;v<=k;v++){
                int val=1;
                for(int r=0;r<3;r++){
                    int y=mult[ratio[r]][v];
                    val*=kernel(sl[h],y,mult[y][sl[mi+b]]);
                }
                mat[(dst*nr+h)*length+b*k+v-1]=val;
            }
        }
#ifndef PORTABLE
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,height,width,length,1,mat,length,w,width,1,res,width);
#else
        for(int i=0;i<height;i++)for(int j=0;j<length;j++){
            auto val=L(mat[i*length+j]);
            for(int h=0;h<width;h++)res[i*width+h]+=val*L(w[j*width+h]);
        }
#endif
    }
    for(int e=0;e<2;e++){
        X base=X(z[n].v[e])*third(k);
        for(int j=0;j<n;j++)base+=X(z[j].v[e])*avg(j/k);
        for(int dst=0;dst<6;dst++){
            rows[dst][n].v[e]+=base;
            for(int h=0;h<nr;h++)for(int u=0;u<k;u++){
                auto p=res+(dst*nr+h)*width+4*u+2*e;
                assert(L(p[0])==p[0]&&L(p[1])==p[1]);
                rows[dst][h*k+u].v[e]+=L(p[0])+X(scale)*L(p[1])+X(avg(h))*z[n].v[e];
            }
        }
    }
}
int main(){
    setup();
    for(auto& group:weights)for(auto& vec:group)for(auto& z:vec.v){
        long long x;
        assert(scanf("%lld",&x)==1&&x>0&&x<(1<<14));
        z=x;
    }
    for(int i=0;i<6;i++)sparse13<false>(i);
    undo();
    for(int i=0;i<6;i++){
        auto t=std::chrono::steady_clock::now();
        product13(i);
        fprintf(stderr,"support %d %.2f s\n",i,std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count());
    }
    for(int i=0;i<6;i++)sparse13<true>(i);
    for(int j=0;j<6;j++)for(int x=0;x<k*k;x++){
        // q times M^T M applied to 1 and to a column weight on the 2^-20 grid.
        for(int e=0;e<2;e++){
            X t=out[j][x].v[e];assert(t>0);
            int shift=4+20*e;
            X w=(t+(X(1)<<shift)-1)>>shift;
            assert(w<(X(1)<<62));
            emit(w);putchar(e?'\n':' ');
        }
    }
}
