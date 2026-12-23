// The three grids bound all columns, all marked columns and those marked at the current position.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>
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
using Big=__int128_t;
constexpr int k=255,n=k*k,sz=96;
static int32_t prob[6][4][3];
static int C[6][5][k][k];
static double grid[3][n][k];
static I tot[3],peaks[3];
static I per(int j,int h,I p,I r){
    auto &A=prob[j][h];
    I v=(p>16*n?p-16*n:16*n-p)+1;
    Big t=Big(A[0])*v*v+Big(A[1])*p*p+Big(A[2])*r;
    assert(t>0&&t<(Big(1)<<100));
    return I((t+(Big(1)<<46)-1)>>46);
}
static void generate(){
    for(int a=0;a<k;a++)for(int b=0;b<k;b++){
        int T[6][k];
        for(int j=0;j<6;j++)for(int u=0;u<k;u++)T[j][u]=C[j][0][a][u]*C[j][1][b][u];
        for(int c=0;c<k;c++){
            I s[3]={};
            for(int j=0;j<6;j++){
                I p=0,r=0;
                for(int u=0;u<k;u++){
                    int x=T[j][u]*C[j][2][c][u];
                    p+=x;r+=I(x)*x;
                }
                I g=min(per(j,0,p,r),per(j,1,p,r));
                I h=min(g,per(j,2,p,r));
                s[0]+=g;s[1]+=h;s[2]+=min(h,per(j,3,p,r));
            }
            for(int i=0;i<3;i++){
                assert(0<s[i]&&s[i]<(1<<20));
                grid[i][a*k+b][c]=s[i];tot[i]+=s[i];peaks[i]=max(peaks[i],s[i]);
            }
        }
    }
}
static double A[sz][k],T[sz][n];
static I K[6][k],G[6][k][k];
static void project(int h,bool single){
    vector<pair<int,int>> idx;
    for(int i=0;i<k;i++)for(int j=single?i:0;j<=i;j++)idx.emplace_back(i,j);
    for(int l=0;l<(int)idx.size();l+=sz){
        int m=min(sz,(int)idx.size()-l);
        for(int r=0;r<m;r++){
            auto [i,j]=idx[l+r];
            for(int a=0;a<k;a++)A[r][a]=C[0][2][a][i]*(single?1:C[0][2][a][j]);
        }
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1,A[0],k,grid[h][0],k,0,T[0],n);
        for(int r=0;r<m;r++){
            auto [i,j]=idx[l+r];
            int W[n];
            if(single){
                for(int p=0;p<n;p++)assert(T[r][p]>=0&&T[r][p]<(1ull<<32));
            }
            if(!single)for(int p=0;p<n;p++)W[p]=int((I(T[r][p])+8191)>>13);
            // Keep the full linear term separately. Rounding it upward is not permitted.
            for(int u=0;u<6;u++){
                int X[2][k];
                for(int a=0;a<2;a++)for(int b=0;b<k;b++)
                    X[a][b]=C[u][a][b][i]*(single?1:C[u][a][b][j]);
                I t=0;
                if(single){
                    for(int a=0;a<k;a++){
                        I s=0;
                        for(int b=0;b<k;b++)s+=I(T[r][a*k+b])*X[1][b];
                        t+=s*X[0][a];
                    }
                    assert(t>=0&&t<(I(1)<<56));
                    K[u][i]=t;
                }else{
                    for(int a=0;a<k;a++){
                        I s=0;
                        for(int b=0;b<k;b++)s+=I(W[a*k+b])*X[1][b];
                        t+=s*X[0][a];
                    }
                    assert(t>=0&&t<(I(1)<<61));
                    G[u][i][j]=G[u][j][i]=(t+8191)>>13;
                }
            }
        }
    }
}
static void finish(int h){
    I result[6][k][k];
    for(int s=0;s<6;s++)for(int x=0;x<k;x++)for(int y=0;y<k;y++){
        int p[k],total=0;
        for(int i=0;i<k;i++){
            p[i]=C[s][3][i][x]*C[s][4][i][y];
            total+=p[i];
        }
        assert(total<=520*256);
        Big z=0;
        for(int i=0;i<k;i++){
            Big v=0;
            for(int j=0;j<k;j++)v+=Big(G[s][i][j])*p[j];
            z+=Big(p[i])*(v-Big(8)*K[s][i]);
        }
        // Add a uniform allowance 2^-30 times the total grid for sigma^2-1.
        z+=Big(tot[h])*((Big(1)<<30)+1);
        assert(z>0&&z<(Big(1)<<90));
        result[s][x][y]=I((z+(Big(1)<<30)-1)>>30);
    }
    assert(fwrite(result,sizeof(I),6*n,stdout)==6*n);
}
int main(){
    assert(fread(prob,sizeof(int32_t),72,stdin)==72);
    for(auto& g:C)for(auto& T:g)for(auto& r:T)for(int& a:r){
        a=getchar();assert(0<=a&&a<=64);
    }
    assert(getchar()==EOF);
    for(int s=0;s<6;s++)for(int i=0;i<k;i++)for(int j=0;j<k;j++)assert(C[s][2][i][j]==C[0][2][i][j]);
    generate();
    assert(fwrite(peaks,sizeof(I),3,stdout)==3);
    for(int h=0;h<3;h++){
        fprintf(stderr,"projection %d, total %lld\n",h,(long long)tot[h]);
        project(h,true);project(h,false);finish(h);
    }
}
