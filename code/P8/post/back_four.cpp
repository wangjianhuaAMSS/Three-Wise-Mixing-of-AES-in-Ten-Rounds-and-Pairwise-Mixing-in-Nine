// Direct fourth moment of a column from a one-byte active word.
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cassert>
#ifdef NDEBUG
#error assertions required
#endif
using L=uint64_t;
using U=__uint128_t;
constexpr int k=255;
static int C[k][k],P[4][k],R[k][k],F[k][k],pre[k][k];
static unsigned T[k][k][k];
static L total[k];
static unsigned D[k][k];static U lower[k];
static int read(){int v;assert(scanf("%d",&v)==1);return v;}
int main(){
 for(auto& r:C)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=1;i<=3;i++)for(int& v:P[i]){v=read();assert(v>=0&&v<k);}
 for(auto& r:R)for(int& v:r){v=read();assert(v>=0&&v<k);}
 for(auto& r:F)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=0;i<k;i++){
   int t[k];
   for(int j=i;j<k;j++){
      for(int z=0;z<k;z++)t[z]=F[0][z]*F[i][z]*F[j][z];
      for(int z=0;z<k;z++)D[i][j]+=t[z];D[j][i]=D[i][j];
      for(int u=j;u<k;u++){
         unsigned v=0;
         for(int z=0;z<k;z++)v+=t[z]*F[u][z];
         assert(v<(1u<<28));
         // b^3 sum D^4, denominator now 2^15.
         v=(v+511)>>9;
         T[i][j][u]=T[i][u][j]=T[u][i][j]=T[u][j][i]=T[j][i][u]=T[j][u][i]=v;
      }
   }
 }
 for(int i=0;i<k;i++){
   int pos[4][k];
   for(int m=1;m<=3;m++)for(int j=i;j<k;j++)pos[m][j]=R[P[m][i]][P[m][j]];
   for(int j=i;j<k;j++){
      for(int v=0;v<k;v++)for(int x=0;x<k;x++)pre[v][x]=C[v][x]*C[i][x]*C[j][x];
      for(int h=j;h<k;h++){
         const unsigned *ptr[4];
         for(int m=1;m<=3;m++)ptr[m]=T[pos[m][j]][pos[m][h]];
         U x1=D[pos[1][j]][pos[1][h]],x2=D[pos[2][j]][pos[2][h]],x3=D[pos[3][j]][pos[3][h]];
         U e=(x1*x1*x2*x3)>>48;
         for(int x=0;x<k;x++)lower[x]+=e*(i==h?1:(i==j||j==h)?3:6)*pre[h][x];
         L local[k]={};
         for(int t=h;t<k;t++){
            U a=ptr[1][pos[1][t]],b=ptr[2][pos[2][t]],c=ptr[3][pos[3][t]];
            L w=L((a*a*b*c+(U(1)<<48)-1)>>48);assert(w<=1u<<28);
            L mult=(i==t?1:(i==h||j==t)?4:(i==j&&h==t)?6:(i==j||j==h||h==t)?12:24);
            w*=mult;
            for(int x=0;x<k;x++)local[x]+=w*C[t][x];
         }
         for(int x=0;x<k;x++){
            assert(local[x]<(L(1)<<45));
            L add=local[x]*pre[h][x];
            assert(total[x]+add>=total[x]);
            total[x]+=add;
         }
      }
   }
 }
 for(int i=0;i<k;i++){assert(lower[i]>>8 < U(1)<<64);printf("%llu %llu\n",(unsigned long long)total[i], (unsigned long long)(lower[i]>>8));}
}
