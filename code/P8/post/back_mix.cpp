// Sum the mixed fourth powers over other labels on a common input byte.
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
static int C[k][k],P[4][k],R[k][k],F[k][k];
static unsigned T[k][k][k];
static L gram[k][k],triple[k][k];
static U mix[k][k],str[k][k],trs[k];
static void wr(U x){if(x>=10)wr(x/10);putchar('0'+x%10);}
static void update(U table[k][k],int i,int j,U value){
  table[i][j]+=value;
}

static int read(){int v;assert(scanf("%d",&v)==1);return v;}
int main(){
 for(auto& r:C)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=1;i<=3;i++)for(int& v:P[i]){v=read();assert(v>=0&&v<k);}
 for(auto& r:R)for(int& v:r){v=read();assert(v>=0&&v<k);}
 for(auto& r:F)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=0;i<k;i++)for(int j=0;j<k;j++){
     for(int z=0;z<k;z++){
        gram[i][j]+=C[i][z]*C[j][z];
        triple[i][j]+=F[0][z]*F[i][z]*F[j][z];
     }
     assert(gram[i][j]<=64*4096&&triple[i][j]<=64*64*4096);
 }
 for(int i=0;i<k;i++){
   int t[k];
   for(int j=i;j<k;j++){
      for(int z=0;z<k;z++)t[z]=F[0][z]*F[i][z]*F[j][z];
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

      for(int h=j;h<k;h++){
         const unsigned *ptr[4];
         for(int m=1;m<=3;m++)ptr[m]=T[pos[m][j]][pos[m][h]];
         {
            U a=triple[pos[1][j]][pos[1][h]],b=triple[pos[2][j]][pos[2][h]],c=triple[pos[3][j]][pos[3][h]];
            U w=(a*a*b*c)>>64; // round down to 2^-16
            w*=i==h?1:i==j||j==h?3:6;
            update(str,i,j,w*4096);update(str,i,h,w*4096);update(str,j,h,w*4096);
            trs[i]+=w*gram[j][h];trs[j]+=w*gram[i][h];trs[h]+=w*gram[i][j];
         }
         for(int t=h;t<k;t++){
            U a=ptr[1][pos[1][t]],b=ptr[2][pos[2][t]],c=ptr[3][pos[3][t]];
            L w=L((a*a*b*c+(U(1)<<48)-1)>>48);assert(w<=1u<<28);
            L mult=(i==t?1:(i==h||j==t)?4:(i==j&&h==t)?6:(i==j||j==h||h==t)?12:24);
            w*=mult;
            update(mix,i,j,w*gram[h][t]);update(mix,i,h,w*gram[j][t]);update(mix,i,t,w*gram[j][h]);
            update(mix,j,h,w*gram[i][t]);update(mix,j,t,w*gram[i][h]);update(mix,h,t,w*gram[i][j]);
         }
      }
   }
 }
 for(int x=0;x<k;x++){
   U a=0,b=0,c=0;
   for(int i=0;i<k;i++){
      c+=trs[i]*C[i][x];
      for(int j=i;j<k;j++){
         a+=mix[i][j]*C[i][x]*C[j][x];
         b+=str[i][j]*C[i][x]*C[j][x];
      }
   }
   wr(a);putchar(' ');wr(b);putchar(' ');wr(c);putchar('\n');
 }
}
