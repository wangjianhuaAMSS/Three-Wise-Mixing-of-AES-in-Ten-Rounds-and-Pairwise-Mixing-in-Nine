// Rectangular mixed fourth moments summed over h shared coordinates.
#include <cstdint>
#include <cstdio>
#include <cassert>
#ifdef NDEBUG
#error assertions required
#endif
using U=__uint128_t;
using L=uint64_t;
constexpr int k=255;
static int C[k][k],P[4][k],R[k][k],F[k][k];
static unsigned T[k][k][k],D[k][k],G[4][k][k];
static L gram[k][k];
static U A[2][k][k],B[2][k][k],E[2][k];
static void wr(U x){if(x>=10)wr(x/10);putchar('0'+x%10);}
static int read(){int v;assert(scanf("%d",&v)==1);return v;}
struct V{L x,y,z;};
struct H{L t2,t3;};
V g(int i,int j){
    return {G[1][i][j],G[2][i][j],G[3][i][j]};
}
H sub(V p,V a,V b){
   U x=(a.x+b.x)<<14, y=(a.y+b.y)<<14,z=(a.z+b.z)<<14;
   // Average over which of the two repeated labels pairs with the third.
   // This function is evaluated separately on each choice below.
   U X=p.x,Y=p.y,Z=p.z;
   U t2=X*X*y*z+Y*Z*x*x+2*X*x*(Y*z+Z*y);
   U t3=X*X*(Y*z+Z*y)+2*X*Y*Z*x;
   return {L(t2>>56),L(t3>>56)};
}
H add(H a,H b){return {a.t2+b.t2,a.t3+b.t3};}
H pair(V p,V a,V b){
   U x=(a.x*b.x)<<3,y=(a.y*b.y)<<3,z=(a.z*b.z)<<3;
   U X=p.x,Y=p.y,Z=p.z;
   U t2=X*X*y*z+Y*Z*x*x+2*X*x*(Y*z+Z*y);
   U t3=X*X*(Y*z+Z*y)+2*X*Y*Z*x;
   return {L((t2+(U(1)<<40)-1)>>40),L((t3+(U(1)<<40)-1)>>40)};
}
void four(int i,int j,int h,int t,H w,L mult){
    L u=mult*gram[h][t],v=mult*gram[i][j];
    A[0][i][j]+=w.t2*u;A[1][i][j]+=w.t3*u;
    A[0][h][t]+=w.t2*v;A[1][h][t]+=w.t3*v;
}
void three(int i,int j,int h,H w,L mult){
   B[0][i][j]+=w.t2*mult*4096;B[1][i][j]+=w.t3*mult*4096;
   E[0][h]+=U(w.t2)*mult*gram[i][j];E[1][h]+=U(w.t3)*mult*gram[i][j];
}
int main(){
 for(auto& r:C)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=1;i<=3;i++)for(int& v:P[i]){v=read();assert(v>=0&&v<k);}
 for(auto& r:R)for(int& v:r){v=read();assert(v>=0&&v<k);}
 for(auto& r:F)for(int& v:r){v=read();assert(v>=0&&v<=64);}
 for(int i=0;i<k;i++)for(int j=0;j<k;j++){
     for(int z=0;z<k;z++){
        gram[i][j]+=C[i][z]*C[j][z];D[i][j]+=F[0][z]*F[i][z]*F[j][z];
        for(int m=1;m<=3;m++)G[m][i][j]+=C[z][P[m][i]]*C[z][P[m][j]];
     }
     assert(gram[i][j]<=64*4096&&D[i][j]<=64*64*4096);
     for(int m=1;m<=3;m++){assert(G[m][i][j]%1024==0);G[m][i][j]/=1024; assert(G[m][i][j]<=130);}
 }
 for(int i=0;i<k;i++){
   int t[k];
   for(int j=i;j<k;j++){
      for(int z=0;z<k;z++)t[z]=F[0][z]*F[i][z]*F[j][z];
      for(int u=j;u<k;u++){
         unsigned v=0;for(int z=0;z<k;z++)v+=t[z]*F[u][z];
         assert(v<(1u<<28));v=(v+511)>>9;
         T[i][j][u]=T[i][u][j]=T[u][i][j]=T[u][j][i]=T[j][i][u]=T[j][u][i]=v;
      }
   }
 }
 for(int i=0;i<k;i++){
   int pos[4][k];
   for(int m=1;m<=3;m++)for(int j=i;j<k;j++)pos[m][j]=R[P[m][i]][P[m][j]];
   for(int j=i;j<k;j++)for(int h=j;h<k;h++){
         const unsigned *ptr[4];
         for(int m=1;m<=3;m++)ptr[m]=T[pos[m][j]][pos[m][h]];
         V a=g(i,j),b=g(i,h),c=g(j,h);
         V p={D[pos[1][j]][pos[1][h]],D[pos[2][j]][pos[2][h]],D[pos[3][j]][pos[3][h]]};
         H A0=sub(p,a,{}),B0=sub(p,b,{}),C0=sub(p,c,{});
         L m=i==h?1:i==j||j==h?3:6;
         three(i,j,h,add(B0,C0),m);three(i,h,j,add(A0,C0),m);three(j,h,i,add(A0,B0),m);
         for(int t=h;t<k;t++){
            V s={ptr[1][pos[1][t]],ptr[2][pos[2][t]],ptr[3][pos[3][t]]};
            H X=pair(s,a,g(h,t)),Y=pair(s,b,g(j,t)),Z=pair(s,c,g(i,t));
            L mult=(i==t?1:(i==h||j==t)?4:(i==j&&h==t)?6:(i==j||j==h||h==t)?12:24);
            four(i,j,h,t,add(Y,Z),mult);four(i,h,j,t,add(X,Z),mult);four(i,t,j,h,add(X,Y),mult);
         }
   }
 }
 for(int h=0;h<=1;h++)for(int x=0;x<k;x++){
   U a=0,b=0,c=0;
   for(int i=0;i<k;i++){
      c+=E[h][i]*C[i][x];
      for(int j=i;j<k;j++){
         a+=A[h][i][j]*C[i][x]*C[j][x];
         b+=B[h][i][j]*C[i][x]*C[j][x];
      }
   }
   wr(a);putchar(' ');wr(b);putchar(' ');wr(c);putchar('\n');
 }
}
