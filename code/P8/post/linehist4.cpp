// Histogram for four draws, the first draw label normalized to 1.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <algorithm>
#ifdef NDEBUG
#error Assertions required
#endif
constexpr int k=255,N=65536;
static int C[k][k],tab[5][N+1];
static uint32_t t[k];
int main(){
    for(auto& r:C)for(int& x:r)assert(scanf("%d",&x)==1&&0<=x&&x<=64);
    for(int i=0;i<k;i++)for(int j=i;j<k;j++){
        for(int v=0;v<k;v++)t[v]=C[0][v]*C[i][v]*C[j][v];
        for(int l=j;l<k;l++){
            uint32_t g=0;
            for(int v=0;v<k;v++)g+=t[v]*C[l][v];
            assert(g<(1u<<28));
            unsigned v=(g+4095)>>12;
            assert(v<=N);
            int a[4]={0,i,j,l};
            int counts[4]={1,0,0,0},m=0;
            for(int z=1;z<4;z++){
                m+=a[z]!=a[z-1];
                counts[m]++;
            }
            int h=m==3?0:m==2?1:m==1?(counts[0]==2?3:2):4;
            int f=i==l?1:(i==j||j==l)?3:6;
            tab[h][v]+=f;
        }
    }
    for(int i=0;i<5;i++)for(int j=0;j<=N;j++)if(tab[i][j])printf("%d %d %d\n",i,j,tab[i][j]);
}
