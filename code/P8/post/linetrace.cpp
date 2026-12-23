// Aggregated integer power sums for all weight-five rectangles.
// Each shortened line is represented by its nonzero input coefficients.
#define main unused_local_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using U=__uint128_t;
using S=uint16_t;
using L=uint64_t;
alignas(64) S DD[256][256], T4[256][256][256],T3[256][256],T2[256];
B ratio[256][256],comp[256];
void write(U x){
    if(x>=10)write(x/10);
    putchar('0'+int(x%10));
}
static void tables(){
    init();
    for(int i=1;i<=255;i++)comp[aff(i)]=i;
    for(int i=1;i<=255;i++)for(int j=1;j<=255;j++){
        DD[i][j]=E[i][aff(j)];ratio[i][j]=mul(inv[i],j);
        assert(DD[i][j]==DD[1][mul(i,j)] || i>1);
    }
    for(int i=1;i<=255;i++)for(int j=1;j<=255;j++)
        assert(DD[i][j]==DD[j][i] && DD[i][j]==DD[1][mul(i,j)]);
    for(int i=1;i<=255;i++){
        for(int y=1;y<=255;y++)T2[i]+=DD[1][y]*DD[i][y];
        for(int j=i;j<=255;j++){
            S z[256]={};
            for(int y=1;y<=255;y++)T3[i][j]+=(z[y]=DD[1][y]*DD[i][y]*DD[j][y]);
            T3[j][i]=T3[i][j];
            for(int k=j;k<=255;k++){
                int s=0;
                for(int y=1;y<=255;y++)s+=z[y]*DD[k][y];
                assert(s<=142);
                T4[i][j][k]=T4[i][k][j]=T4[j][i][k]=T4[j][k][i]=T4[k][j][i]=T4[k][i][j]=s;
            }
        }
    }
}
template<int a>void run(){
    B R[5][256]={};
    U sum2=0,sum3=0,sum4=0;
    for(int i=0;i<a;i++){
        int v=0;assert(scanf("%d",&v)==1 && v>0 && v<256);
        for(int j=1;j<=255;j++)R[i][j]=comp[mul(v,j)];
    }
    for(int i=a;i<5;i++)for(int j=1;j<=255;j++)R[i][j]=j;
    for(int i=1;i<=255;i++){
        B X[5][256];
        for(int h=0;h<5;h++)for(int j=i;j<=255;j++)X[h][j]=ratio[R[h][i]][R[h][j]];
        L part2=0,part3=0;U part4=0;
        for(int j=i;j<=255;j++){
            L t=1;
            for(int h=0;h<5;h++)t*=T2[X[h][j]];
            part2+=t*(1+(i!=j));
            L fourth=0;
            for(int k=j;k<=255;k++){
                L y=1;const S *B0[5];
                for(int h=0;h<5;h++){
                    y*=T3[X[h][j]][X[h][k]];
                    B0[h]=T4[X[h][j]][X[h][k]];
                }
                part3+=y*(i==k?1:i==j||j==k?3:6);
                for(int l=k;l<=255;l++){
                    L r=1;
                    for(int h=0;h<5;h++)r*=B0[h][X[h][l]];
                    int m=(i==l?1:(i==k||j==l)?4:(i==j&&k==l)?6:(i==j||j==k||k==l)?12:24);
                    fourth+=m*r;
                }
            }
            part4+=fourth;
        }
        sum2+=part2;sum3+=part3;sum4+=part4;
    }
    write(sum2);putchar(' ');write(sum3);putchar(' ');write(sum4);putchar('\n');
    fflush(stdout);
}
int main(){
    tables();
    int a;
    while(scanf("%d",&a)==1){
        switch(a){
            case 1:run<1>();break;
            case 2:run<2>();break;
            case 3:run<3>();break;
            case 4:run<4>();break;
            default:assert(false);
        }
    }
}
