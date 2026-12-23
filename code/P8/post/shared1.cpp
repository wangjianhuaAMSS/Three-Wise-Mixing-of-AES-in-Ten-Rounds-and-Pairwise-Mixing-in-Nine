// Conditional products on h shared coordinates. Output all five unnormalized row sums.
#define main unused_local_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using U=__uint128_t;
using L=uint64_t;
static uint16_t T4[256][256][256],T3[256][256],T2[256][256],A[256][256];
static B R[256][256];
U total[5][6][256];
void emit(U x){if(x>=10)emit(x/10);putchar('0'+x%10);}
void fill(){
    for(int i=1;i<256;i++)for(int j=1;j<256;j++){
        R[i][j]=mul(inv[i],j);
        for(int u=1;u<256;u++){
            T2[i][j]+=E[i][u]*E[j][u];
            A[i][j]+=E[u][i]*E[u][j];
        }
        assert(T2[i][j]<=130 && A[i][j]<=130);
    }
    for(int i=1;i<256;i++)for(int j=i;j<256;j++){
        int a[256]={};
        for(int y=1;y<256;y++)T3[i][j]+=(a[y]=E[1][y]*E[i][y]*E[j][y]);
        assert(T3[i][j]<=134);T3[j][i]=T3[i][j];
        for(int z=j;z<256;z++){
            int t=0;for(int u=1;u<256;u++)t+=a[u]*E[z][u];
            assert(t<=142);
            T4[i][j][z]=T4[i][z][j]=T4[j][i][z]=T4[j][z][i]=T4[z][i][j]=T4[z][j][i]=t;
        }
    }
}
inline L pw(L a,int m){L t=1;for(int i=0;i<m;i++)t*=a;return t;}
int main(){
    init();fill();
    for(int a=1;a<256;a++)for(int c=a;c<256;c++){
        U four[5]={},xx[5]={};
        auto r=R[a];
        for(int b=1;b<256;b++){
            L x=T2[a][b],y=T2[c][b];
            L z=T3[r[c]][r[b]];
            for(int h=2;h<=4;h++){
                xx[h]+=pw(z,h)*(pw(x,4-h)+pw(y,4-h));
            }
            L v[5]={};
            auto p=T4[r[c]][r[b]];
            for(int d=1;d<256;d++){
                L w=p[r[d]],g=x*T2[c][d],f=w*w*A[b][d];
                v[2]+=f*g*g;
                v[3]+=f*w*g;
                v[4]+=f*w*w;
            }
            for(int h=2;h<=4;h++)four[h]+=v[h];
        }
        for(int x=1;x<256;x++){
            L w=E[x][a]*E[x][c]*(a==c?1:2);
            for(int h=2;h<=4;h++){
                auto t=total[h];
                t[0][x]+=four[h]*w;
                t[1][x]+=xx[h]*w;   // double of sum having two copies of x
                // for the term with two copies of u, a and c need distinct input weights
                t[3][x]+=pw(T2[a][c],h)*w;
                t[4][x]+=pw(T2[a][c],h)*(a==c?1:2)*A[a][c];
                t[5][x]+=pw(T2[a][c],h)*(E[x][a]+E[x][c])*(a==c?1:2);
            }
        }
    }
    // For a single x and both u terms, all 3 coordinates a,b,c are ordered.
    for(int a=1;a<256;a++){
        U f[5]={};
        for(int b=1;b<256;b++)for(int c=1;c<256;c++){
            L z=T3[R[a][b]][R[a][c]];
            for(int h=2;h<=4;h++)f[h]+=pw(z,h)*pw(T2[a][b],4-h)*A[b][c];
        }
        for(int x=1;x<256;x++)for(int h=2;h<=4;h++)total[h][2][x]+=f[h]*E[x][a];
    }
    for(int h=2;h<=4;h++)for(int x=1;x<256;x++){
        printf("%d %d",h,x);
        for(int j=0;j<6;j++){putchar(' ');emit(total[h][j][x]);}puts("");
    }
}
