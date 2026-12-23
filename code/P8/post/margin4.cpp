#define main old20
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using I=long long;

void had(int *v){
    for(int s=1;s<256;s*=2)
    for(int j=0;j<256;j+=s*2) for(int i=0;i<s;i++){
        int x=v[j+i],y=v[j+i+s];
        v[j+i]=x+y;v[j+i+s]=x-y;
    }
}

#undef main
using U=unsigned long long;
int mx[256][256],ma[256],ii[256],Z[256][256],Z2[256][256];

using J=__int128_t;
int A[256][256],L[4][256][256],P[256][256];
int main(int argc,char**argv){
    init();for(int u=1;u<256;u++)ma[u]=masks[inv[u]];
    int N=argc>1?atoi(argv[1]):255;
    for(int r=1;r<=2;r++){
        for(int u=1;u<256;u++)for(int v=1;v<256;v++){
            bool valid=true;
            for(int j=0;j<4;j++){
                int z=mul(u,mc(j,0))^mul(v,mc(j,r));
                L[j][u][v]=inv[z];valid&=z!=0;
            }
            if(!valid)for(int j=0;j<4;j++)L[j][u][v]=0;
        }
        for(int x=1;x<=N;x++)for(int y=1;y<256;y++){
            I best=0;
            for(int j=0;j<4;j++)for(int h=0;h<j;h++){
                memset(A,0,sizeof A);
                for(int u=1;u<256;u++)for(int v=1;v<256;v++)A[L[j][u][v]][L[h][u][v]]=E[x][u]*E[y][v];
                for(int a=1;a<256;a++){
                    int t[256];for(int i=0;i<256;i++)t[i]=A[a][i];
                    had(t);
                    for(int b=1;b<256;b++)P[b][a]=(t[0]+t[ma[b]])/2+A[a][inv[b]];
                }
                U d4=0;int check=0;
                for(int b=1;b<256;b++){
                    int t[256];for(int i=0;i<256;i++)t[i]=P[b][i];
                    had(t);
                    for(int a=1;a<256;a++){
                        I z=(t[0]+t[ma[a]])/2+P[b][inv[a]]-4064;
                        check|=std::abs(int(z)); d4+=z*z*z*z;
                    }
                }
                assert(check<2048);best=std::max(best,I(d4));
            }
            printf("%lld\n",best);
        }
    }
}
