// Ordinary D2 -> D3: energy of a single missing position and a conditional upper square.
#define main unused_local
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using L=int64_t;
using X=__int128_t;
static int G[256][256], mult[256][256];
int main(){
    init();
    for(int i=1;i<256;i++)for(int j=1;j<256;j++){
        mult[i][j]=mul(i,j);
        for(int t=1;t<256;t++)G[i][j]+=E[i][t]*E[j][t];
        assert(G[i][j]<=65 || (i==j && G[i][j]==130));
    }
    for(int m=1;m<256;m++)for(int a=1;a<256;a++){
        for(int t=1;t<256;t++){
            int r=mult[m][t];
            assert(E[mult[m][a]][aff(t)]==E[a][aff(r)]);
        }
    }
    for(int p=1;p<=2;p++)for(int x=1;x<256;x++)for(int y=1;y<256;y++){
        for(int j=0;j<4;j++){
            int c=mult[mc(j,0)][inv[mc(j,p)]];
            int P[256]={},T[256]={},u[256],a[256],n=0,t0=0;
            for(int i=1;i<256;i++){
                int w=E[x][i]*E[y][mult[c][i]];
                if(!w)continue;
                t0+=w;
                for(int t=1;t<256;t++){
                    int z=w*E[i][t];
                    P[t]+=z;T[t]+=z*z;
                }
                a[n]=w;u[n++]=i;
            }
            assert(0<t0 && t0<=130);
            L z2=0;
            for(int i=0;i<n;i++)for(int l=0;l<=i;l++){
                L v=G[u[i]][u[l]];
                z2+=v*v*v*a[i]*a[l]*(1+(l<i));
            }
            // G = q^-1 sum_y (qK-1)^2 on this exact support, numerator with factor 64.
            L num=z2-16LL*128*128*128*t0+64LL*255*255*255;
            assert(num>0 && num<(L(1)<<32));
            L sum=0;
            for(int i=1;i<256;i++){
                L v=4225LL*(P[i]*P[i]+3*T[i])-16LL*128*128*P[i]+64*255*255;
                assert(v>0 && v<(1<<29));
                assert((X)sum+X(v)*v<(X(1)<<63));
                sum+=v*v;
            }
            printf("%d %lld %lld%c",t0,(long long)num,(long long)sum,j==3?'\n':' ');
        }
    }
}
