// Exact K-column Fourier energies, grouped by frequency support size.
// Reuse the established half-count and Walsh sum conventions of r9energy.cpp.
#define main unused_event_checks
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
#include <cstdint>
#include <chrono>
using I=int64_t;
constexpr int K=255;
alignas(64) int G[256][256];
alignas(64) B source[256],Y[4][256][256];
alignas(64) I totals[3][256][256];
void setup(int p){
    for(int i=1;i<=K;i++)source[aff(inv[i])]=i;
    for(int i=0;i<=K;i++)for(int j=0;j<=K;j++){
        int s=(!i&&!j)?16384:0;
        if(i&&j)for(int z=1;z<=K;z++)s+=int(E[i][z])*E[j][z];
        assert(s<=130||(!i&&!j));G[i][j]=s-64;
    }
    for(int a=1;a<=K;a++)for(int b=1;b<=K;b++){
        assert(E[a][b]==int(!__builtin_parity(source[b]&masks[a]))+(a==source[b]));
        int zeros=0;
        for(int r=0;r<4;r++){
            int x=mul(mc(r,0),a)^mul(mc(r,p),b);
            Y[r][a][b]=x;
            if(!x)zeros++;
        }
        assert(zeros<=1);
    }
    memset(totals,0,sizeof totals);
}
void walsh(I *f){
    for(int h=1;h<256;h*=2)for(int i=0;i<256;i+=2*h)for(int j=0;j<h;j++){
        I x=f[i+j],y=f[i+j+h];f[i+j]=x+y;f[i+j+h]=x-y;
    }
}
void eval(int a,int c){
    alignas(64) I f[3][256]={},z[3][256]={};
    for(int b=1;b<=K;b++){
        int i=Y[0][a][b],j=Y[1][a][b],l=Y[2][a][b],m=Y[3][a][b];
        for(int d=1;d<=K;d++){
            int A=G[i][Y[0][c][d]],C=G[j][Y[1][c][d]];
            int H=G[l][Y[2][c][d]],J=G[m][Y[3][c][d]];
            int u[3]={A+C+H+J,A*C+H*J+(A+C)*(H+J),A*C*(H+J)+H*J*(A+C)};
            int x=source[b],y=source[d];
            for(int t=0;t<3;t++){
                I v=u[t];
                f[t][0]+=v;f[t][x]+=v;f[t][y]+=v;f[t][x^y]+=v;
                z[t][x]+=v*int(E[x][d]);z[t][y]+=v*int(E[y][b]);
                if(x==y)z[t][x]-=v;
            }
        }
    }
    for(int t=0;t<3;t++){
        walsh(f[t]);
        for(int y=1;y<=K;y++){
            I s=f[t][masks[y]];
            assert(s%4==0);z[t][y]+=s/4;
            assert(z[t][y]>-(I(1)<<43)&&z[t][y]<(I(1)<<43));
        }
        for(int x=1;x<=K;x++){
            int v=E[x][a]*E[x][c]*(a==c?1:2);
            if(!v)continue;
            for(int y=1;y<=K;y++)totals[t][x][y]+=v*z[t][y];
        }
    }
}
int main(){
    init();auto start=std::chrono::steady_clock::now();
    for(int p=1;p<=2;p++){
        setup(p);
        for(int a=1;a<=K;a++)for(int c=a;c<=K;c++)eval(a,c);
        for(int x=1;x<=K;x++)for(int y=1;y<=K;y++){
            for(int t=0;t<3;t++){
                I h=totals[t][x][y];
                assert(h>=0&&h<(I(1)<<(28+6*(t+1))));
                printf("%lld%c",(long long)h,t==2?'\n':' ');
            }
        }
        fprintf(stderr,"class %d elapsed %.2f\n",p,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    }
}
