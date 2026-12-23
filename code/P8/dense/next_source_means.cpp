// Exact conditional Gram restricted to a uniformly averaged input support.
// E stores DDT half-counts, input by output.
// The subtraction of q/Q is performed in Python.
#define main unused_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using L=int64_t;
B GG[256][256]={};
B codes[6][4][65536];
int main(){
    init();
    for(int u=1;u<256;u++)for(int v=1;v<256;v++){
        int r=0;
        for(int i=1;i<256;i++)r+=int(E[u][i])*E[v][i];
        assert(r<=130);
        GG[u][v]=r;
        assert(E[u][aff(v)]==E[1][aff(mul(u,v))]);
    }
    int f=0;
    for(int i=0;i<4;i++)for(int j=i+1;j<4;j++,f++){
        for(int m=0;m<4;m++)for(int u=1;u<256;u++)for(int v=1;v<256;v++)
            codes[f][m][(u-1)*255+v-1]=mul(mc(m,i),u)^mul(mc(m,j),v);
    }
    // It suffices to use the two representatives (0,1) and (0,2).
    for(int t=0;t<2;t++)for(int s=0;s<6;s++){
        for(int v=1;v<256;v++){
            B* ptr[4];for(int m=0;m<4;m++)ptr[m]=GG[codes[t][m][v-1]];
            L r=0;
            for(int j=0;j<255*255;j++){
                L u=1;
                for(int m=0;m<4;m++){
                    int p=codes[s][m][j],h=codes[t][m][v-1];
                    if(h||p)u*=ptr[m][p];else u*=16384;
                }
                r+=u;
            }
            if(v>1)printf(" ");
            printf("%lld",(long long)r);
        }
        puts("");
    }
}
