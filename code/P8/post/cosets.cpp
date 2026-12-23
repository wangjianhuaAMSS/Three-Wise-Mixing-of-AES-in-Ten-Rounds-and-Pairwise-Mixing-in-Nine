// Mean through a whole input support. One raw table per pair of supports.
#define GRADED_NO_MAIN
#define PORTABLE
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "graded.cpp"
#pragma clang diagnostic pop
#undef main
int main(int argc,char **argv){
    tables();
    assert(I(16320)*66*66*66*m<(I(1)<<62));
    for(auto &pair:orbit)for(int rev=0;rev<2;rev++){
        int a=pair[rev],b=pair[1-rev];
        for(int u=0;u<k;u++){
            I t[16]={};
            for(int r=0;r<n;r++){
                I g[4];
                for(int h=0;h<4;h++)g[h]=gram[Z[a][u*k][h]][Z[b][r][h]]-64;
                I x=g[0],y=g[1],v=g[2],w=g[3];
                I d[16]={1,x,y,x*y,v,x*v,y*v,x*y*v,w,x*w,y*w,x*y*w,v*w,x*v*w,y*v*w,x*y*v*w};
                for(int s=0;s<16;s++)t[s]+=d[s];
            }
            for(int s=0;s<16;s++)printf("%lld%c",(long long)t[s],s==15?'\n':' ');
        }
    }
    return 0;
}
