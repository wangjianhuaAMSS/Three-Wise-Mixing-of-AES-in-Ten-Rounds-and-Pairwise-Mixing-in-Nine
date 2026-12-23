// Exact third raw moment of a one-active-byte source.
// H[u,v,w] = sum_y E[u,y] E[v,y] E[w,y].  Multiplicative scaling
// of inputs permutes y, by the inverse S-box and its affine output.
#define main unused_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "new_local_events.cpp"
#pragma clang diagnostic pop
#undef main

int main(){
    init();
    int S[256][256]={};
    for(int r=1;r<256;r++)for(int t=1;t<256;t++){
        assert(E[r][aff(t)]==E[1][aff(mul(t,r))]);
        for(int x=1;x<256;x++)
            S[r][t]+=int(E[1][x])*E[r][x]*E[t][x];
        assert(S[r][t]<=134); // Hölder bound
    }
    int64_t lo=1LL<<62,hi=0;
    for(int x=1;x<256;x++) {
        int64_t tot=0;
        for(int r=1;r<256;r++)if(E[x][r]){
            int g[256];
            for(int t=1;t<256;t++)g[t]=mul(inv[r],t);
            for(int s=r;s<256;s++)if(E[x][s])
                for(int t=s;t<256;t++)if(E[x][t]){
                    int v=S[g[s]][g[t]];
                    int mult=r==t?1:r==s||s==t?3:6;
                    tot+=int64_t(v)*v*v*v*E[x][r]*E[x][s]*E[x][t]*mult;
                }
        }
        lo=std::min(lo,tot);hi=std::max(hi,tot);
    }
    printf("third min %lld max %lld scale 2^41\n",(long long)lo,(long long)hi);
}
