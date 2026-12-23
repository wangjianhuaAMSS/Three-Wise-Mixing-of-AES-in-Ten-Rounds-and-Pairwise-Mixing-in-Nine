#pragma once
#define main inherited_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
#include <cmath>
#include <chrono>
using L=int64_t;
using X=__int128_t;
const int k=255,n=k*(k+1)/2+k,chunk=256;
const L radix=1LL<<20;
struct Pair {B a,b;};
Pair Q[n];
alignas(64) static int T4[256][256][256],T3[256][256],T2[256],mate[256][256];

static B ratio[256][256];
inline int third(int v){return v*v*v;}
static void prepare(){
    init();
    for(int m=1;m<=255;m++)for(int a=1;a<=255;a++)for(int v=1;v<=255;v++)
        assert(E[mul(m,a)][aff(v)]==E[a][aff(mul(m,v))]);
    int id=0;
    for(int a=1;a<=k;a++)for(int b=a;b<=k;b++)Q[id++]={B(a),B(b)};
    for(int a=1;a<=k;a++)Q[id++]={B(a),0};
    assert(id==n);
    for(int a=1;a<=k;a++)for(int b=1;b<=k;b++){
        ratio[a][b]=mul(inv[a],b);
        for(int z=1;z<=k;z++)mate[a][b]+=E[z][a]*E[z][b];
        assert(mate[a][b]<=130);
    }
    for(int a=1;a<=k;a++){
        for(int y=1;y<=k;y++)T2[a]+=E[1][y]*E[a][y];
        assert(T2[a]<=130);T2[a]=third(T2[a]);
        for(int b=a;b<=k;b++){
            int u[256]={},v=0;
            for(int y=1;y<=k;y++)v+=(u[y]=E[1][y]*E[a][y]*E[b][y]);
            assert(v<=134);T3[a][b]=T3[b][a]=third(v);
            for(int c=b;c<=k;c++){
                int g=0;for(int y=1;y<=k;y++)g+=u[y]*E[c][y];
                assert(g<=142);
                T4[a][b][c]=T4[a][c][b]=T4[b][a][c]=T4[b][c][a]=T4[c][b][a]=T4[c][a][b]=third(g);
            }
        }
    }
}
static void emit(X x){
    assert(x>=0);
    if(x>=10)emit(x/10);
    putchar('0'+int(x%10));
}

