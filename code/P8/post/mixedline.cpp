// Exact small mixed moments for q F K, with one byte on at least one side.
#define SHARP_G_SKIP_MAIN
#include "mixed.cpp"
#undef main
void scalar(int* F){
    for(int b=1;b<256;b*=2)
        for(int k=0;k<256;k+=2*b)
            for(int s=0;s<b;s++){
                int a=F[k+s],c=F[k+s+b];
                F[k+s]=a+c;F[k+s+b]=a-c;
            }
}
using U=uint64_t;
U fourth(U a){return a*a*a*a;}
void oneinput(){
    // Fix input position 0 by cyclic symmetry.
    U first[256]={},second[256]={};
    int peak=0;
    for(int r=0;r<4;r++){
        B pos[256];
        for(int u=0;u<256;u++)pos[u]=mul(mc(r,0),aff(inv[u]));
        for(int p=1;p<256;p++){
            int W[256]={},A[256]={};
            for(int u=1;u<256;u++)W[u]=A[u]=V[p][pos[u]];
            scalar(W);
            for(int v=1;v<256;v++){
                int z=(W[0]+W[masks[v]])/2+A[v];
                // q F K = 256*4/128 * z.
                int a=8*std::abs(z)+1;
                assert(a<1500);
                first[v]+=fourth(a);
            }
        }
        for(int s=r+1;s<4;s++){
            B other[256];
            for(int u=0;u<256;u++)other[u]=mul(mc(s,0),aff(inv[u]));
            for(int p=1;p<256;p++)for(int q=1;q<256;q++){
                int W[256]={},A[256]={};
                for(int u=1;u<256;u++)W[u]=A[u]=V[p][pos[u]]*V[q][other[u]];
                scalar(W);
                for(int v=1;v<256;v++){
                    int z=(W[0]+W[masks[v]])/2+A[v];
                    // q F K = 16/128 * z.
                    int a=std::abs(z)/8+1;
                    assert(a<400);
                    peak=std::max(peak,a);
                    second[v]+=fourth(a);
                }
            }
        }
    }
    // 1020*1500^4 and 390150*400^4 are both below 2^54.
    U mx=0,total=0;
    printf("column 1 fourth single %llu second %llu\n",*std::max_element(first,first+256),*std::max_element(second,second+256));
    for(int i=1;i<256;i++){
        mx=std::max(mx,first[i]+second[i]);
        total+=first[i]+second[i];
    }
    // All one-byte source conditional distributions after the final DDT
    // have squared length r_b. Sorting can be used even after byte rescaling.
    std::array<U,255> init;
    for(int i=0;i<255;i++)init[i]=first[i+1]+second[i+1];
    std::sort(init.rbegin(),init.rend());
    U weighted=init[0];
    for(int k=0;k<127;k++)weighted+=init[k];
    printf("column 1 total per position %llu max %llu max128 %llu peak21 %d\n",total,mx,weighted,peak);
}
void onemask(){
    // Fix mask position 0 by cyclic symmetry, choose second row fictitiously.
    PairMap D;
    Acc out;
    Job *work=new Job;
    for(int p=1;p<256;p++)V[0][p]=64;
    for(int a=0;a<4;a++)for(int b=a+1;b<4;b++){
        D.set(1,0,a,b);
        out.row=0;
        work->run(D,0,1,out);
        printf("mass %d%d %llu\n",a,b,(unsigned long long)out.row);
    }
    delete work;
    assert(out.n==255*6 && out.fourth<(1ULL<<60));
    printf("row 1 column 2 per position %llu min %d max %d\n",(U)out.fourth,out.lo,out.hi);
}
int main(){
    init();
    for(int i=1;i<256;i++){
        V[i][0]=64;
        for(int x=1;x<256;x++){
            int t=0;
            for(int y=1;y<256;y++)t+=2*E[x][y]*(1-2*tr(mul(i,y)));
            assert(t%4==0 && abs(t)<=32);
            V[i][x]=t/4;
        }
    }
    V[0][0]=64;
    oneinput();
    onemask();
}
