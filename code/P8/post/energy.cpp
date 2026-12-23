// Exact squared column lengths for two nonzero input bytes.
// All sums are over byte probabilities, with common powers of 128 removed.
#define main local_main_unused
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
#include <chrono>
using I=int64_t;
using U=uint32_t;
constexpr int K=255;
alignas(64) U G[256][256], gram[256][256];
alignas(64) B source[256], Y[4][256][256], zeros[4][256];
alignas(64) I two[2][256][256];
alignas(64) int one[256][256];
B beta[256];
int reverse_mode;
int mix(int r,int j){
    static const int a[4]={14,11,13,9};
    return reverse_mode?a[(4+j-r)%4]:mc(r,j);
}
void entries(){
    init();
    if(!reverse_mode){
        for(int i=1;i<=K;i++)source[aff(inv[i])]=i;
        for(int i=1;i<=K;i++)beta[i]=source[i];
    } else {
        B copy[256];
        memcpy(copy,masks,sizeof copy);
        for(int i=1;i<=K;i++){
            for(int j=1;j<i;j++)std::swap(E[i][j],E[j][i]);
            masks[aff(i)]=copy[i];
            beta[i]=inv[i];source[i]=aff(inv[i]);
        }
    }
}
void setup(int p){
    for(int i=1;i<=K;i++){
        for(int x=1;x<=K;x++)
            assert(E[x][i]==int(!__builtin_parity(beta[i]&masks[x]))+(x==source[i]));
        for(int j=1;j<=K;j++){
            int s=0;for(int z=1;z<=K;z++)s+=int(E[i][z])*E[j][z];
            assert(s<=130);G[i][j]=s;
        }
    }
    G[0][0]=16384;
    for(int a=1;a<=K;a++)for(int b=1;b<=K;b++){
        int n=0;
        for(int r=0;r<4;r++){
            int x=mul(mix(r,0),a)^mul(mix(r,p),b);
            Y[r][a][b]=x;
            if(!x){zeros[r][a]=b;n++;}
        }
        assert(n<=1);
    }
    memset(two,0,sizeof two);memset(one,0,sizeof one);
    for(int r=0;r<4;r++)for(int a=1;a<=K;a++){
        int b=zeros[r][a];assert(b&&Y[r][a][b]==0);
        for(int x=1;x<=K;x++)for(int y=1;y<=K;y++)
            one[x][y]+=E[x][a]*E[y][b];
    }
}
void walsh(I *f){
    for(int h=1;h<256;h*=2)for(int i=0;i<256;i+=2*h)for(int j=0;j<h;j++){
        I x=f[i+j],y=f[i+j+h];f[i+j]=x+y;f[i+j+h]=x-y;
    }
}
void eval(int a,int c){
    alignas(64) I f[256]={},m[256]={},v[256]={},w[256]={};
    // First handle the term in which exactly one output position is absent.
    for(int r=0;r<4;r++){
        int b=zeros[r][a],d=zeros[r][c];
        I s=1;
        for(int h=0;h<4;h++)s*=G[Y[h][a][b]][Y[h][c][d]];
        assert(s<=(I(130)*130*130<<14));
        for(int y=1;y<=K;y++)v[y]+=s*E[y][b]*E[y][d];
    }
    for(int b=1;b<=K;b++){
        int t0=Y[0][a][b],t1=Y[1][a][b],t2=Y[2][a][b],t3=Y[3][a][b];
        if(!t0||!t1||!t2||!t3)continue;
        I row=0;
        for(int d=1;d<=K;d++){
            U u=G[t0][Y[0][c][d]]*G[t1][Y[1][c][d]]*G[t2][Y[2][c][d]]*G[t3][Y[3][c][d]];
            // Four active positions, so u <= 130^4.
            row+=u;f[beta[b]^beta[d]]+=u;m[beta[d]]+=u;
            if(E[source[b]][d])w[source[b]]+=I(u)*E[source[b]][d];
            if(E[source[d]][b])w[source[d]]+=I(u)*E[source[d]][b];
            if(b==d)w[source[b]]-=u;
        }
        f[0]+=row; f[beta[b]]+=row;
    }
    for(int j=0;j<256;j++)f[j]+=m[j];
    walsh(f);
    for(int y=1;y<=K;y++){
        I s=f[masks[y]];assert(s>=0&&s%4==0);w[y]+=s/4;
        assert(w[y]>=0&&w[y]<I(1)<<45&&v[y]>=0&&v[y]<I(1)<<40);
    }
    for(int x=1;x<=K;x++){
        int z=E[x][a]*E[x][c]*(a==c?1:2);if(!z)continue;
        I *d=two[0][x],*e=two[1][x];
        for(int y=1;y<=K;y++){d[y]+=z*v[y];e[y]+=z*w[y];}
    }
}
int main(int argc,char**argv){
    reverse_mode=(argc>1);entries();
    auto start=std::chrono::steady_clock::now();
    for(int p=1;p<=2;p++){
        setup(p);
        for(int a=1;a<=K;a++)for(int c=a;c<=K;c++)eval(a,c);
        for(int x=1;x<=K;x++)for(int y=1;y<=K;y++){
            I s=two[0][x][y],t=two[1][x][y];
            assert(s>0&&s<(I(1)<<52)&&t>0&&t<(I(1)<<53)&&one[x][y]<=520);
            printf("%d %lld %lld\n",one[x][y],(long long)s,(long long)t);
        }
        fprintf(stderr,"orientation %d elapsed %.2f\n",p,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    }
}
