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
int main(int argc,char**argv){
    init();
    for(int u=1;u<256;u++)for(int v=1;v<256;v++)mx[u][v]=mul(u,v);
    for(int u=1;u<256;u++)ma[u]=masks[inv[u]],ii[ma[u]]=inv[u];
    for(int t=1;t<256;t++)for(int v=1;v<256;v++){
        Z[t][v]=!__builtin_parity(ii[t]&v);
        Z2[t][v]=!__builtin_parity(ii[v]&t);
    }
    int N=argc>1?atoi(argv[1]):255;
    for(int r=1;r<=2;r++)for(int x=1;x<=N;x++)for(int y=1;y<256;y++){
        for(int j=0;j<4;j++){
            int c=mx[mc(j,0)][inv[mc(j,r)]],W[256]={},H[256]={},D[256]={};
            for(int i=1;i<256;i++){
                int p=E[x][i]*E[y][mx[c][i]];
                D[ma[i]]=p;W[inv[i]]=p;H[inv[i]]=p*p;
            }
            had(W);had(H);assert(W[0]<=130&&H[0]<=150);
            I S=0;
            for(int t=1;t<256;t++){
                int p=W[0]+W[t],d=H[0]+H[t],a=D[t];
                auto term=[](int l,int g){
                    int k=65*(l*l+g)-16*128*l+64*255+1;
                    assert(l<=142 && g<=16*l && k>0);return I(k)*k;
                };
                S+=term(p/2+3*a,d/2+15*a*a);
                for(int v=1;v<t;v++){
                    int i=t^v,b=D[v],z=Z[t][v];
                    int l=((p+W[v]+W[i])>>2)+z*a+Z2[t][v]*b;
                    int g=((d+H[v]+H[i])>>2)+3*(z*a*a+Z2[t][v]*b*b);
                    S+=2*term(l,g);
                }
            }
            printf("%lld%c",S,j==3?'\n':' ');
        }
    }
}
