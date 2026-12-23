// Column-wise upper energies of six exact weight-two supports of weight-three inputs.
#define main avoid_collision
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using L=int64_t;
static int hist[2][1<<16], reference[1<<16];
static int X[6][256],Y[6][256];
static void transform(int W[256]){
    for(int d=1;d<256;d*=2)
        for(int i=0;i<256;i+=2*d)
            for(int j=i;j<i+d;j++){
                int x=W[j],y=W[j+d];W[j]=x+y;W[j+d]=x-y;
            }
}
using XL=__int128;
static int U[6][256],V[6][256];
static L M[6][256][256], W[6][256], Tot[6],Acc[4][4][256][256];
static int C0[6],C1[6];
int main(){
    init();
    L c[3];for(L& t:c){long long v;assert(scanf("%lld",&v)==1&&0<=v&&v<20000000);t=v;}
    int index=0, opp[6];
    int totalHist[65536]={};
    for(int h=0;h<4;h++)for(int j=h+1;j<4;j++){
        auto d=inv[mul(mc(h,0),mc(j,1))^mul(mc(j,0),mc(h,1))];
        assert(d);opp[index]=j-h==2;
        for(int z=1;z<=255;z++){
            int a=aff(inv[z]),p=mul(mc(h,2),a),r=mul(mc(j,2),a);
            int x=X[index][z]=mul(d,mul(mc(j,1),p)^mul(mc(h,1),r));
            int y=Y[index][z]=mul(d,mul(mc(j,0),p)^mul(mc(h,0),r));
            assert(x&&y&&((mul(mc(h,0),x)^mul(mc(h,1),y))==p));
            assert((mul(mc(j,0),x)^mul(mc(j,1),y))==r);
        }
        int u=-1,v=-1;
        for(int l=0;l<4;l++)if(l!=h && l!=j){if(u<0)u=l;else v=l;}
        assert(0<=u&&u<v);
        C0[index]=u;C1[index]=v;
        for(int z=1;z<256;z++){
            auto out=[&](int l){return mul(mc(l,0),X[index][z])^mul(mc(l,1),Y[index][z])^mul(mc(l,2),aff(inv[z]));};
            assert(!out(h)&&!out(j)&&out(u)&&out(v));
            U[index][z]=out(u);V[index][z]=out(v);
        }
        ++index;
    }
    int cut=445;
    for(int u=1;u<256;u++)for(int v=1;v<256;v++){
        int mass[256]={};
        for(int i=0;i<6;i++){
            int A[256]={},F[256]={},D[256]={},z1[256],n1=0;
            for(int z=1;z<256;z++){
                int t=E[u][X[i][z]]*E[v][Y[i][z]];
                A[z]=F[z]=t;D[z]=t*t;if(t)z1[n1++]=z;
            }
            transform(F);transform(D);
            for(int w=1;w<256;w++){
                int P=((F[0]+F[masks[w]])>>1)+A[w];
                int T=((D[0]+D[masks[w]])>>1)+3*A[w]*A[w];
                assert(P<=134 && T<=8*P);
                int z=4*(P-32)+(P>=32);
                L t=c[0]*z*z+c[1]*T+c[2]*P*P;
                L alt=65*65*(P*P+3*T)-16*128*128*P+64*255*255+1;
                assert(alt>0);
                int e=int((std::min(t,alt*1024)+(1LL<<21)-1)>>21);
                assert(e>0 && e<(1<<16));
                hist[opp[i]][e]++;mass[w]+=e;
                if(e<=cut)continue;
                int Z[256],R[256],m=0,h=0;
                for(int a=0;a<n1;a++){
                    int z=z1[a],b=A[z]*E[w][aff(inv[z])];
                    if(b){Z[m]=z;R[m++]=b;h+=b;}
                }
                assert(h==P);Tot[i]+=e-cut;
                for(int a=0;a<m;a++){
                    L d=R[a]*(e-cut); W[i][Z[a]]+=d;
                    auto row=M[i][Z[a]];
                    for(int j=0;j<=a;j++) row[Z[j]]+=d*R[j];
                }
            }
        }
        for(int w=1;w<=255;w++){assert(mass[w]<65536);totalHist[mass[w]]++;}
    }
    for(int i=0;i<6;i++){
        int h=C0[i],j=C1[i];
        for(int u=1;u<=255;u++)for(int v=1;v<=255;v++){
            int R[256],Z[256],m=0,count=0;
            for(int z=1;z<256;z++){
                int b=E[U[i][z]][u]*E[V[i][z]][v];
                if(b){R[m]=b;Z[m++]=z;count+=b;}
            }
            assert(count<=130);
            L s=64*Tot[i];
            for(int a=0;a<m;a++){
                auto row=M[i][Z[a]];
                L t=row[Z[a]]*R[a]-16*W[i][Z[a]];
                for(int b=0;b<a;b++)t+=2*row[Z[b]]*R[b];
                s+=t*R[a];
            }
            assert(s>=0);
            for(int t=0;t<4;t++){
                int p=(h+t)%4,r=(j+t)%4;
                if(!p&&r<=2)Acc[p][r][u][v]+=s;
                if(!r&&p<=2)Acc[r][p][v][u]+=s;
            }
        }
    }
    for(int l=1;l<=2;l++){
        L a=0; XL U=0,V=0;
        for(int i=1;i<256;i++)for(int j=1;j<256;j++){
            L z=Acc[0][l][i][j];
            assert(z>=0 && z<(L(1)<<46));a=std::max(a,z);U+=z;V+=XL(z)*z;
        }
        auto print=[](XL a){char t[128];int n=0;do{t[n++]=char('0'+a%10);a/=10;}while(a);while(n)putchar(t[--n]);putchar(' ');};
        print(a);print(U);print(V);putchar(10);
    }
    for(int i=0;i<(1<<16);i++)if(hist[0][i]||hist[1][i]||totalHist[i])printf("%d %d %d %d\n",i,hist[0][i],hist[1][i],totalHist[i]);
}
