// Enumerate two-zero probabilities and their joint collision totals.
// E[x][y] is half the ordinary AES byte differential count, from x to y.
#define main unused_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
static int hist[135][1025];
static int X[6][256],Y[6][256];
static void transform(int W[256]){
    for(int d=1;d<256;d*=2)
        for(int i=0;i<256;i+=2*d)
            for(int j=i;j<i+d;j++){
                int x=W[j],y=W[j+d];W[j]=x+y;W[j+d]=x-y;
            }
}
int main(){
    init();
    int index=0;
    for(int h=0;h<4;h++)for(int j=h+1;j<4;j++){
        auto d=inv[mul(mc(h,0),mc(j,1))^mul(mc(j,0),mc(h,1))];
        assert(d);
        for(int z=1;z<=255;z++){
            int a=aff(inv[z]),p=mul(mc(h,2),a),r=mul(mc(j,2),a);
            int x=X[index][z]=mul(d,mul(mc(j,1),p)^mul(mc(h,1),r));
            int y=Y[index][z]=mul(d,mul(mc(j,0),p)^mul(mc(h,0),r));
            assert(x&&y&&((mul(mc(h,0),x)^mul(mc(h,1),y))==p));
            assert((mul(mc(j,0),x)^mul(mc(j,1),y))==r);
        }
        ++index;
    }
    for(int u=1;u<256;u++)for(int v=1;v<256;v++){
        for(int i=0;i<6;i++){
            int A[256]={},F[256]={},D[256]={};
            for(int z=1;z<256;z++){
                int t=E[u][X[i][z]]*E[v][Y[i][z]];
                A[z]=F[z]=t;D[z]=t*t;
            }
            transform(F);transform(D);
            for(int w=1;w<256;w++){
                int P=((F[0]+F[masks[w]])>>1)+A[w];
                int T=((D[0]+D[masks[w]])>>1)+3*A[w]*A[w];
                assert(0<=P&&P<=134&&0<=T&&T<=1024);
                hist[P][T]++;
            }
        }
    }
    for(int i=0;i<=134;i++)for(int j=0;j<=1024;j++)if(hist[i][j])printf("%d %d %d\n",i,j,hist[i][j]);
}
