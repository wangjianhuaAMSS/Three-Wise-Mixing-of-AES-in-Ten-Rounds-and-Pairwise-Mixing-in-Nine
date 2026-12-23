// Ordinary forward G between support sizes one and two. Exact counts,
// upper rounding to multiples of 2^-16 after the last transform.
#define main unused_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using L=int64_t;
B gram[256][256];
void wht64(L *W){
    for(int d=1;d<256;d*=2)
        for(int base=0;base<256;base+=d*2){
            L* __restrict a=W+256*base;
            L* __restrict b=W+256*(base+d);
            for(int i=0;i<256*d;i++){L x=a[i],y=b[i];a[i]=x+y;b[i]=x-y;}
        }
}
struct Record{
    alignas(64) L X[65536],Y[65536];
    L s[4][256]={};
    L count=0;
    void transform(L* r){
        memcpy(Y,r,sizeof Y);wht64(Y);
        for(int u=1;u<256;u++){
            const L* __restrict w=Y+256*masks[u];
            L* __restrict v=r+u*256;
            for(int i=0;i<256;i++)v[i]=(Y[i]+w[i])/2+v[i];
        }
    }
    void run(int i,int j){
        auto A=new L[256*65536]();
        B row[4][256]={},val[4][256][256];
        for(int t=0;t<4;t++){
            for(int z=1;z<256;z++)row[t][z]=mul(mc(t,0),aff(inv[z]));
            for(int x=0;x<256;x++)for(int y=0;y<256;y++)
                val[t][x][y]=mul(mc(t,i),aff(inv[x]))^mul(mc(t,j),aff(inv[y]));
        }
        for(int u=1;u<256;u++){
            L* a=A+u*65536;
            for(int v=1;v<256;v++)for(int w=1;w<256;w++){
                int r=1;
                for(int t=0;t<4;t++)r*=gram[row[t][u]][val[t][v][w]];
                a[256*v+w]=r;
            }
        }
        L direct=0;
        for(int u=1;u<256;u++)for(int v=1;v<256;v++)for(int w=1;w<256;w++)
            direct+=A[u*65536+v*256+w]*E[1][aff(inv[u])]*E[2][aff(inv[v])]*E[3][aff(inv[w])];
        // Input indexes z=0 must have value 0 for each untransformed axis.
        // Round only at the end. All counts are at most 130^4 * 128^3.
        for(int axis=0;axis<3;axis++){
            for(int v=0;v<256;v++){
                for(int u=0;u<256;u++)
                    memcpy(X+256*u,A+65536*u+256*v,256*sizeof(L));
                L check=0;
                for(int i=0;i<256;i++)check+=X[256*i+3]*E[1+axis][aff(inv[i])];
                transform(X);
                assert(check==X[256*(1+axis)+3]);
                for(int u=0;u<256;u++)
                    memcpy(A+65536*u+256*v,X+256*u,256*sizeof(L));
            }
            L rt=A[1*65536+2*256+3];
            // Cycle u,v,w -> v,w,u by swapping u,v then w,u, in place.
            if(axis==2)break;
            for(int u=0;u<256;u++)for(int v=0;v<u;v++){
                L* a=A+65536*u+256*v;L* b=A+65536*v+256*u;
                for(int w=0;w<256;w++)std::swap(a[w],b[w]);
            }
            for(int u=0;u<256;u++){
                L* a=A+u*65536;
                for(int v=0;v<256;v++)for(int w=0;w<v;w++)
                    std::swap(a[256*v+w],a[256*w+v]);
            }
            assert(rt==A[2*65536+3*256+1]);
        }
        assert(direct==A[3*65536+1*256+2]);
        // Current order w,u,v. q/Q - 1 = 1/Q < 2^14/2^45.
        for(int w=1;w<256;w++)for(int u=1;u<256;u++)for(int v=1;v<256;v++){
            L e=A[w*65536+u*256+v]-(1LL<<45);
            L g=((e>=0?e:-e)+(1LL<<14)+(1LL<<29)-1)>>29;
            assert(g<1400);
            s[0][u]=std::max(s[0][u],g);
            s[1][u]+=g*g;s[2][u]+=g*g*g;s[3][u]+=g*g*g*g;
            count++;
        }
        delete[] A;
    }
};
int main(){
    init();
    for(int a=1;a<256;a++)for(int b=1;b<256;b++){
        int r=0;
        for(int v=1;v<256;v++)r+=E[a][v]*E[b][v];
        assert(r<=130);gram[a][b]=r;
    }
    Record *R=new Record[6]();
    int cur=0;
    for(int i=0;i<4;i++)for(int j=0;j<i;j++)R[cur++].run(i,j);
    L m[4]={},cases=0;
    for(int j=0;j<6;j++)cases+=R[j].count;
    for(int r=0;r<4;r++)for(int u=1;u<256;u++){
        L v=0;
        for(int j=0;j<6;j++)v=r?v+R[j].s[r][u]:std::max(v,R[j].s[r][u]);
        m[r]=std::max(m[r],v);
    }
    printf("inputs %lld max %lld second %lld third %lld fourth %lld scale 2^16\n",
        (long long)cases,(long long)m[0],(long long)m[1],(long long)m[2],(long long)m[3]);
}
