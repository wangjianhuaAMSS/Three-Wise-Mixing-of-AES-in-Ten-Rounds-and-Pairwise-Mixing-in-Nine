// One-coordinate and two-coordinate zero events, plus joint squared
// masses along all six one-dimensional restrictions.
#define main unused_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using I=int64_t;
using U=uint64_t;
alignas(64) static H C[256][256],W[256][256],D[6][3][256][256],L[4][3][256][256];
static int M[4][4];
void prepare(){
    init();
    int s=0;
    for(int i=1;i<256;i++)for(int j=1;j<256;j++){
        scanf("%d",&s);assert(0<=s&&s<=64);C[j][i]=s;
    }
    for(int i=1;i<256;i++)for(int j=1;j<256;j++){scanf("%d",&s);assert(0<s&&s<=130);}
    for(int i=1;i<256;i++)for(int j=1;j<256;j++){
        scanf("%d",&s);assert(-32<=s&&s<=32);W[j][i]=s;
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){scanf("%d",&s);assert(0<s&&s<256);M[i][j]=s;}
    int idx=0;
    for(int i=0;i<4;i++)for(int j=i+1;j<4;j++,idx++){
        int h=M[i][0],k=M[i][1],r=M[j][0],s=M[j][1];
        int d=inv[mul(h,s)^mul(k,r)];
        for(int z=1;z<256;z++){
            int p=mul(M[i][2],z),u=mul(M[j][2],z);
            int v=mul(d,mul(s,p)^mul(k,u));
            int w=mul(d,mul(r,p)^mul(h,u));
            assert(v&&w&&d);
            assert((mul(h,v)^mul(k,w))==p);
            assert((mul(r,v)^mul(s,w))==u);
            for(int a=1;a<256;a++){
                D[idx][0][a][z]=C[a][v];D[idx][1][a][z]=C[a][w];D[idx][2][a][z]=C[a][z];
            }
        }
    }
    for(int i=0;i<4;i++)for(int j=0;j<3;j++)for(int a=1;a<256;a++)for(int z=1;z<256;z++)
        L[i][j][a][z]=W[a][mul(M[i][j],z)];
}
struct RecordHigh{
    I m2=0,c2=0,center=0,t1=0,t3=0,t4=0;
    I cases=0;
    void run(int low,int high) {
        H R[6][256],T[4][256];
        for(int a=low;a<high;a++)for(int b=1;b<256;b++){
            for(int i=0;i<6;i++)for(int z=0;z<256;z++)R[i][z]=D[i][0][a][z]*D[i][1][b][z];
            for(int i=0;i<4;i++)for(int z=0;z<256;z++)T[i][z]=L[i][0][a][z]*L[i][1][b][z];
            for(int c=1;c<256;c++){
                I mass2=0,sq=0,cen=0,one=0,tt=0,full=0;
                I hits[4]={};
                int id=0;
                for(int i=0;i<4;i++)for(int j=i+1;j<4;j++,id++){
                    int mass=0;I m=0;
                    for(int z=0;z<256;z++){
                        int e=R[id][z]*D[id][2][c][z];
                        mass+=e;m+=I(e)*e;
                    }
                    mass2+=I(mass)*mass;sq+=m;cen+=I(mass-16*65025)*(mass-16*65025);
                    hits[i]+=mass;hits[j]+=mass;full+=mass;
                }
                for(int i=0;i<4;i++){
                    int s=0;
                    for(int z=0;z<256;z++)s+=T[i][z]*L[i][2][c][z];
                    // q=2^32, C^3 has denominator 2^36. W^3/256 scaled by 2^36 = 16*W^3.
                    I num=(1LL<<28)+16*s;
                    assert(num>=0&&num<(1LL<<30));
                    I h=num-hits[i]-16LL*255*255*255;
                    tt+=h*h;full-=num;
                    one=std::max(one,I(s<0?-s:s));
                }
                full+=(1LL<<36)-16LL*255*255*255*255;
                m2=std::max(m2,mass2);c2=std::max(c2,sq);center=std::max(center,cen);
                t1=std::max(t1,one);t3=std::max(t3,tt);t4=std::max(t4,full<0?-full:full);
                cases++;
            }
        }
    }
};
int main(){
    prepare();
    RecordHigh R[3];
    std::vector<std::thread> threads;
    for(int i=0;i<3;i++)threads.emplace_back([&,i]{R[i].run(1+85*i,1+85*(i+1));});
    for(auto& th:threads)th.join();
    RecordHigh a;
    for(auto r:R){
        a.m2=std::max(a.m2,r.m2);a.c2=std::max(a.c2,r.c2);a.center=std::max(a.center,r.center);a.t1=std::max(a.t1,r.t1);
        a.t3=std::max(a.t3,r.t3);a.t4=std::max(a.t4,r.t4);a.cases+=r.cases;
    }
    printf("%lld %lld %lld %lld %lld %lld %lld\n",(long long)a.cases,(long long)a.m2,(long long)a.c2,(long long)a.center,(long long)a.t1,(long long)a.t3,(long long)a.t4);
}
