// Exact uncentered q F K entries on two-active input, two-active mask blocks.
// Reuse the verified AES byte DDT and trace-indexed Walsh helpers.
#define main old_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
#include <cmath>
#include <set>
#include <limits>

int16_t V[256][256];
struct PairMap{
    uint8_t X[65536],Y[65536];
    void set(int r,int s,int c,int d){
        assert(mul(mc(r,c),mc(s,d))!=mul(mc(r,d),mc(s,c)));
        for(int i=0;i<65536;i++){
            B x=aff(inv[i>>8]),y=aff(inv[i&255]);
            X[i]=mul(mc(r,c),x)^mul(mc(r,d),y);
            Y[i]=mul(mc(s,c),x)^mul(mc(s,d),y);
        }
    }
};
void wide(int *W){
    for(int d=1;d<256;d*=2)
        for(int base=0;base<256;base+=d*2){
            int* __restrict a=W+256*base;
            int* __restrict b=W+256*(base+d);
            for(int i=0;i<256*d;i++){
                int x=a[i],y=b[i];a[i]=x+y;b[i]=x-y;
            }
        }
}
struct Acc{
    int lo=100000000,hi=-100000000,n=0;
    unsigned __int128 fourth=0;
    uint64_t row=0;
};
struct Job{
    alignas(64) int A[65536],T[65536],W[65536];
    void run(const PairMap& D,int p0,int p1,Acc& out){
        for(int p=p0;p<p1;p++)for(int q=1;q<256;q++){
            const auto a=V[p],b=V[q];
            for(int i=0;i<65536;i++){
                A[i]=(i>=256 && (i&255)) ? a[D.X[i]]*b[D.Y[i]]:0;
            }
            memcpy(W,A,sizeof A);wide(W);
            for(int k=0;k<256;k+=16) for(int h=0;h<256;h+=16)
                for(int i=k;i<k+16;i++){
                    const int* __restrict w=W+256*masks[i];
                    const int* __restrict v=A+256*i;
                    int z[16];
                    for(int j=0;j<16;j++)z[j]=(W[h+j]+w[h+j])/2+v[h+j];
                    for(int j=0;j<16;j++)T[256*(h+j)+i]=z[j];
                }
            memcpy(W,T,sizeof T);wide(W);
            int lo=out.lo,hi=out.hi;
            uint64_t moment=0,mass=0;
            for(int i=1;i<256;i++){
                const int *w=W+256*masks[i],*v=T+256*i;
                for(int j=1;j<256;j++){
                    int h=(W[j]+w[j])/2+v[j];
                    mass+=int64_t(h)*h;
                    lo=std::min(lo,h);
                    hi=std::max(hi,h);
                    // q F K=h/1024, word centering adds <1/1024.
                    uint64_t y=(std::abs(h)+1024)>>10,yy=y*y;
                    moment+=yy*yy;
                }
            }
            // Full possible output range before this check is bounded by
            // 512*128*128 < 2^24. Discard the result if fourth sums could wrap.
            assert(lo>=-1024*1024 && hi<=1024*1024);
            out.fourth+=moment;
            out.row=std::max(out.row,mass);
            out.lo=lo;out.hi=hi;out.n++;
            if(p%61==1 && q%71==1){
                int i=(p+2*q)%255+1,j=(p+q)%255+1;
                int fast=(W[j]+W[256*masks[i]+j])/2+T[256*i+j];
                int slow=0;
                for(int u=1;u<256;u++)for(int v=1;v<256;v++){
                    int t=256*u+v;
                    slow+=E[j][aff(inv[u])]*E[i][aff(inv[v])]*A[t];
                }
                assert(slow==fast);
            }
        }
    }
};
#ifndef SHARP_G_SKIP_MAIN
int main(int argc,char** argv){
    init();
    for(int i=1;i<256;i++){
        V[i][0]=64;
        for(int x=1;x<256;x++){
            int t=0;
            for(int y=1;y<256;y++)t+=2*E[x][y]*(1-2*tr(mul(i,y)));
            assert(t%4==0 && abs(t)<=32);V[i][x]=t/4;
        }
    }
    int n=argc>1?atoi(argv[1]):255;
    assert(n>=1&&n<=255);
    int blocks=0,N=4; unsigned __int128 total=0;
    for(int r=0;r<4;r++)for(int s=r+1;s<4;s++)
    for(int c=0;c<4;c++)for(int d=c+1;d<4;d++){
        std::set<std::array<int,4>> orbit;
        for(int t=0;t<4;t++){
            int a=(r+t)%4,b=(s+t)%4,e=(c+t)%4,f=(d+t)%4;
            if(a>b)std::swap(a,b);
            if(e>f)std::swap(e,f);
            orbit.insert({a,b,e,f});
        }
        if(*orbit.begin()!=std::array<int,4>{r,s,c,d})continue;
        PairMap D; D.set(r,s,c,d);
        std::vector<Acc> out(N);
        std::vector<std::thread> th;
        for(int k=0;k<N;k++)th.emplace_back([&,k]{
            Job *work=new Job;
            work->run(D,1+k*n/N,1+(k+1)*n/N,out[k]);delete work;
        });
        for(auto& t:th)t.join();
        Acc o;
        for(auto& v:out){
            o.n+=v.n;o.lo=std::min(o.lo,v.lo);o.hi=std::max(o.hi,v.hi);o.fourth+=v.fourth;
            o.row=std::max(o.row,v.row);
        }
        assert(o.n==255*n);
        assert(o.fourth<(1ULL<<62));
        printf("rows %d%d cols %d%d orbit %d masks %d min %d max %d fourth %llu mass %llu\n",r,s,c,d,int(orbit.size()),o.n,o.lo,o.hi,(unsigned long long)o.fourth,(unsigned long long)o.row);
        fflush(stdout);
        blocks+=orbit.size();total+=o.fourth*orbit.size();
    }
    assert(blocks==36 && total<(1ULL<<62));
    printf("full rows %d total %llu\n",n,(unsigned long long)total);
}
#endif
