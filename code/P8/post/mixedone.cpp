// Scaled fourth moments of q FR on one nonzero mask versus two input bytes.
#define SHARP_G_SKIP_MAIN
#include "mixed.cpp"
using U=uint64_t;
int A1[65536],F1[65536],T1[65536];
U powers[65536];
void run(int c,int d){
    memset(powers,0,sizeof powers);
    for(int r=0;r<4;r++){
        int X[65536];
        for(int i=0;i<65536;i++){
            B x=aff(inv[i>>8]),y=aff(inv[i&255]);
            X[i]=mul(mc(r,c),x)^mul(mc(r,d),y);
        }
        for(int p=1;p<256;p++){
            for(int i=0;i<65536;i++)
                A1[i]=(i>=256 && (i&255)) ? V[p][X[i]]:0;
            memcpy(F1,A1,sizeof A1);
            wide(F1);
            for(int i=0;i<256;i++)for(int j=0;j<256;j++)
                T1[256*j+i]=(F1[j]+F1[256*masks[i]+j])/2+A1[256*i+j];
            memcpy(F1,T1,sizeof T1);
            wide(F1);
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                int h=(F1[j]+F1[256*masks[i]+j])/2+T1[256*i+j];
                U v=abs(h)/16+1;
                assert(v<=351);
                powers[256*i+j]+=v*v*v*v;
            }
        }
    }
    U total=0,square=0,worst=0;
    for(int i=0;i<65536;i++){
        total+=powers[i];
        U g=(powers[i]+(1<<18)-1)>>18;
        assert(g<(1<<24));
        square+=g*g;
        worst=std::max(worst,g);
    }
    U diagonal=0,peak=0,off=0,offpeak=0,offsquare=0;
    for(int i=1;i<=255;i++)for(int j=1;j<=255;j++){
        U t=powers[256*i+j];
        if(i==j){diagonal+=t;peak=std::max(peak,t);}
        else{off+=t;offpeak=std::max(offpeak,t);U z=(t+(1<<18)-1)>>18;offsquare+=z*z;}
    }
    std::array<U,255> row;
    for(int i=1;i<=255;i++){
        std::array<U,255> v;
        for(int j=1;j<=255;j++)v[j-1]=powers[256*i+j];
        std::sort(v.rbegin(),v.rend());
        U val=v[0];
        for(int j=0;j<127;j++)val+=v[j];
        row[i-1]=val;
    }
    std::sort(row.rbegin(),row.rend());
    U bound=row[0];
    for(int j=0;j<127;j++)bound+=row[j];
    printf("conditional %llu offsquare %llu\n",bound,offsquare);
    printf("diag %llu max %llu off %llu max %llu\n",diagonal,peak,off,offpeak);
    printf("positions %d%d total %llu square %llu max %llu\n",c,d,total,square,worst);
}
int main(){
    init();
    for(int i=1;i<256;i++){
        V[i][0]=64;
        for(int x=1;x<256;x++){
            int t=0;
            for(int y=1;y<256;y++)t+=2*E[x][y]*(1-2*tr(mul(i,y)));
            assert(t%4==0 && abs(t)<=32);V[i][x]=t/4;
        }
    }
    run(0,1);run(0,2);
}
