// Conditional Walsh estimates for every pair of input values and source positions.
#define main old_local_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
using I=int64_t;
alignas(64) I W[256][256],H1[256][256],Z[256][256];
alignas(64) int J[256][256][256],L[256][256],G0[256][256],Map[4][256];
void fwt(I (&A)[256][256]){
    for(int t=1;t<256;t*=2)
        for(int g=0;g<256;g+=2*t)
            for(int i=g;i<g+t;i++)
                for(int j=0;j<256;j++){
                    I x=A[i][j],y=A[i+t][j];A[i][j]=x+y;A[i+t][j]=x-y;
                }
}
void transform(I (&A)[256][256],I (&C)[256][256]){
    memcpy(Z,A,sizeof Z);
    fwt(Z);
    for(int i=1;i<256;i++)for(int j=0;j<256;j++){
        I v=Z[0][j]+Z[masks[i]][j];
        assert(v%2==0);
        C[j][i]=v/2+A[i][j];
    }
}
I peak(){
    transform(W,H1);transform(H1,W);
    I p=0;
    for(int i=1;i<256;i++)for(int j=1;j<256;j++)p=std::max(p,W[i][j]>0?W[i][j]:-W[i][j]);
    return p;
}
int main(){
    init();
    for(int r=0;r<4;r++)for(int i=1;i<256;i++)Map[r][i]=mul(mc(0,r),aff(inv[i]));
    for(int a=1;a<256;a++){
        int u[256]={};
        for(int z=1;z<256;z++)u[z]=E[a][z];
        for(int d=1;d<256;d*=2)for(int i=0;i<256;i+=2*d)for(int j=i;j<i+d;j++){
            int x=u[j],y=u[j+d];u[j]=x+y;u[j+d]=x-y;
        }
        for(int t=1;t<256;t++){assert(abs(u[t])<=16);L[t][a]=u[t];}
        for(int b=1;b<256;b++){
            int v[256]={};
            for(int z=1;z<256;z++)v[z]=E[a][z]*E[b][z];
            for(int d=1;d<256;d*=2)for(int i=0;i<256;i+=d*2)for(int j=i;j<i+d;j++){
                int x=v[j],y=v[j+d];v[j]=x+y;v[j+d]=x-y;
            }
            for(int t=1;t<256;t++){J[t][a][b]=v[t];assert(abs(v[t])<=28);}
            G0[a][b]=v[0];assert(v[0]<=130);
        }
    }
    for(int p=0;p<4;p++)for(int r=p;r<4;r++){
        int main[256][256]={},same[256][256]={};
        for(int i=1;i<256;i++)for(int j=1;j<256;j++){
            int v=1;
            for(int s=1;s<4;s++){
                int x=Map[(p-s+4)%4][i],y=Map[(r-s+4)%4][j];
                v*=G0[x][y]; same[i][j]+=(x==y);
            }
            main[i][j]=v;
        }
        I m1=0,m2=0,m3=0,m4=0,m5=0,m6=0,m7=0;
        I rowmass[3][256]={},colmass[3][256]={};
        for(int t=1;t<256;t++){
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                int x=Map[p][i],y=Map[r][j];
                W[i][j]=I(J[t][x][y])*main[i][j]-I(1<<17)*(L[t][x]+L[t][y]);
            }
            transform(W,H1);transform(H1,W);
            for(int i=1;i<256;i++){
                I row=0;
                for(int j=1;j<256;j++){
                    I v=std::llabs(W[i][j]);
                    m1=std::max(m1,v);
                    // Round up on the signed magnitude grid 2^15.
                    I s=(v+(I(1)<<23)-1)>>23;
                    assert(s<256);
                    row+=s*s*s*s;
                    // Include the omitted centering correction.
                    s+=1;
                    I y=s*s;
                    for(int h=0;h<3;h++){
                        rowmass[h][i]+=y; colmass[h][j]+=y; y*=s;
                    }
                }
                m7=std::max(m7,row);
            }
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                I v=J[t][Map[p][i]][Map[r][j]];
                W[i][j]=v*v*((I(1)<<std::min(same[i][j],2))-1);
            }
            m2=std::max(m2,peak());
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                I v=J[t][Map[p][i]][Map[r][j]];
                W[i][j]=v*v;
            }
            m3=std::max(m3,peak());
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                I a=Map[p][i],b=Map[r][j];
                I v=J[t][a][b];
                I h=2*v-L[t][a]-L[t][b]; // denominator 128
                W[i][j]=h*h;
            }
            m4=std::max(m4,peak());
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                I v=std::abs(J[t][Map[p][i]][Map[r][j]]);
                W[i][j]=v*v*v*(1+(same[i][j]>0));
            }
            m5=std::max(m5,peak());
            for(int i=1;i<256;i++)for(int j=1;j<256;j++){
                I v=J[t][Map[p][i]][Map[r][j]];
                W[i][j]=v*v*v*v;
            }
            m6=std::max(m6,peak());
        }
        printf("%d %d",p,r);
        for(auto h:{m1,m2,m3,m4,m5,m6,m7})printf(" %lld",(long long)h);
        for(int h=0;h<3;h++){
            I u=0;
            for(int i=1;i<256;i++)u=std::max({u,rowmass[h][i],colmass[h][i]});
            printf(" %lld",(long long)u);
        }
        putchar(10);fflush(stdout);
    }
}
