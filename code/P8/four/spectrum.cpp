// All six simultaneous pair masses and their squared masses at weight three.
#define main unused_event_main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#include "../dense/new_local_events.cpp"
#pragma clang diagnostic pop
#undef main
struct Table {
    B A[256][256]={},B0[256][256]={};
    void set(int i,int j){
        int h=mc(i,0),k=mc(i,1),r=mc(j,0),s=mc(j,1);
        int d=inv[mul(h,s)^mul(k,r)];
        assert(d);
        for(int z=1;z<256;z++){
            int p=mul(mc(i,2),z),u=mul(mc(j,2),z);
            int v=mul(d,mul(s,p)^mul(k,u));
            int w=mul(d,mul(r,p)^mul(h,u));
            assert((mul(h,v)^mul(k,w))==p);
            assert((mul(r,v)^mul(s,w))==u);
            for(int a=1;a<256;a++){A[a][z]=E[a][v];B0[a][z]=E[a][w];}
        }
    }
};
int main(){
    init();std::vector<Table> T(6);
    int idx=0;
    for(int i=0;i<4;i++)for(int j=0;j<i;j++)T[idx++].set(i,j);
    int n=0,bests[5]={}; std::vector<int> hist(32768);
    B R[6][256];
    for(int a=1;a<256;a++)for(int b=1;b<256;b++){
        for(int i=0;i<6;i++)for(int t=0;t<256;t++)
            R[i][t]=T[i].A[a][t]*T[i].B0[b][t];
        for(int c=1;c<256;c++){
            int mass=0,m2=0,c2=0;
            for(int i=0;i<6;i++){
                int m=0,coll=0;
                for(int t=0;t<256;t++){
                    int v=R[i][t]*E[c][t];
                    m+=v;coll+=v*v;
                }
                mass+=m;m2+=m*m;c2+=coll;
            }
            int entries[5]={mass,m2,c2,2048*m2-2*65025*mass+6*2097152,255*c2-m2};
            for(int i=0;i<5;i++)bests[i]=std::max(bests[i],entries[i]);
            // Upper endpoints in units of 1024 for the centred sum.
            assert(entries[3]>=0 && entries[3]<=22303122);
            hist[(entries[3]+1023)/1024]++;
            n++;
        }
    }
    printf("inputs %d mass %d m2 %d c2 %d center %d v %d\n",n,bests[0],bests[1],bests[2],bests[3],bests[4]);
    for(int j=0;j<(int)hist.size();j++) if(hist[j]) printf("%d %d\n",1024*j,hist[j]);
}
