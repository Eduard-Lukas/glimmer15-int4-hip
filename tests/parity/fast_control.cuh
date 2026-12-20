// HIP/gfx1100 replacement for the sm86 WMMA oracle: dense single-block
// reference for the 16-token attention fixtures. The math contract is kept
// (FP32 QK scores, two-part BF16 softmax numerator, dense P*V, BF16 output
// rounding with the gated residual); the tensor-core fragment layout and the
// per-instruction accumulation order are not, because gfx1100 WMMA reduces
// differently from mma.sync.m16n8k16 anyway. Fixture comparisons that were
// bit-exact on sm86 are therefore only meaningful as tolerances here.
namespace proof {

__global__ void direct(const B* q,const B* k,const B* v,const B* gate,B* out) {
    const int h=blockIdx.x;
    const int t=threadIdx.x;           // 0..15: one query row per lane
    const int kvh=h/16;
    __shared__ __align__(32) B p[2][16][16];
    __shared__ __align__(32) float den[16];
    if(t<16){
        float s[16],e[16];
        for(int j=0;j<16;j++){
            float dot=0.f;
            if(j<=t){
                const B* qr=q+t*4096+h*128;
                const B* kr=k+j*256+kvh*128;
                for(int c=0;c<128;c++)dot+=float(qr[c])*float(kr[c]);
            }
            s[j]=dot;
        }
        float mx=-INFINITY;
        for(int j=0;j<=t;j++)mx=fmaxf(mx,s[j]);
        const float scale=0.08838834764831845f;
        float part[4]={};
        for(int j=0;j<16;j++){
            e[j]=j<=t?expf(__fmul_rn(s[j],scale)-__fmul_rn(mx,scale)):0.f;
            part[j%8/2]+=e[j];
            p[0][t][j]=B(e[j]);
            p[1][t][j]=B(e[j]-float(p[0][t][j]));
        }
        den[t]=(part[0]+part[1])+(part[2]+part[3]);
    }
    __syncthreads();
    // Each thread owns one output column for all 16 rows.
    for(int c=t;c<128;c+=blockDim.x){
        for(int r=0;r<16;r++){
            float y0=0.f,y1=0.f;
            const B* vr=v+ (kvh*128+c);
            for(int j=0;j<=r;j++){
                const float vv=float(vr[j*256]);
                y0+=float(p[0][r][j])*vv;
                y1+=float(p[1][r][j])*vv;
            }
            const int i=r*4096+h*128+c;
            const float sig=1.f/(1.f+expf(-float(gate[i])));
            out[i]=B(float(B((y0+y1)/den[r]))*float(B(sig)));
        }
    }
}

// CPU implementation of the 512-lane reduction, including both BF16 roundings.
inline vector<B> norm_rows(vector<B> hidden,const vector<B>& branch,
                           const vector<B>& post,const vector<B>& pre) {
    for(int row=0;row<16;row++){
        auto rms=[&](const B* x,float eps){
            float t[512]={};
            for(int i=0;i<6656;i++)t[i%512]+=float(x[i])*float(x[i]);
            for(int w=0;w<16;w++){
                auto* a=t+32*w;
                for(int step=16;step;step/=2)
                    for(int i=0;i<step;i++)a[i]+=a[i+step];
                t[w]=a[0];
            }
            for(int step=8;step;step/=2)
                for(int i=0;i<step;i++)t[i]+=t[i+step];
            return 1.f/sqrtf(t[0]/6656.f+eps);
        };
        auto* x=hidden.data()+row*6656;
        auto* y=branch.data()+row*6656;
        float a=rms(y,1e-8f);
        for(int i=0;i<6656;i++){
            B z=B(float(y[i])*a*float(B(1.f+float(post[i]))));
            x[i]=B(float(x[i])+float(z));
        }
        if(!pre.empty()){
            float b=rms(x,1e-5f);
            for(int i=0;i<6656;i++)x[i]=B(float(x[i])*b*float(B(1.f+float(pre[i]))));
        }
    }
    return hidden;
}
inline void report(const string& name, const vector<B>& cpu,const vector<B>& dense){
    require(cpu.size()==dense.size(),"proof shape");
    int diff=0;
    for(size_t i=0;i<cpu.size();i++)diff+=!!memcmp(&cpu[i],&dense[i],sizeof(B));
    cout<<"PROOF "<<name<<" CPU to dense change="<<diff<<"/"<<cpu.size()<<"\n";
}
}
