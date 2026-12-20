#include <math_constants.h>
#include "glimmer/kernels/norm_internal.cuh"
#include "glimmer/target/target_engine.hpp"

namespace glimmer::target {
namespace {
// HIP/gfx1100 scalar fallback for the wide-prefill M16 flash attention.
// The public layout (Partial, decoded K/V staging) and the M16 split
// semantics are preserved; probabilities are accumulated in FP32 per
// lane instead of two-part BF16 tensor-core fragments.
using Word=unsigned;
__device__ __forceinline__ void expand_kv(const KV32& kk,const KV32& vv,int part,
                                          B* kb,B* vb){
    int first=part*8;
    #pragma unroll
    for(int j=0;j<8;j++){
        kb[j]=kk.get(first+j);
        vb[j]=vv.get(first+j);
    }
}
__global__ void expand(Cache c,int rows,uint4* k,uint4* v){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if((c.error&&*c.error)||i>=(*c.pos+rows)*c.kv()*16)return;
    expand_kv(((KV32*)c.k)[i/4],((KV32*)c.v)[i/4],i%4,
              (B*)k+i*8,(B*)v+i*8);
}
template<bool Global,int G>
__global__ __launch_bounds__(G*32) void flash(Cache c,int rows,int chunk,const B* q,Partial* p){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int pos=*c.pos+blockIdx.z*16;
    rows=min(rows-int(blockIdx.z)*16,16);
    if(rows<=0)return;
    const B* qtile=q+size_t(blockIdx.z)*16*c.heads*128;
    Partial* ptile=p+size_t(blockIdx.z)*16*c.heads*gridDim.x;
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+blockIdx.x*chunk;
    int end=min(pos+rows,start+chunk);
    int first=Global?start:max(start,(max(0,pos-2047)/16)*16);
    bool bad=c.error&&*c.error;
    int h=blockIdx.y*G+warp;
    if(end<=first||bad){
        if(h<c.heads&&lane==0)
            for(int r=0;r<rows;r++)ptile[(r*c.heads+h)*gridDim.x+blockIdx.x].mass=0.f;
        return;
    }
    if(h>=c.heads)return;
    for(int r=0;r<rows;r++){
        const B* qrow=qtile+(r*c.heads+h)*128;
        float a[4],y[4]={};
        #pragma unroll
        for(int j=0;j<4;j++)a[j]=float(qrow[lane+32*j]);
        float peak=-CUDART_INF_F,mass=0.f;
        int rowpos=pos+r;
        for(int at=first;at<end;++at){
            if(!(at<=rowpos))continue;
            if(!(Global||rowpos-at<2048))continue;
            int kbase=c.index(at,h/16)*128;
            float k[4],v[4];
            #pragma unroll
            for(int j=0;j<4;j++){
                int d=lane+32*j;
                k[j]=float(((const B*)c.k)[kbase+d]);
                v[j]=float(((const B*)c.v)[kbase+d]);
            }
            float dot=0.f;
            #pragma unroll
            for(int j=0;j<4;j++)dot+=a[j]*k[j];
            #pragma unroll
            for(int d=16;d;d>>=1)dot+=__shfl_xor_sync(~0u,dot,d);
            dot*=0.08838834764831845f;
            float top=fmaxf(peak,dot);
            float oldw=expf(peak-top),addw=expf(dot-top);
            mass=mass*oldw+addw;
            peak=top;
            #pragma unroll
            for(int j=0;j<4;j++)y[j]=y[j]*oldw+v[j]*addw;
        }
        Partial& dst=ptile[(r*c.heads+h)*gridDim.x+blockIdx.x];
        if(lane==0){dst.peak=peak;dst.mass=mass;}
        #pragma unroll
        for(int j=0;j<4;j++)dst.y[lane+32*j]=y[j];
    }
}

// Parallel prefix of maxima, followed by the original ordered FP32
// recurrence. All 128 columns share one pair of factors per split.
__global__ void combine(int n,const Partial* p,const B* gate,B* out){
    __shared__ float prev[4],a[1024],w[1024],den[1024];
    int d=threadIdx.x,idx=blockIdx.x*128+d;
    p+=blockIdx.x*n;
    float last=-CUDART_INF_F;
    for(int k=0;k<n;k+=128){
        int i=k+d;
        float mass=i<n?p[i].mass:0;
        float peak=mass?p[i].peak:-CUDART_INF_F,top=fmaxf(last,peak);
        #pragma unroll
        for(int j=1;j<32;j*=2){
            float x=__shfl_up_sync(~0u,top,j);
            if(d%32>=j)top=fmaxf(x,top);
        }
        if(d%32==31)prev[d/32]=top;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j++){
            if(d/32>j)top=fmaxf(top,prev[j]);
        }
        float old=__shfl_up_sync(~0u,top,1);
        if(!(d%32)){
            old=last;
            for(int j=0;j<d/32;j++)old=fmaxf(old,prev[j]);
        }
        last=fmaxf(fmaxf(prev[0],prev[1]),fmaxf(prev[2],prev[3]));
        a[i]=mass?expf(old-top):1.f;
        w[i]=mass?expf(peak-top):0.f;
        den[i]=mass;
        __syncthreads();
    }
    float y=0,mass=0;
    #pragma unroll 8
    for(int i=0;i<n;i++){
        float v=den[i]?p[i].y[d]:0.f;
        y=y*a[i]+v*w[i];
        mass=mass*a[i]+den[i]*w[i];
    }
    B sig=B(1.f/(1.f+expf(-float(gate[idx]))));
    out[idx]=B(float(B(y/mass))*float(sig));
}
template<int N>
__global__ void post(B* out,Quant z){
    B v[N];
    #pragma unroll
    for(int i=0;i<N;i++)v[i]=out[(blockIdx.x*N+i)*512+threadIdx.x];
    emit(v,N*512,nullptr,z);
}

__global__ void offset(int *dst,const int *src,int skip){*dst=*src+skip;}
} // namespace

void prefill_attention(Cache c,int m,int chunk,Workspace& w,Quant z,cudaStream_t st){
    if(!w.cursor)throw std::invalid_argument("wide prefill cursor");
    // The 2176-position ring must hold both the preceding 2047 keys and
    // the new rows until attention finishes. Global KV is not circular.
    int stride=c.global?m:128,n=splits(c,chunk);
    auto pos=c.pos;
    for(int i=0;i<m;i+=stride){
        auto q=w.q+i*c.heads*128;
        if(i){
            offset<<<1,1,0,st>>>(w.cursor,pos,i);
            c.pos=w.cursor;
        }
        prepare(c,stride,q,w.k+i*c.kv()*128,w.v+i*c.kv()*128,st);
        int off=i*c.heads*128;
        if(n>1024||(c.global&&!w.decoded_k)||std::getenv("GLIMMER_STRICT_FP32")){
            for(int j=0;j<stride;j+=128){
                offset<<<1,1,0,st>>>(w.cursor,pos,i+j);
                auto sub=c;sub.pos=w.cursor;
                attention(sub,128,chunk,q+j*c.heads*128,w.gate+off+j*c.heads*128,
                          w.x+off+j*c.heads*128,w.partial,{},st);
            }
        }else{
            dim3 grid(n,c.heads/4,stride/16);
            if(c.global){
                expand<<<(c.bucket*c.kv()*16+255)/256,256,0,st>>>(c,stride,(uint4*)w.decoded_k,(uint4*)w.decoded_v);
                auto view=c;
                view.k=w.decoded_k;view.v=w.decoded_v;
                flash<true,4><<<grid,128,0,st>>>(view,stride,chunk,q,w.partial);
            }else flash<false,4><<<grid,128,0,st>>>(c,stride,chunk,q,w.partial);
            combine<<<stride*c.heads,128,0,st>>>(n,w.partial,w.gate+off,w.x+off);
        }
    }
    if(z.a||z.amax){
        if(c.heads==32)post<8><<<m,512,0,st>>>(w.x,z);
        else if(c.heads==16)post<4><<<m,512,0,st>>>(w.x,z);
        else post<2><<<m,512,0,st>>>(w.x,z);
    }
}
} // namespace glimmer::target
