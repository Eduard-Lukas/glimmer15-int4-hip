#pragma once
#include "attn_prep.cuh"
#include <math_constants.h>
namespace glimmer::target {
// HIP/gfx1100 scalar fallbacks for the sm86 attention tile kernels. The
// public kernel template signatures and the Partial layout are unchanged;
// the tensor-core mma.sync/ldmatrix/cp.async bodies are replaced by
// warp-owned online softmax in FP32 (4 dimensions per lane).
using Word=unsigned;

// One (query row, head, split) partial. All 32 lanes of a warp execute
// together: lane `lane` owns dimensions lane+32*j (j=0..3). Query qrow
// points at 128 BF16 values. posbase is the position of the first row in
// the 16-row tile (used to select Draft context/noise buffers) and rowpos
// is this row's absolute position. Keys are visited in ascending order.
template<bool Global,bool Draft=false>
__device__ __forceinline__ void attn_split_row(const Cache& c,const B* qrow,
        const B* nk,const B* nv,int h,int posbase,int rowpos,int start,int end,
        int lane,Partial& dst){
    float a[4],y[4]={};
    #pragma unroll
    for(int j=0;j<4;j++)a[j]=float(qrow[lane+32*j]);
    float peak=-CUDART_INF_F,mass=0.f;
    if(!(c.error&&*c.error)){
        for(int at=start;at<end;++at){
            if(!(Draft||at<=rowpos))continue;
            if(!(Global||rowpos-at<2048))continue;
            float k[4],v[4];
            if constexpr(Draft){
                const B* kb;const B* vb;int kbase;
                if(at<posbase){
                    kb=(const B*)c.k;vb=(const B*)c.v;
                    kbase=((at%2048)*8+h/4)*128;
                }else{
                    kb=nk;vb=nv;
                    kbase=((at-posbase)*(c.heads/4)+h/4)*128;
                }
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    k[j]=float(kb[kbase+d]);
                    v[j]=float(vb[kbase+d]);
                }
            }else if constexpr(Global){
                int kbase=c.index(at,h/16)*4;
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    const KV32& kk=((const KV32*)c.k)[kbase+d/32];
                    const KV32& vv=((const KV32*)c.v)[kbase+d/32];
                    k[j]=float(kk.get(d%32));
                    v[j]=float(vv.get(d%32));
                }
            }else{
                int kbase=c.index(at,h/16)*128;
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    k[j]=float(((const B*)c.k)[kbase+d]);
                    v[j]=float(((const B*)c.v)[kbase+d]);
                }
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
    }
    if(lane==0){dst.peak=peak;dst.mass=mass;}
    #pragma unroll
    for(int j=0;j<4;j++)dst.y[lane+32*j]=y[j];
}

// Process up to four query rows of one head together, loading K/V once per
// key while keeping each row's online-softmax update order unchanged.
template<bool Global,bool Draft=false,int R=4>
__device__ __forceinline__ void attn_split_rows4(const Cache& c,const B* q0,int qstride,int qcount,
        const B* nk,const B* nv,int h,int posbase,int rowpos0,int start,int end,
        int lane,Partial* dst,int dststride){
    float a[R][4],y[R][4],peak[R],mass[R];
    #pragma unroll
    for(int rr=0;rr<R;++rr){
        bool act=rr<qcount;
        const B* qrow=q0+rr*qstride;
        #pragma unroll
        for(int j=0;j<4;j++)a[rr][j]=act?float(qrow[lane+32*j]):0.f;
        #pragma unroll
        for(int j=0;j<4;j++)y[rr][j]=0.f;
        peak[rr]=-CUDART_INF_F;mass[rr]=0.f;
    }
    if(!(c.error&&*c.error)){
        for(int at=start;at<end;++at){
            float k[4],v[4];
            if constexpr(Draft){
                const B* kb;const B* vb;int kbase;
                if(at<posbase){
                    kb=(const B*)c.k;vb=(const B*)c.v;
                    kbase=((at%2048)*8+h/4)*128;
                }else{
                    kb=nk;vb=nv;
                    kbase=((at-posbase)*(c.heads/4)+h/4)*128;
                }
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    k[j]=float(kb[kbase+d]);
                    v[j]=float(vb[kbase+d]);
                }
            } else if constexpr(Global){
                int kbase=c.index(at,h/16)*4;
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    const KV32& kk=((const KV32*)c.k)[kbase+d/32];
                    const KV32& vv=((const KV32*)c.v)[kbase+d/32];
                    k[j]=float(kk.get(d%32));
                    v[j]=float(vv.get(d%32));
                }
            } else {
                int kbase=c.index(at,h/16)*128;
                #pragma unroll
                for(int j=0;j<4;j++){
                    int d=lane+32*j;
                    k[j]=float(((const B*)c.k)[kbase+d]);
                    v[j]=float(((const B*)c.v)[kbase+d]);
                }
            }
            #pragma unroll
            for(int rr=0;rr<R;++rr){
                int rowpos=rowpos0+rr;
                if(rr<qcount&&(Draft||at<=rowpos)&&(Global||(rowpos-at<2048))){
                    float dot=0.f;
                    #pragma unroll
                    for(int j=0;j<4;j++)dot=__fmaf_rn(a[rr][j],k[j],dot);
                    #pragma unroll
                    for(int d=16;d;d>>=1)dot+=__shfl_xor_sync(~0u,dot,d);
                    dot=__fmul_rn(dot,0.08838834764831845f);
                    float top=fmaxf(peak[rr],dot);
                    float oldw=expf(peak[rr]-top),addw=expf(dot-top);
                    mass[rr]=__fmaf_rn(mass[rr],oldw,addw);
                    peak[rr]=top;
                    #pragma unroll
                    for(int j=0;j<4;j++)y[rr][j]=__fmaf_rn(y[rr][j],oldw,__fmul_rn(v[j],addw));
                }
            }
        }
    }
    #pragma unroll
    for(int rr=0;rr<R;++rr){
        if(rr>=qcount)continue;
        Partial& d=dst[rr*dststride];
        if(lane==0){d.peak=peak[rr];d.mass=mass[rr];}
        #pragma unroll
        for(int j=0;j<4;j++)d.y[lane+32*j]=y[rr][j];
    }
}

template<bool Global,int G,bool Serial,bool Draft=false>
__global__ __launch_bounds__(Serial?32:G*32) void flash(Cache c,int rows,int chunk,const B* q,Partial* p,
        const B* nk=nullptr,const B* nv=nullptr){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int pos=*c.pos+blockIdx.z*16;
    rows=min(rows-int(blockIdx.z)*16,16);
    if(rows<=0)return;
    const B* qtile=q+size_t(blockIdx.z)*16*c.heads*128;
    Partial* ptile=p+size_t(blockIdx.z)*16*c.heads*gridDim.x;
    int start=(Global?0:(max(0,pos-2047)/chunk)*chunk)+blockIdx.x*chunk;
    int end=min(pos+rows,start+chunk);
    bool bad=c.error&&*c.error;
    auto clear=[&](int kk){
        if(lane!=0)return;
        int h=blockIdx.y*G+kk;
        if(h>=c.heads)return;
        for(int r=0;r<rows;r++)ptile[(r*c.heads+h)*gridDim.x+blockIdx.x].mass=0.f;
    };
    if(end<=start||bad){
        if constexpr(Serial){for(int kk=0;kk<G;kk++)clear(kk);}
        else {if(warp<G)clear(warp);}
        return;
    }
    auto run_head=[&](int kk){
        int h=blockIdx.y*G+kk;
        if(h>=c.heads)return;
        if constexpr(!Draft&&!Serial){
            for(int r=0;r<rows;r+=8){
                int cnt=min(8,rows-r);
                attn_split_rows4<Global,false,8>(c,qtile+((size_t)r*c.heads+h)*128,
                        c.heads*128,cnt,nk,nv,h,pos,pos+r,start,end,lane,
                        &ptile[((size_t)r*c.heads+h)*gridDim.x+blockIdx.x],
                        c.heads*gridDim.x);
            }
        }else for(int r=0;r<rows;r++){
            Partial& dst=ptile[(r*c.heads+h)*gridDim.x+blockIdx.x];
            attn_split_row<Global,Draft>(c,qtile+(r*c.heads+h)*128,nk,nv,h,pos,pos+r,
                                         start,end,lane,dst);
        }
    };
    if constexpr(Serial){
        // Decode: one warp serves all G heads of the 16-row tile.
        for(int kk=0;kk<G;kk++)run_head(kk);
    }else{
        if(warp<G)run_head(warp);
    }
}

}
