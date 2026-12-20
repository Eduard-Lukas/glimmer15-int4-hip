#pragma once
#include "attn_prep.cuh"
#include <math_constants.h>
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_bf16.h>
#endif

namespace glimmer::target {

// WMMA decode/prefill attention for local (ring) caches, chunk=256.
// One CTA per (split, head, 16-row tile), 8 warps. Warp 0 computes the
// QK^T tile on gfx11 BF16 WMMA (FP32 accumulate) and the online-softmax
// state; all 8 warps split the scalar FP32 P*V update (2 rows per warp).
// Partial layout matches the scalar kernels (unnormalized y + peak + mass).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define GLIMMER_WMMA_ATTN 1
using wa_bf16x16=__bf16 __attribute__((ext_vector_type(16)));
using wa_f32x8=float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ wa_bf16x16 wa_load16(const __nv_bfloat16* p){
    uint4 a=*reinterpret_cast<const uint4*>(p),b=*reinterpret_cast<const uint4*>(p+8);
    unsigned w[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    return __builtin_bit_cast(wa_bf16x16,w);
}
__device__ __forceinline__ wa_bf16x16 wa_zero16(){
    unsigned w[8]={0,0,0,0,0,0,0,0};
    return __builtin_bit_cast(wa_bf16x16,w);
}
__device__ __forceinline__ wa_f32x8 wa_wmma(wa_bf16x16 a,wa_bf16x16 b,wa_f32x8 c){
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);
}
#else
#define GLIMMER_WMMA_ATTN 0
#endif

template<bool Global>
__global__ __launch_bounds__(256) void wmma_decode_attn(Cache c,int m,const __nv_bfloat16* q,Partial* p){
#if GLIMMER_WMMA_ATTN
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31,lane_lo=lane&15,lane_hi=lane>>4;
    const int h=blockIdx.y;
    const int ztile=int(blockIdx.z);
    const int mleft=m-ztile*16;
    if(mleft<=0)return;
    const int pos=*c.pos+ztile*16;
    const bool bad=c.error&&*c.error;
    const int start=Global?int(blockIdx.x)*256
                        :(max(0,pos-2047)/256)*256+int(blockIdx.x)*256;
    const int end=bad?start:min(start+256,pos+mleft);
    __shared__ float ps[16][16];
    __shared__ float as[16], pk[16], ms[16];
    __shared__ alignas(16) __nv_bfloat16 qs[16][136], ks[16][136];
    __shared__ float vs[16][136];

    float y[2][4];
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int j=0;j<4;j++)y[r][j]=0.f;
    }
    float peak[8], mass[8];
    if(warp==0){
        #pragma unroll
        for(int i=0;i<8;i++){peak[i]=-CUDART_INF_F;mass[i]=0.f;}
        if(lane==0){
            #pragma unroll
            for(int r=0;r<16;r++){pk[r]=-CUDART_INF_F;ms[r]=0.f;as[r]=1.f;}
        }
    }

    const int kvhead=h>>4;
    const int rb=warp*2;
    const int tid=int(threadIdx.x), lrow=tid>>4, lchunk=tid&15;
    {
        uint4 z={0,0,0,0};
        uint4 qv=z;
        if(lrow<mleft)
            qv=*reinterpret_cast<const uint4*>(q+((size_t)(ztile*16+lrow)*c.heads+h)*128+lchunk*8);
        *reinterpret_cast<uint4*>(&qs[lrow][lchunk*8])=qv;
    }
    __syncthreads();

    for(int key_base=start;key_base<end;key_base+=16){
        {
            union Chunk { uint4 u; __nv_bfloat16 b[8]; };
            Chunk kc,vc; kc.u={0,0,0,0}; vc.u={0,0,0,0};
            const int at=key_base+lrow;
            if(at<end){
                const int slot=c.index(at,kvhead);
                if constexpr(Global){
                    const KV32* bk=((const KV32*)c.k)+(size_t)slot*4;
                    const KV32* bv=((const KV32*)c.v)+(size_t)slot*4;
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        const int d=lchunk*8+j;
                        kc.b[j]=bk[d>>5].get(d&31);
                        vc.b[j]=bv[d>>5].get(d&31);
                    }
                }else{
                    const size_t off=(size_t)slot*128+lchunk*8;
                    kc.u=*reinterpret_cast<const uint4*>((const __nv_bfloat16*)c.k+off);
                    vc.u=*reinterpret_cast<const uint4*>((const __nv_bfloat16*)c.v+off);
                }
            }
            *reinterpret_cast<uint4*>(&ks[lrow][lchunk*8])=kc.u;
            #pragma unroll
            for(int j=0;j<8;j++) vs[lrow][lchunk*8+j]=float(vc.b[j]);
        }
        __syncthreads();
        if(warp==0){
            wa_f32x8 acc={0,0,0,0,0,0,0,0};
            const int kcol=key_base+lane_lo;
            #pragma unroll
            for(int kt=0;kt<128;kt+=16){
                wa_bf16x16 a=wa_load16(&qs[lane_lo][kt]);
                wa_bf16x16 b=wa_load16(&ks[lane_lo][kt]);
                acc=wa_wmma(a,b,acc);
            }
            float wloc[8];
            #pragma unroll
            for(int i=0;i<8;i++){
                const int r=2*i+lane_hi;
                float s=acc[i]*0.08838834764831845f;
                const int rowpos=pos+r;
                bool ok=(r<mleft)&&(kcol<end)&&(kcol<=rowpos);
                if constexpr(!Global)ok=ok&&(rowpos-kcol<2048);
                if(!ok)s=-CUDART_INF_F;
                float mx=s;
                #pragma unroll
                for(int d=8;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d));
                const bool any=mx>-CUDART_INF_F;
                const float np=any?fmaxf(peak[i],mx):peak[i];
                const float al=any?expf(peak[i]-np):1.f;
                const float w=(any&&s>-CUDART_INF_F)?expf(s-np):0.f;
                float sum=w;
                #pragma unroll
                for(int d=8;d;d>>=1)sum+=__shfl_xor_sync(~0u,sum,d);
                if(any){
                    mass[i]=__fmaf_rn(mass[i],al,sum);
                    peak[i]=np;
                    wloc[i]=w;
                    if(lane_lo==0)as[r]=al;
                }else{
                    wloc[i]=0.f;
                    if(lane_lo==0)as[r]=1.f;
                }
                if(lane_lo==0){pk[r]=peak[i];ms[r]=mass[i];}
            }
            #pragma unroll
            for(int i=0;i<8;i++)ps[2*i+lane_hi][lane_lo]=wloc[i];
        }
        __syncthreads();
        const float a0=as[rb],a1=as[rb+1];
        #pragma unroll
        for(int j=0;j<4;j++){y[0][j]*=a0;y[1][j]*=a1;}
        #pragma unroll
        for(int k=0;k<16;k++){
            const int at=key_base+k;
            float v[4];
            #pragma unroll
            for(int j=0;j<4;j++)v[j]=vs[k][lane+32*j];
            const float w0=ps[rb][k],w1=ps[rb+1][k];
            #pragma unroll
            for(int j=0;j<4;j++){
                y[0][j]=__fmaf_rn(w0,v[j],y[0][j]);
                y[1][j]=__fmaf_rn(w1,v[j],y[1][j]);
            }
        }
        __syncthreads();
    }
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++){
        const int r=rb+rr;
        if(r>=mleft)continue;
        Partial& d=p[((size_t)(ztile*16+r)*c.heads+h)*gridDim.x+blockIdx.x];
        #pragma unroll
        for(int j=0;j<4;j++)d.y[lane+32*j]=y[rr][j];
        if(lane==0){d.peak=pk[r];d.mass=ms[r];}
    }
#endif
}

} // namespace glimmer::target
