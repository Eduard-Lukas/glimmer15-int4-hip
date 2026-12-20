#pragma once
#include "glimmer/kernels/linear.cuh"

namespace glimmer::draft {
// HIP/gfx1100 scalar fallback for the joint K/V context+noise product.
// Each block still owns 32 output columns, one of eight K splits and the
// K or V weight (blockIdx.z); results are written to the same FP32
// partial layout consumed by joint_finish.
using U=unsigned;
__device__ __forceinline__ float kv_half(uint16_t bits){
    return __half2float(__ushort_as_half(bits));
}
__device__ __forceinline__ float kv_nibble(const linear::Weight& w,int n,int col){
    size_t byte=w.l.code(n,col);
    U b=(U)w.codes[byte];
    int nib=(col&1)?(int)(b>>4):(int)(b&15);
    return float(nib);
}
__global__ void joint_product(linear::Weight k,linear::Weight v,const B* ctx,
                              const B* noise,float* partial,int width){
    int z=blockIdx.z,y=blockIdx.y;
    const linear::Weight& w=z?v:k;
    int groups=w.l.groups();
    int first=y*groups/8,last=(y+1)*groups/8;
    constexpr int cols=32; // four original 8-column warps per block
    for(int o=threadIdx.x;o<cols*M*2;o+=blockDim.x){
        int u=o&1;
        int q=o>>1;
        int row=q%M;
        int cn=q/M;
        int n=blockIdx.x*cols+cn;
        float acc=0.f;
        if(n<width&&n<w.l.n){
            const B* in=(u?noise:ctx)+size_t(row)*H;
            for(int g=first;g<last;g++){
                Params p=w.meta[w.l.param(n,g*256)];
                float scale=kv_half(p.scale),offset=kv_half(p.offset);
                int col0=g*256;
                for(int kk=0;kk<256;kk++){
                    int col=col0+kk;
                    if(col>=w.l.k)break;
                    float wv=float(B((kv_nibble(w,n,col)+offset)*scale));
                    acc+=float(in[col])*wv;
                }
            }
        }
        partial[(((size_t(z*2+u)*8+y)*M+row)*width)+n]=acc;
    }
}
__global__ void joint_finish(const float* x,B* k,B* v,B* ck,B* cv,int size){
    int i=blockIdx.x*256+threadIdx.x;
    int j=blockIdx.y;
    float a=0;
    #pragma unroll
    for(int u=0;u<8;u++)a+=x[(j*8+u)*size+i];
    (j==0?ck:j==1?k:j==2?cv:v)[i]=B(a);
}
}
