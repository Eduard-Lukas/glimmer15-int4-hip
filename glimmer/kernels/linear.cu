// HIP/gfx1100 implementation of the glimmer15 linear contract.
//
// The compute kernels keep the verified gfx11 WMMA fragment conventions
// (16x16x16 BF16 -> F32 and 16x16x16 I8 -> I32). Every Job option of the
// sm86 reference is honoured: split / compact / quarters / half_sums /
// q_split / swiglu / single_silu / direct / head, with the reference
// partial layout and ordered reductions. Bit patterns differ from sm86
// because the tensor-core accumulation order differs, but the arithmetic
// contract (term(), swish(), logit(), quantize()) follows the reference.
#include "linear.cuh"
#include <hip/hip_runtime.h>
#include <cmath>
#include <climits>
#include <cstdint>
#include <algorithm>
#include <cstring>

namespace glimmer::linear {
namespace {
using U=unsigned;

__device__ __forceinline__ float bfval(bf x){ return __bfloat162float(x); }
__device__ __forceinline__ bf tobf(float x){ return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rounded(float x){ return bfval(tobf(x)); }
__device__ __forceinline__ float swish(float g,float u,bool single){
    g=rounded(g);
    if(single) return rounded((g*(1.f/(1.f+expf(-g))))*rounded(u));
    return rounded(rounded(g/(1.f+expf(-g)))*rounded(u));
}
__device__ __forceinline__ float2 decode(Params p){
    return {__half2float(__ushort_as_half(p.scale)),__half2float(__ushort_as_half(p.offset))};
}
// Same explicit rounding sequence as the reference term().
__device__ __forceinline__ float term(int j,int a,float2 p){
    return __fmul_rn(p.x,__fadd_rn(float(j),__fmul_rn(p.y,float(a))));
}
__device__ __forceinline__ float logit(float x,Head mode){
    x=rounded(x);
    return mode==Head::draft16?x:20.f*tanhf((x*0.19611613513818404f)/20.f);
}
__host__ __device__ __forceinline__ int split_begin(int g,int split,int rank){
    return (rank*g)/split;
}
__host__ __device__ __forceinline__ bool valid_k(int k,int phase){
    return k>=128&&k<=33280&&k%128==0&&(phase==0||phase==128);
}
__device__ __forceinline__ float2 param_at(const Weight& w,int row,int g){
    const int G=w.l.groups();
    return decode(w.meta[(size_t(row/8)*G+g)*8+(row&7)]);
}

// Output geometry: swiglu output width is w[0].l.n, otherwise the sum of
// all weight widths (with per-weight offsets for direct[]).
struct Shape { int outw; int offset[4]; };
__host__ __device__ __forceinline__ Shape make_shape(const Job& job){
    Shape s{}; s.offset[0]=s.offset[1]=s.offset[2]=s.offset[3]=0;
    if(job.swiglu){ s.outw=job.w[0].l.n; return s; }
    int w=0;
    for(int i=0;i<job.count;i++){ s.offset[i]=w; w+=job.w[i].l.n; }
    s.outw=w;
    return s;
}
__device__ __forceinline__ void store_value(const Job& job,const Shape& s,
                                            int row,int col,float v){
    if(job.out) job.out[(size_t)row*s.outw+col]=v;
    if(job.direct[0]){
        int w=(col>=s.offset[1])+(col>=s.offset[2])+(job.count==4&&col>=s.offset[3]);
        job.direct[w][(size_t)row*job.w[w].l.n+(col-s.offset[w])]=tobf(v);
    } else if(job.rounded){
        job.rounded[(size_t)row*s.outw+col]=tobf(v);
    }
}

// ---- gfx11 WMMA primitives (fragment conventions verified against CPU) ----
__device__ __forceinline__ int dot4_u8s8(unsigned w,unsigned a,int acc){
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true,w,true,a,acc,false);
#else
    const signed char* wa=reinterpret_cast<const signed char*>(&w);
    const signed char* aa=reinterpret_cast<const signed char*>(&a);
    return acc+(int)wa[0]*(int)aa[0]+(int)wa[1]*(int)aa[1]+(int)wa[2]*(int)aa[2]+(int)wa[3]*(int)aa[3];
#endif
}
using v4i_t=int __attribute__((__vector_size__(4*sizeof(int))));
using v8i_t=int __attribute__((__vector_size__(8*sizeof(int))));
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define GLIMMER_HIP_WMMA_I8 1
__device__ __forceinline__ v8i_t wmma_i8(v4i_t a,v4i_t b,v8i_t c){
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c,false);
}
#else
#define GLIMMER_HIP_WMMA_I8 1
__device__ __forceinline__ v8i_t wmma_i8(v4i_t a,v4i_t b,v8i_t c){ (void)a;(void)b;return c; }
#endif
__device__ __forceinline__ void load_a8_frag(const Weight& w,int row,int kb,v4i_t& a0,v4i_t& a1){
#if GLIMMER_HIP_WMMA_I8
    unsigned words[8]={0,0,0,0,0,0,0,0};
    if(row<w.l.n){
        const int k=w.l.k;
        size_t tile=(size_t)(row>>3)*(k/32)+(kb>>5);
        size_t base=tile*128+(row&7)*16;
        uint4 v=*reinterpret_cast<const uint4*>(w.codes+base);
        auto pack4=[](unsigned two)->unsigned{
            unsigned lo=two&0xffu,hi=(two>>8)&0xffu;
            return (lo&15u)|((lo>>4)<<8)|((hi&15u)<<16)|((hi>>4)<<24);
        };
        words[0]=pack4(v.x&0xffffu); words[1]=pack4(v.y&0xffffu);
        words[2]=pack4(v.z&0xffffu); words[3]=pack4(v.w&0xffffu);
        words[4]=pack4(v.x>>16);     words[5]=pack4(v.y>>16);
        words[6]=pack4(v.z>>16);     words[7]=pack4(v.w>>16);
    }
    a0[0]=(int)words[0]; a0[1]=(int)words[1]; a0[2]=(int)words[2]; a0[3]=(int)words[3];
    a1[0]=(int)words[4]; a1[1]=(int)words[5]; a1[2]=(int)words[6]; a1[3]=(int)words[7];
#else
    (void)w;(void)row;(void)kb;a0[0]=a0[1]=a0[2]=a0[3]=0;a1[0]=a1[1]=a1[2]=a1[3]=0;
#endif
}
__device__ __forceinline__ uint4 load_a8_u4(const Weight& w,int row,int kb){
    if(row>=w.l.n)return make_uint4(0,0,0,0);
    const int k=w.l.k;
    size_t tile=(size_t)(row>>3)*(k/32)+(kb>>5);
    size_t base=tile*128+(row&7)*16;
    return *reinterpret_cast<const uint4*>(w.codes+base);
}
__device__ __forceinline__ v4i_t a8_half(uint4 v,int hi){
    // Expand nibble pairs into bytes with the native v_perm_b32. The
    // selector picks {even,odd} bytes from the two masked words:
    // (e,o) -> [e0,o0,e1,o1] for the low 16 bits and [e2,o2,e3,o3] high.
    const int sel=hi?0x03070206:0x01050004;
    auto one=[](unsigned x,int s)->unsigned{
        const unsigned e=x&0x0f0f0f0fu;
        const unsigned o=(x>>4)&0x0f0f0f0fu;
        return (unsigned)__builtin_amdgcn_perm((int)e,(int)o,s);
    };
    return v4i_t{(int)one(v.x,sel),(int)one(v.y,sel),(int)one(v.z,sel),(int)one(v.w,sel)};
}
__device__ __forceinline__ void load_a8_act_u4(const int8_t* arow,int kb,bool valid,v4i_t& b0,v4i_t& b1){
    b0[0]=b0[1]=b0[2]=b0[3]=0;b1[0]=b1[1]=b1[2]=b1[3]=0;
    if(valid){
        const uint4* up=reinterpret_cast<const uint4*>(arow+kb);
        uint4 q0=up[0],q1=up[1];
        b0[0]=(int)q0.x;b0[1]=(int)q0.y;b0[2]=(int)q0.z;b0[3]=(int)q0.w;
        b1[0]=(int)q1.x;b1[1]=(int)q1.y;b1[2]=(int)q1.z;b1[3]=(int)q1.w;
    }
}
using bf16x16_t=__bf16 __attribute__((ext_vector_type(16)));
using f32x8_t=float __attribute__((ext_vector_type(8)));
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ f32x8_t wmma_bf16(bf16x16_t a,bf16x16_t b,f32x8_t c){
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c);
}
#else
__device__ __forceinline__ f32x8_t wmma_bf16(bf16x16_t a,bf16x16_t b,f32x8_t c){ (void)a;(void)b;return c; }
#endif
__device__ __forceinline__ void load_bf16_frag_x(const bf* x,int row,int k,int kt,int m,bf16x16_t& frag){
    if(row<m){
        const uint4* p=reinterpret_cast<const uint4*>(x+(size_t)row*k+kt);
        uint4 a=p[0],b=p[1];
        unsigned w[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        frag=__builtin_bit_cast(bf16x16_t,w);
    }else{
        #pragma unroll
        for(int i=0;i<16;++i)frag[i]=(__bf16)0.0f;
    }
}
__device__ __forceinline__ float2 param_at_safe(const Weight& w,int row,int g){
    if(row>=w.l.n)return make_float2(0.f,0.f);
    return param_at(w,row,g);
}
__device__ __forceinline__ void bf16_nibbles4(unsigned v,float2 p,bf16x16_t& f,int t){
    int n0=(int)(v&15u),n1=(int)((v>>4)&15u),n2=(int)((v>>8)&15u),n3=(int)((v>>12)&15u);
    f[4*t+0]=(__bf16)((float(n0)+p.y)*p.x);
    f[4*t+1]=(__bf16)((float(n1)+p.y)*p.x);
    f[4*t+2]=(__bf16)((float(n2)+p.y)*p.x);
    f[4*t+3]=(__bf16)((float(n3)+p.y)*p.x);
}
// Decode both K16 WMMA B fragments of a K32 packed tile from one uint4 load.
__device__ __forceinline__ void load_bf16_frags_w32(const Weight& w,int row,int kt,float2 p,bf16x16_t& fe,bf16x16_t& fo){
    if(row>=w.l.n){
        #pragma unroll
        for(int i=0;i<16;++i){fe[i]=fo[i]=(__bf16)0.0f;}
        return;
    }
    const int k=w.l.k;
    size_t tile=(size_t)(row>>3)*(k/32)+(kt>>5);
    size_t base=tile*128+(row&7)*16;
    uint4 raw=*reinterpret_cast<const uint4*>(w.codes+base);
    bf16_nibbles4(raw.x&0xffffu,p,fe,0);
    bf16_nibbles4(raw.y&0xffffu,p,fe,1);
    bf16_nibbles4(raw.z&0xffffu,p,fe,2);
    bf16_nibbles4(raw.w&0xffffu,p,fe,3);
    bf16_nibbles4(raw.x>>16,p,fo,0);
    bf16_nibbles4(raw.y>>16,p,fo,1);
    bf16_nibbles4(raw.z>>16,p,fo,2);
    bf16_nibbles4(raw.w>>16,p,fo,3);
}
__device__ __forceinline__ void load_bf16_frag_w(const Weight& w,int row,int kt,int phase,bf16x16_t& frag){
    if(row>=w.l.n){
        #pragma unroll
        for(int i=0;i<16;++i)frag[i]=(__bf16)0.0f;
        return;
    }
    const int g=(phase+kt)/256;
    float2 p=param_at(w,row,g);
    const int k=w.l.k;
    size_t tile=(size_t)(row>>3)*(k/32)+(kt>>5);
    size_t base=tile*128+(row&7)*16;
    static const int offs0[4]={0,4,8,12};
    static const int offs1[4]={2,6,10,14};
    const int* offs=(kt&16)?offs1:offs0;
    #pragma unroll
    for(int t=0;t<4;++t){
        const uint8_t* q=w.codes+base+offs[t];
        unsigned b0=q[0],b1=q[1];
        int n0=b0&15,n1=(b0>>4)&15,n2=b1&15,n3=(b1>>4)&15;
        frag[4*t+0]=(__bf16)((float(n0)+p.y)*p.x);
        frag[4*t+1]=(__bf16)((float(n1)+p.y)*p.x);
        frag[4*t+2]=(__bf16)((float(n2)+p.y)*p.x);
        frag[4*t+3]=(__bf16)((float(n3)+p.y)*p.x);
    }
}

// ---- quantize (row_scale + quant_groups semantics) ----------------------
__global__ void quant_kernel(const bf* x,int m,int k,int phase,A8 a,bf* qdq,const half* fs){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=m)return;
    float s;
    if(fs){
        half sh=fs[row];
        a.scale[row]=sh;
        s=__half2float(sh);
    }else{
        float mx=0.f;
        for(int i=0;i<k;++i)mx=fmaxf(mx,fabsf(bfval(x[(size_t)row*k+i])));
        half sh=__float2half_rn(fmaxf(0x1p-24f,mx*(1.f/127.f)));
        a.scale[row]=sh;
        s=__half2float(sh);
    }
    for(int i=0;i<k;++i){
        float v=bfval(x[(size_t)row*k+i]);
        int z=__float2int_rn(__fdiv_rn(v,s));
        z=max(-127,min(127,z));
        a.a[(size_t)row*k+i]=(int8_t)z;
        if(qdq)qdq[(size_t)row*k+i]=tobf(float(z)*s);
    }
    if(a.sums){
        const int G=(phase+k+255)/256;
        for(int g=0;g<G;++g){
            int lo=max(0,g*256-phase),hi=min(k,g*256-phase+256);
            int sum=0;
            for(int i=lo;i<hi;++i)sum+=(int)a.a[(size_t)row*k+i];
            a.sums[(size_t)row*G+g]=sum;
        }
    }
}
__global__ void boundary_sums_kernel(const int8_t* a,int* sums,int k){
    int r=blockIdx.x,part=threadIdx.x/32,lane=threadIdx.x%32;
    if(part>=k/4992)return;
    int start=(part/2)*9984+19*256+(part&1)*128;
    int v=((const int*)(a+(size_t)r*k+start))[lane];
    int sum=(int)(signed char)(v&0xff)+(int)(signed char)((v>>8)&0xff)
           +(int)(signed char)((v>>16)&0xff)+(int)(signed char)((v>>24)&0xff);
    #pragma unroll
    for(int d=16;d>0;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
    if(lane==0)sums[r*4+part]=sum;
}

// ---- A8 segment kernel: one CTA = 16 rows x 64 cols of a K partition ----
// mode accumulate: partial[z] (and [z+segments] for swiglu) holds the
//   unscaled group-term sum of partition z (groups in ascending order).
// mode group (A8 split>1, !compact): partial[g] holds term(g)
//   (partial[G+g] the up term for swiglu); combine sums over all G planes.
template<bool SWI>
__global__ void a8_seg_kernel(Job job,Shape sh,float* partial,int segments,bool group_mode){
    const int waves=blockDim.x>>5,tile=waves*16;
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r16=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*16;
    const int rows=min(16,job.m-row_base);
    if(rows<=0)return;
    int wi=0,block_local=blockIdx.y*tile;
    if(!SWI){
        int acc=0;
        for(int i=0;i<job.count;++i){
            int nb=(job.w[i].l.n+tile-1)/tile;
            if(int(blockIdx.y)<acc+nb){wi=i;block_local=(int(blockIdx.y)-acc)*tile;break;}
            acc+=nb;
        }
    }
    const Weight& w0=job.w[wi];
    const Weight* w1=SWI?&job.w[1]:nullptr;
    const int local_row0=block_local+wave*16;
    if(local_row0>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    const int tok=r16,rr=row_base+tok;
    const bool valid_tok=tok<rows;
    const int8_t* arow=valid_tok?job.a.a+(size_t)rr*k:nullptr;
    int gb=0,ge=G;
    if(segments>1){
        gb=split_begin(G,segments,int(blockIdx.z));
        ge=split_begin(G,segments,int(blockIdx.z)+1);
        gb=min(gb,G);ge=min(ge,G);
    }
    const int off_wi=SWI?0:sh.offset[wi];
    float acc[8]={0,0,0,0,0,0,0,0};
    float accb[8]={0,0,0,0,0,0,0,0};
    for(int g=gb;g<ge;++g){
        int lo=g*256-w0.l.phase;
        int hi=lo+256;
        if(lo<0)lo=0;
        if(hi>k)hi=k;
        v8i_t ci={0,0,0,0,0,0,0,0},cib={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            v4i_t b0,b1;
            load_a8_act_u4(arow,kb,valid_tok,b0,b1);
            uint4 rg=load_a8_u4(w0,local_row0+r16,kb);
            uint4 ru=SWI?load_a8_u4(*w1,local_row0+r16,kb):make_uint4(0,0,0,0);
            v4i_t a=a8_half(rg,0);
            if(SWI){
                v4i_t c=a8_half(ru,0);
                ci=wmma_i8(a,b0,ci);
                cib=wmma_i8(c,b0,cib);
                a=a8_half(rg,1);
                c=a8_half(ru,1);
                ci=wmma_i8(a,b1,ci);
                cib=wmma_i8(c,b1,cib);
            }else{
                ci=wmma_i8(a,b0,ci);
                a=a8_half(rg,1);
                ci=wmma_i8(a,b1,ci);
            }
        }
        int asum=valid_tok?job.a.sums[(size_t)rr*G+g]:0;
        #pragma unroll
        for(int kk=0;kk<8;++kk){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n||!valid_tok)continue;
            float2 p0=param_at(w0,out_row,g);
            float f=term(int(ci[kk]),asum,p0);
            int col=off_wi+out_row;
            if(group_mode){
                partial[(size_t(g)*job.m+rr)*outw+col]=f;
                if(SWI){
                    float2 p1=param_at(*w1,out_row,g);
                    partial[(size_t(G+g)*job.m+rr)*outw+col]=term(int(cib[kk]),asum,p1);
                }
            }else{
                acc[kk]=__fadd_rn(acc[kk],f);
                if(SWI){
                    float2 p1=param_at(*w1,out_row,g);
                    accb[kk]=__fadd_rn(accb[kk],term(int(cib[kk]),asum,p1));
                }
            }
        }
    }
    if(!group_mode&&valid_tok){
        const int outw_s=outw;
        #pragma unroll
        for(int kk=0;kk<8;++kk){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n)continue;
            int col=off_wi+out_row;
            size_t base=((size_t)blockIdx.z*job.m+rr)*outw_s+col;
            partial[base]=acc[kk];
            if(SWI)partial[((size_t)(blockIdx.z+segments)*job.m+rr)*outw_s+col]=accb[kk];
        }
    }
}

__device__ __forceinline__ uint4 load_w32_raw(const Weight& w,int row,int kt){
    if(row>=w.l.n)return make_uint4(0,0,0,0);
    const int k=w.l.k;
    size_t tile=(size_t)(row>>3)*(k/32)+(kt>>5);
    size_t base=tile*128+(row&7)*16;
    return *reinterpret_cast<const uint4*>(w.codes+base);
}
__device__ __forceinline__ void bf16_lut4(unsigned v,const __bf16* r,bf16x16_t& f,int t){
    f[4*t+0]=r[v&15u];
    f[4*t+1]=r[(v>>4)&15u];
    f[4*t+2]=r[(v>>8)&15u];
    f[4*t+3]=r[(v>>12)&15u];
}
__device__ __forceinline__ void bf16_decode_lut32(uint4 raw,const __bf16* r,bf16x16_t& fe,bf16x16_t& fo){
    bf16_lut4(raw.x&0xffffu,r,fe,0);
    bf16_lut4(raw.y&0xffffu,r,fe,1);
    bf16_lut4(raw.z&0xffffu,r,fe,2);
    bf16_lut4(raw.w&0xffffu,r,fe,3);
    bf16_lut4(raw.x>>16,r,fo,0);
    bf16_lut4(raw.y>>16,r,fo,1);
    bf16_lut4(raw.z>>16,r,fo,2);
    bf16_lut4(raw.w>>16,r,fo,3);
}
__device__ __forceinline__ void bf16_decode_lut_half(uint4 raw,bool hi,const __bf16* r,bf16x16_t& f){
    if(!hi){
        bf16_lut4(raw.x&0xffffu,r,f,0);
        bf16_lut4(raw.y&0xffffu,r,f,1);
        bf16_lut4(raw.z&0xffffu,r,f,2);
        bf16_lut4(raw.w&0xffffu,r,f,3);
    }else{
        bf16_lut4(raw.x>>16,r,f,0);
        bf16_lut4(raw.y>>16,r,f,1);
        bf16_lut4(raw.z>>16,r,f,2);
        bf16_lut4(raw.w>>16,r,f,3);
    }
}
// ---- BF16 segment kernel (W4A16) ----------------------------------------
template<bool SWI>
__global__ void bf16_seg_kernel(Job job,Shape sh,float* partial,int segments){
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int lane_lo=lane&15,lane_hi=lane>>4;
    const int row_base=blockIdx.y*16;
    if(row_base>=job.m)return;
    int wi=0,block_local=blockIdx.x*64;
    if(!SWI){
        int acc=0;
        for(int i=0;i<job.count;++i){
            int nb=(job.w[i].l.n+63)/64;
            if(int(blockIdx.x)<acc+nb){wi=i;block_local=(int(blockIdx.x)-acc)*64;break;}
            acc+=nb;
        }
    }
    const Weight& w0=job.w[wi];
    const Weight* w1=SWI?&job.w[1]:nullptr;
    const int n_tile=block_local+wave*16;
    if(n_tile>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    int parts=segments;
    if(job.q_split&&!SWI&&wi==0&&job.count==3)parts=job.q_split;
    int gb=1,ge=0;
    if(parts>1){
        gb=min(split_begin(G,parts,int(blockIdx.z)),G);
        ge=min(split_begin(G,parts,int(blockIdx.z)+1),G);
    }else{gb=0;ge=G;}
    int kt_lo=gb*256-w0.l.phase;if(kt_lo<0)kt_lo=0;
    int kt_hi=ge*256-w0.l.phase;if(kt_hi>k)kt_hi=k;
    kt_lo&=~15;kt_hi&=~15;
    f32x8_t acc={0,0,0,0,0,0,0,0};
    f32x8_t accb={0,0,0,0,0,0,0,0};
    const int a_row=row_base+lane_lo;
    const bool fast32=(kt_lo%32==0)&&(kt_hi%32==0)&&
        (!SWI||(w1->l.phase==w0.l.phase&&w1->l.k==k));
    __shared__ __bf16 lut0[4][16][17];
    __shared__ __bf16 lut1[4][16][17];
    if(fast32){
        const int phase=w0.l.phase;
        const int wrow=n_tile+lane_lo;
        __bf16* r0=&lut0[wave][0][0];
        __bf16* r1=&lut1[wave][0][0];
        int kt=kt_lo;
        while(kt<kt_hi){
            const int g=(phase+kt)>>8;
            int gend=(g+1)*256-phase;
            if(gend>kt_hi)gend=kt_hi;
            const float2 p0=param_at_safe(w0,wrow,g);
            float2 p1{0.f,0.f};
            if(SWI)p1=param_at_safe(*w1,wrow,g);
            if(lane<16){
                __bf16* a0=&lut0[wave][lane][0];
                #pragma unroll
                for(int n=0;n<16;n++)a0[n]=(wrow<w0.l.n)?(__bf16)((float(n)+p0.y)*p0.x):(__bf16)0.0f;
                if(SWI){
                    __bf16* a1=&lut1[wave][lane][0];
                    #pragma unroll
                    for(int n=0;n<16;n++)a1[n]=(wrow<w1->l.n)?(__bf16)((float(n)+p1.y)*p1.x):(__bf16)0.0f;
                }
            }
            __syncwarp();
            const __bf16* l0=&r0[lane_lo*17];
            const __bf16* l1=SWI?&r1[lane_lo*17]:nullptr;
            for(;kt<gend;kt+=32){
                bf16x16_t ae,ao,f;
                load_bf16_frag_x(job.x,a_row,k,kt,job.m,ae);
                load_bf16_frag_x(job.x,a_row,k,kt+16,job.m,ao);
                uint4 raw0=load_w32_raw(w0,wrow,kt);
                uint4 raw1=SWI?load_w32_raw(*w1,wrow,kt):make_uint4(0,0,0,0);
                bf16_decode_lut_half(raw0,false,l0,f);
                acc=wmma_bf16(ae,f,acc);
                bf16_decode_lut_half(raw0,true,l0,f);
                acc=wmma_bf16(ao,f,acc);
                if(SWI){
                    bf16_decode_lut_half(raw1,false,l1,f);
                    accb=wmma_bf16(ae,f,accb);
                    bf16_decode_lut_half(raw1,true,l1,f);
                    accb=wmma_bf16(ao,f,accb);
                }
            }
            __syncwarp();
        }
    }else{
        for(int kt=kt_lo;kt<kt_hi;kt+=16){
            bf16x16_t a_frag,b_frag;
            load_bf16_frag_x(job.x,a_row,k,kt,job.m,a_frag);
            load_bf16_frag_w(w0,n_tile+lane_lo,kt,w0.l.phase,b_frag);
            acc=wmma_bf16(a_frag,b_frag,acc);
            if(SWI){
                bf16x16_t b2;
                load_bf16_frag_w(*w1,n_tile+lane_lo,kt,w1->l.phase,b2);
                accb=wmma_bf16(a_frag,b2,accb);
            }
        }
    }
    const int out_n=n_tile+lane_lo;
    if(out_n>=w0.l.n)return;
    const int off_wi=SWI?0:sh.offset[wi];
    #pragma unroll
    for(int i=0;i<8;++i){
        int out_m=row_base+2*i+lane_hi;
        if(out_m>=job.m)continue;
        int col=off_wi+out_n;
        partial[((size_t)blockIdx.z*job.m+out_m)*outw+col]=acc[i];
        if(SWI)partial[((size_t)(blockIdx.z+segments)*job.m+out_m)*outw+col]=accb[i];
    }
}

// ---- quarters reference shard kernel (A8, compact, count==1) ------------


// Prefill SwiGLU variant for m>16, split1, single segment: two token tiles
// per warp share the two weight loads/unpacks; four independent WMMA chains
// and the same ordered gate/up group sums as a8_seg_kernel<true>.
__global__ void a8_swi32_kernel(Job job,Shape sh,float* partial){
    const int waves=blockDim.x>>5,tile=waves*16;
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r16=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*32;
    const int rows0=min(16,job.m-row_base);
    const int rows1=min(16,max(0,job.m-(row_base+16)));
    if(rows0<=0)return;
    const int local_row0=blockIdx.y*tile+wave*16;
    const Weight& w0=job.w[0]; const Weight& w1=job.w[1];
    if(local_row0>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    const int rr0=row_base+r16,rr1=row_base+16+r16;
    const bool valid0=r16<rows0,valid1=r16<rows1;
    const int8_t* arow0=valid0?job.a.a+(size_t)rr0*k:nullptr;
    const int8_t* arow1=valid1?job.a.a+(size_t)rr1*k:nullptr;
    float acc0[8]={0,0,0,0,0,0,0,0},accb0[8]={0,0,0,0,0,0,0,0};
    float acc1[8]={0,0,0,0,0,0,0,0},accb1[8]={0,0,0,0,0,0,0,0};
    for(int g=0;g<G;++g){
        int lo=g*256-w0.l.phase;
        int hi=lo+256;
        if(lo<0)lo=0;
        if(hi>k)hi=k;
        v8i_t ci0={0,0,0,0,0,0,0,0},cib0={0,0,0,0,0,0,0,0};
        v8i_t ci1={0,0,0,0,0,0,0,0},cib1={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            uint4 rg=load_a8_u4(w0,local_row0+r16,kb);
            uint4 ru=load_a8_u4(w1,local_row0+r16,kb);
            v4i_t ag=a8_half(rg,0),au=a8_half(ru,0);
            v4i_t bg=a8_half(rg,1),bu=a8_half(ru,1);
            v4i_t b00,b01,b10,b11;
            load_a8_act_u4(arow0,kb,valid0,b00,b01);
            load_a8_act_u4(arow1,kb,valid1,b10,b11);
            ci0=wmma_i8(ag,b00,ci0); cib0=wmma_i8(au,b00,cib0);
            ci1=wmma_i8(ag,b10,ci1); cib1=wmma_i8(au,b10,cib1);
            ci0=wmma_i8(bg,b01,ci0); cib0=wmma_i8(bu,b01,cib0);
            ci1=wmma_i8(bg,b11,ci1); cib1=wmma_i8(bu,b11,cib1);
        }
        int asum0=valid0?job.a.sums[(size_t)rr0*G+g]:0;
        int asum1=valid1?job.a.sums[(size_t)rr1*G+g]:0;
        #pragma unroll
        for(int kk=0;kk<8;kk++){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n)continue;
            float2 p0=param_at(w0,out_row,g);
            float2 p1=param_at(w1,out_row,g);
            if(valid0){
                acc0[kk]=__fadd_rn(acc0[kk],term(int(ci0[kk]),asum0,p0));
                accb0[kk]=__fadd_rn(accb0[kk],term(int(cib0[kk]),asum0,p1));
            }
            if(valid1){
                acc1[kk]=__fadd_rn(acc1[kk],term(int(ci1[kk]),asum1,p0));
                accb1[kk]=__fadd_rn(accb1[kk],term(int(cib1[kk]),asum1,p1));
            }
        }
    }
    #pragma unroll
    for(int kk=0;kk<8;kk++){
        int out_row=local_row0+2*kk+half;
        if(out_row>=w0.l.n)continue;
        if(valid0){
            partial[((size_t)rr0)*outw+out_row]=acc0[kk];
            partial[((size_t)job.m+rr0)*outw+out_row]=accb0[kk];
        }
        if(valid1){
            partial[((size_t)rr1)*outw+out_row]=acc1[kk];
            partial[((size_t)job.m+rr1)*outw+out_row]=accb1[kk];
        }
    }
}

// Prefill variant of the non-SwiGLU segment kernel: one warp covers two
// 16-token tiles for the same weight tile. Weight load/unpack is shared;
// integer WMMA accumulation and ordered group terms stay identical per row.
__global__ void a8_seg32_kernel(Job job,Shape sh,float* partial,int segments){
    const int waves=blockDim.x>>5,tile=waves*16;
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r16=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*32;
    const int rows0=min(16,job.m-row_base);
    const int rows1=min(16,max(0,job.m-(row_base+16)));
    if(rows0<=0)return;
    int wi=0,block_local=blockIdx.y*tile,acc_blocks=0;
    for(int i=0;i<job.count;++i){
        int nb=(job.w[i].l.n+tile-1)/tile;
        if(int(blockIdx.y)<acc_blocks+nb){wi=i;block_local=(int(blockIdx.y)-acc_blocks)*tile;break;}
        acc_blocks+=nb;
    }
    const Weight& w0=job.w[wi];
    const int local_row0=block_local+wave*16;
    if(local_row0>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    const int rr0=row_base+r16,rr1=row_base+16+r16;
    const bool valid0=r16<rows0,valid1=r16<rows1;
    const int8_t* arow0=valid0?job.a.a+(size_t)rr0*k:nullptr;
    const int8_t* arow1=valid1?job.a.a+(size_t)rr1*k:nullptr;
    int gb=0,ge=G;
    if(segments>1){
        gb=split_begin(G,segments,int(blockIdx.z));
        ge=split_begin(G,segments,int(blockIdx.z)+1);
        gb=min(gb,G);ge=min(ge,G);
    }
    const int off_wi=sh.offset[wi];
    float acc0[8]={0,0,0,0,0,0,0,0};
    float acc1[8]={0,0,0,0,0,0,0,0};
    for(int g=gb;g<ge;++g){
        int lo=g*256-w0.l.phase;
        int hi=lo+256;
        if(lo<0)lo=0;
        if(hi>k)hi=k;
        v8i_t ci0={0,0,0,0,0,0,0,0},ci1={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            uint4 rg=load_a8_u4(w0,local_row0+r16,kb);
            v4i_t alo=a8_half(rg,0),ahi=a8_half(rg,1);
            v4i_t b00,b01,b10,b11;
            load_a8_act_u4(arow0,kb,valid0,b00,b01);
            load_a8_act_u4(arow1,kb,valid1,b10,b11);
            ci0=wmma_i8(alo,b00,ci0);
            ci1=wmma_i8(alo,b10,ci1);
            ci0=wmma_i8(ahi,b01,ci0);
            ci1=wmma_i8(ahi,b11,ci1);
        }
        int asum0=valid0?job.a.sums[(size_t)rr0*G+g]:0;
        int asum1=valid1?job.a.sums[(size_t)rr1*G+g]:0;
        #pragma unroll
        for(int kk=0;kk<8;++kk){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n)continue;
            float2 p0=param_at(w0,out_row,g);
            if(valid0)acc0[kk]=__fadd_rn(acc0[kk],term(int(ci0[kk]),asum0,p0));
            if(valid1)acc1[kk]=__fadd_rn(acc1[kk],term(int(ci1[kk]),asum1,p0));
        }
    }
    #pragma unroll
    for(int kk=0;kk<8;kk++){
        int out_row=local_row0+2*kk+half;
        if(out_row>=w0.l.n)continue;
        int col=off_wi+out_row;
        if(valid0)partial[((size_t)blockIdx.z*job.m+rr0)*outw+col]=acc0[kk];
        if(valid1)partial[((size_t)blockIdx.z*job.m+rr1)*outw+col]=acc1[kk];
    }
}

// Same 16x64 WMMA tile as a8_seg_kernel, one K shard (blockIdx.y) accumulated
// in ascending group order; group ranges are clipped to [low, high) and the
// shard-boundary group (k>=9984) uses half_sums as its activation sum.
__global__ void a8_quarters_kernel(Job job,Shape sh,float* partial,int split){
    const int waves=blockDim.x>>5,tile=waves*16;
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r16=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*16;
    const int rows=min(16,job.m-row_base);
    if(rows<=0)return;
    int wi=0,block_local=int(blockIdx.y)*tile,acc_blocks=0;
    for(int i=0;i<job.count;i++){
        int nb=(job.w[i].l.n+tile-1)/tile;
        if(int(blockIdx.y)<acc_blocks+nb){wi=i;block_local=(int(blockIdx.y)-acc_blocks)*tile;break;}
        acc_blocks+=nb;
    }
    const Weight& w0=job.w[wi];
    const int local_row0=block_local+wave*16;
    if(local_row0>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    const int tok=r16,rr=row_base+tok;
    const bool valid_tok=tok<rows;
    const int8_t* arow=valid_tok?job.a.a+(size_t)rr*k:nullptr;
    const int z=int(blockIdx.z);
    const int shard=k/split;
    const int low=z*shard,high=low+shard;
    int gb=low/256,ge=(high+255)/256;
    if(gb>G)gb=G; if(ge>G)ge=G;
    float acc[8]={0,0,0,0,0,0,0,0};
    const int off_wi=sh.offset[wi];
    for(int g=gb;g<ge;g++){
        int lo=max(low,g*256-w0.l.phase);
        int hi=min(high,min((g+1)*256-w0.l.phase,k));
        if(lo>=hi)continue;
        v8i_t ci={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            v4i_t b0,b1;
            load_a8_act_u4(arow,kb,valid_tok,b0,b1);
            uint4 rg=load_a8_u4(w0,local_row0+r16,kb);
            v4i_t a=a8_half(rg,0);
            ci=wmma_i8(a,b0,ci);
            a=a8_half(rg,1);
            ci=wmma_i8(a,b1,ci);
        }
        int asum=0;
        if(valid_tok){
            if(k>=9984&&g==19+(z/2)*39)asum=job.half_sums[(size_t)rr*4+z];
            else asum=job.a.sums[(size_t)rr*G+g];
        }
        #pragma unroll
        for(int kk=0;kk<8;kk++){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n||!valid_tok)continue;
            float2 p0=param_at(w0,out_row,g);
            acc[kk]=__fadd_rn(acc[kk],term(int(ci[kk]),asum,p0));
        }
    }
    if(!valid_tok)return;
    #pragma unroll
    for(int kk=0;kk<8;kk++){
        int out_row=local_row0+2*kk+half;
        if(out_row>=w0.l.n)continue;
        partial[((size_t)z*job.m+rr)*outw+off_wi+out_row]=acc[kk];
    }
}


// Prefill variant: each warp owns two 16-row token tiles for one 16-column
// weight tile, so weight loads/unpack are shared across 32 tokens. Integer
// WMMA accumulation and the per-group term order are unchanged per output.
__global__ void a8_quarters32_kernel(Job job,Shape sh,float* partial,int split){
    const int waves=blockDim.x>>5,tile=waves*16;
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    const int r16=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*32;
    const int rows0=min(16,job.m-row_base);
    const int rows1=min(16,max(0,job.m-(row_base+16)));
    if(rows0<=0)return;
    int wi=0,block_local=int(blockIdx.y)*tile,acc_blocks=0;
    for(int i=0;i<job.count;i++){
        int nb=(job.w[i].l.n+tile-1)/tile;
        if(int(blockIdx.y)<acc_blocks+nb){wi=i;block_local=(int(blockIdx.y)-acc_blocks)*tile;break;}
        acc_blocks+=nb;
    }
    const Weight& w0=job.w[wi];
    const int local_row0=block_local+wave*16;
    if(local_row0>=w0.l.n)return;
    const int k=w0.l.k,G=w0.l.groups(),outw=sh.outw;
    const int rr0=row_base+r16,rr1=row_base+16+r16;
    const bool valid0=r16<rows0&&r16<16,valid1=r16<rows1&&r16<16;
    const int8_t* arow0=valid0?job.a.a+(size_t)rr0*k:nullptr;
    const int8_t* arow1=valid1?job.a.a+(size_t)rr1*k:nullptr;
    const int z=int(blockIdx.z);
    const int shard=k/split;
    const int low=z*shard,high=low+shard;
    int gb=low/256,ge=(high+255)/256;
    if(gb>G)gb=G; if(ge>G)ge=G;
    float acc0[8]={0,0,0,0,0,0,0,0};
    float acc1[8]={0,0,0,0,0,0,0,0};
    const int off_wi=sh.offset[wi];
    for(int g=gb;g<ge;g++){
        int lo=max(low,g*256-w0.l.phase);
        int hi=min(high,min((g+1)*256-w0.l.phase,k));
        if(lo>=hi)continue;
        v8i_t ci0={0,0,0,0,0,0,0,0},ci1={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            uint4 rg=load_a8_u4(w0,local_row0+r16,kb);
            v4i_t alo=a8_half(rg,0),ahi=a8_half(rg,1);
            v4i_t b00,b01,b10,b11;
            load_a8_act_u4(arow0,kb,valid0,b00,b01);
            load_a8_act_u4(arow1,kb,valid1,b10,b11);
            ci0=wmma_i8(alo,b00,ci0);
            ci1=wmma_i8(alo,b10,ci1);
            ci0=wmma_i8(ahi,b01,ci0);
            ci1=wmma_i8(ahi,b11,ci1);
        }
        int asum0=0,asum1=0;
        if(valid0){
            if(k>=9984&&g==19+(z/2)*39)asum0=job.half_sums[(size_t)rr0*4+z];
            else asum0=job.a.sums[(size_t)rr0*G+g];
        }
        if(valid1){
            if(k>=9984&&g==19+(z/2)*39)asum1=job.half_sums[(size_t)rr1*4+z];
            else asum1=job.a.sums[(size_t)rr1*G+g];
        }
        #pragma unroll
        for(int kk=0;kk<8;kk++){
            int out_row=local_row0+2*kk+half;
            if(out_row>=w0.l.n)continue;
            float2 p0=param_at(w0,out_row,g);
            if(valid0)acc0[kk]=__fadd_rn(acc0[kk],term(int(ci0[kk]),asum0,p0));
            if(valid1)acc1[kk]=__fadd_rn(acc1[kk],term(int(ci1[kk]),asum1,p0));
        }
    }
    #pragma unroll
    for(int kk=0;kk<8;kk++){
        int out_row=local_row0+2*kk+half;
        if(out_row>=w0.l.n)continue;
        if(valid0)partial[((size_t)z*job.m+rr0)*outw+off_wi+out_row]=acc0[kk];
        if(valid1)partial[((size_t)z*job.m+rr1)*outw+off_wi+out_row]=acc1[kk];
    }
}

// ---- A8 SwiGLU group-parallel reduction (gfx11) --------------------------
// One CTA owns a 16-column swiglu tile (gate+up) and the full K reduction:
// 16 warps (block512) process the K256 groups in parallel (each group = one
// WMMA tile), write per-group FP32 terms to shared in group order, then the
// first 256 threads reduce the ordered terms, apply scale/swish and store.
// No partial planes or separate combine launch. The up term is stored as its
// unrounded inner sum and recombined with __fmaf_rn in the reducer: this
// reproduces the baseline's contracted __fadd_rn(accb, term(...)) bitwise.
__global__ __launch_bounds__(512) void a8_gswi_kernel(Job job,Shape sh,int G,float* partial){
    extern __shared__ float terms[];
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int tok_off=lane&15,half=lane>>4;
    const int row_base=blockIdx.x*16;
    const int rows=min(16,job.m-row_base);
    if(rows<=0)return;
    const int local_col0=blockIdx.y*16;
    const Weight& w0=job.w[0];const Weight& w1=job.w[1];
    const int k=w0.l.k;
    const int tok=tok_off;
    const bool valid=tok<rows;
    const int8_t* arow=valid?job.a.a+(size_t)(row_base+tok)*k:nullptr;
    for(int g=warp;g<G;g+=16){
        int lo=g*256-w0.l.phase,hi=lo+256;
        if(lo<0)lo=0;
        if(hi>k)hi=k;
        v8i_t ci={0,0,0,0,0,0,0,0},cib={0,0,0,0,0,0,0,0};
        for(int kb=lo;kb<hi;kb+=32){
            v4i_t b0,b1;
            load_a8_act_u4(arow,kb,valid,b0,b1);
            uint4 rg=load_a8_u4(w0,local_col0+tok_off,kb);
            uint4 ru=load_a8_u4(w1,local_col0+tok_off,kb);
            v4i_t a=a8_half(rg,0),c=a8_half(ru,0);
            ci=wmma_i8(a,b0,ci);
            cib=wmma_i8(c,b0,cib);
            a=a8_half(rg,1);c=a8_half(ru,1);
            ci=wmma_i8(a,b1,ci);
            cib=wmma_i8(c,b1,cib);
        }
        const int asum=valid?job.a.sums[(size_t)(row_base+tok)*G+g]:0;
        #pragma unroll
        for(int kk=0;kk<8;kk++){
            const int wrow=2*kk+half;
            const int outrow=local_col0+wrow;
            float fg=0.f,inner=0.f;
            if(valid&&outrow<w0.l.n){
                fg=term(int(ci[kk]),asum,param_at(w0,outrow,g));
                float2 p1=param_at(w1,outrow,g);
                inner=__fadd_rn(float(int(cib[kk])),__fmul_rn(p1.y,float(asum)));
            }
            terms[((size_t)g*2+0)*256+wrow*16+tok_off]=fg;
            terms[((size_t)g*2+1)*256+wrow*16+tok_off]=inner;
        }
    }
    __syncthreads();
    if(threadIdx.x>=256)return;
    const int wrow=int(threadIdx.x)>>4,otok=int(threadIdx.x)&15;
    if(otok>=rows)return;
    const int col=local_col0+wrow;
    if(col>=w0.l.n)return;
    float fg=0.f,fu=0.f;
    for(int g=0;g<G;g++){
        fg=__fadd_rn(fg,terms[((size_t)g*2+0)*256+threadIdx.x]);
        const float2 p1=param_at(w1,col,g);
        fu=__fmaf_rn(p1.x,terms[((size_t)g*2+1)*256+threadIdx.x],fu);
    }
    const int row=row_base+otok;
    const float sc=float(job.a.scale[row]);
    fg=__fmul_rn(fg,sc);
    fu=__fmul_rn(fu,sc);
    const float v=swish(fg,fu,job.single_silu);
    store_value(job,sh,row,col,v);
}

// ---- combine: ordered reduction, scale, swish, head logits, store -------
template<bool I,bool QUARTERS>
__global__ void combine_kernel(Job job,Shape sh,float* p,int terms,bool head){
    const size_t total=(size_t)job.m*sh.outw;
    for(size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;idx<total;
        idx+=(size_t)gridDim.x*blockDim.x){
        const int row=(int)(idx/sh.outw),col=(int)(idx%sh.outw);
        if(head){
            float v=p[idx];
            if(I)v=__fmul_rn(v,float(job.a.scale[row]));
            v=logit(v,job.head);
            if(job.out)job.out[idx]=v;
            else p[idx]=v;
            continue;
        }
        if constexpr(QUARTERS){
            const float sc=float(job.a.scale[row]);
            float a=__fmul_rn(p[idx],sc);
            float b=__fmul_rn(p[total+idx],sc);
            float v=__fadd_rn(a,b);
            if(terms==4){
                float c=__fmul_rn(p[2*total+idx],sc);
                float d=__fmul_rn(p[3*total+idx],sc);
                v=__fadd_rn(v,__fadd_rn(c,d));
            }
            store_value(job,sh,row,col,v);
            continue;
        }
        float first=0.f,last=0.f;
        for(int t=0;t<terms;++t)first=__fadd_rn(first,p[(size_t)t*total+idx]);
        if(job.swiglu)
            for(int t=0;t<terms;++t)last=__fadd_rn(last,p[(size_t)(t+terms)*total+idx]);
        if constexpr(I){
            float sc=float(job.a.scale[row]);
            first=__fmul_rn(first,sc);
            if(job.swiglu)last=__fmul_rn(last,sc);
        }
        float v=job.swiglu?swish(first,last,job.single_silu):first;
        store_value(job,sh,row,col,v);
    }
}

// ---- head top-k selection ------------------------------------------------
// Multi-block greedy argmax (wave32, RDNA-safe): up to 128 shards per row,
// last-arriving block reduces the shard winners with smaller-index ties.
struct ArgMaxRow {
    unsigned counter;
    unsigned pad[3];
    float v[128];
    int i[128];
};
__device__ __forceinline__ void arg_take(float ov,int oi,float& bv,int& bi){
    if(ov>bv||(ov==bv&&oi<bi)){bv=ov;bi=oi;}
}
__device__ __forceinline__ void arg_block_reduce(float& bv,int& bi,int none){
    __shared__ float sv[32];
    __shared__ int si[32];
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        const float ov=__shfl_down_sync(0xffffffffu,bv,off);
        const int oi=__shfl_down_sync(0xffffffffu,bi,off);
        arg_take(ov,oi,bv,bi);
    }
    const int warp=int(threadIdx.x>>5),lane=int(threadIdx.x&31);
    if(lane==0){sv[warp]=bv;si[warp]=bi;}
    __syncthreads();
    if(warp==0){
        const int nw=int(blockDim.x>>5);
        bv=lane<nw?sv[lane]:__int_as_float(0xff800000);
        bi=lane<nw?si[lane]:none;
        #pragma unroll
        for(int off=16;off>0;off>>=1){
            const float ov=__shfl_down_sync(0xffffffffu,bv,off);
            const int oi=__shfl_down_sync(0xffffffffu,bi,off);
            arg_take(ov,oi,bv,bi);
        }
    }
}
__global__ void argmax_rows_kernel(const float* logits,int n,int per_block,
                                   ArgMaxRow* rows,Hit* top,int base_id,int m){
    const int row=int(blockIdx.y),b=int(blockIdx.x),nb=int(gridDim.x);
    if(row>=m)return;
    const int tid=int(threadIdx.x);
    float bv=-CUDART_INF_F;int bi=n;
    if(b<nb){
        const float* rowp=logits+(size_t)row*n;
        const int lo=b*per_block,hi=min(n,lo+per_block);
        for(int c=lo+tid;c<hi;c+=int(blockDim.x)){
            const float sc=rowp[c];
            if(sc>bv||(sc==bv&&c<bi)){bv=sc;bi=c;}
        }
    }
    arg_block_reduce(bv,bi,n);
    __shared__ bool last;
    if(tid==0){
        rows[row].v[b]=bv;rows[row].i[b]=bi;
        __threadfence();
        last=(atomicAdd(&rows[row].counter,1u)==(unsigned)(nb-1));
    }
    __syncthreads();
    if(!last)return;
    __threadfence();
    bv=-CUDART_INF_F;bi=n;
    if(tid<nb){
        bv=((volatile const float*)rows[row].v)[tid];
        bi=((volatile const int*)rows[row].i)[tid];
    }
    arg_block_reduce(bv,bi,n);
    if(tid==0){
        top[row]=Hit{bv,base_id+(bi<n?bi:0)};
        rows[row].counter=0;
    }
}
__global__ void select_top_kernel(Job job,const float* logits){
    const int row=blockIdx.x;
    if(row>=job.m||!job.top)return;
    const int L=(job.head==Head::draft16)?16:1;
    const int n=job.w[0].l.n;
    const float* src=job.out?job.out:logits;
    const int tid=threadIdx.x;
    __shared__ float sm_s[8];
    __shared__ int sm_i[8];
    __shared__ float win_s;
    __shared__ int win_i;
    if(L==1){
        const float* rowp=src+(size_t)row*n;
        float best=-CUDART_INF_F;int bid=INT_MAX;
        for(int c=tid;c<n;c+=blockDim.x){
            float sc=rowp[c];
            if(sc>best||(sc==best&&c<bid)){best=sc;bid=c;}
        }
        for(int d=16;d>0;d>>=1){
            float os=__shfl_xor_sync(0xffffffffu,best,d);
            int oi=__shfl_xor_sync(0xffffffffu,bid,d);
            if(os>best||(os==best&&oi<bid)){best=os;bid=oi;}
        }
        int lane=tid&31,warp=tid>>5;
        if(lane==0){sm_s[warp]=best;sm_i[warp]=bid;}
        __syncthreads();
        if(tid==0){
            float b=-CUDART_INF_F;int bi=INT_MAX;
            int nw=blockDim.x>>5;
            for(int wp=0;wp<nw;++wp){
                if(sm_s[wp]>b||(sm_s[wp]==b&&sm_i[wp]<bi)){b=sm_s[wp];bi=sm_i[wp];}
            }
            job.top[row]=Hit{b,job.base_id+bi};
        }
        return;
    }
    Hit local[16];
    #pragma unroll
    for(int i=0;i<16;++i)local[i]=Hit{-CUDART_INF_F,INT_MAX};
    const float* rowp=src+(size_t)row*n;
    for(int c=tid;c<n;c+=blockDim.x){
        float sc=rowp[c];
        const Hit last=local[15];
        if(sc>last.score||(sc==last.score&&c<last.id)){
            Hit h{sc,c};
            #pragma unroll
            for(int j=0;j<16;++j){
                const Hit cur=local[j];
                const bool better=(h.score>cur.score)||
                                  (h.score==cur.score&&h.id<cur.id);
                if(better){local[j]=h;h=cur;}
            }
        }
    }
    __shared__ Hit cand[4096];
    __shared__ int used[256];
    #pragma unroll
    for(int i=0;i<16;++i)cand[tid*16+i]=local[i];
    used[tid]=0;
    __syncthreads();
    const int lane=tid&31,warp=tid>>5;
    for(int pass=0;pass<16;++pass){
        const int u=used[tid];
        Hit best=cand[tid*16+u];
        for(int d=16;d>0;d>>=1){
            float os=__shfl_xor_sync(0xffffffffu,best.score,d);
            int oi=__shfl_xor_sync(0xffffffffu,best.id,d);
            if(os>best.score||(os==best.score&&oi<best.id)){best.score=os;best.id=oi;}
        }
        if(lane==0){sm_s[warp]=best.score;sm_i[warp]=best.id;}
        __syncthreads();
        if(tid==0){
            float b=-CUDART_INF_F;int bi=INT_MAX;
            const int nw=blockDim.x>>5;
            for(int wp=0;wp<nw;++wp){
                if(sm_s[wp]>b||(sm_s[wp]==b&&sm_i[wp]<bi)){b=sm_s[wp];bi=sm_i[wp];}
            }
            win_s=b;win_i=bi;
            job.top[row*16+pass]=Hit{b,job.base_id+bi};
        }
        __syncthreads();
        const float ws=win_s;const int wi=win_i;
        if(u<16&&cand[tid*16+u].id==wi&&cand[tid*16+u].score==ws)used[tid]=u+1;
        __syncthreads();
    }
}

// ---- dense BF16 projections (conv_projection / conv_prefill) -------------
__global__ void conv_wmma_kernel(const bf* x,const bf* w,bf* y,int m,int n,int k){
    const int wave=threadIdx.x>>5;
    const int lane=threadIdx.x&31;
    const int lane_lo=lane&15;
    const int lane_hi=lane>>4;
    const int row_base=blockIdx.y*16;
    if(row_base>=m)return;
    const int n_tile=blockIdx.x*64+wave*16;
    if(n_tile>=n)return;
    const int a_row=row_base+lane_lo;
    const int n_row=n_tile+lane_lo;
    f32x8_t acc={0,0,0,0,0,0,0,0};
    for(int kt=0;kt<k;kt+=16){
        bf16x16_t a_frag,b_frag;
        load_bf16_frag_x(x,a_row,k,kt,m,a_frag);
        if(n_row<n){
            const uint4* p=reinterpret_cast<const uint4*>(w+(size_t)n_row*k+kt);
            uint4 u0=p[0],u1=p[1];
            unsigned ww[8]={u0.x,u0.y,u0.z,u0.w,u1.x,u1.y,u1.z,u1.w};
            b_frag=__builtin_bit_cast(bf16x16_t,ww);
        }else{
            #pragma unroll
            for(int i=0;i<16;++i)b_frag[i]=(__bf16)0.0f;
        }
        acc=wmma_bf16(a_frag,b_frag,acc);
    }
    const int out_n=n_tile+lane_lo;
    if(out_n>=n)return;
    #pragma unroll
    for(int i=0;i<8;++i){
        int out_m=row_base+2*i+lane_hi;
        if(out_m<m)y[(size_t)out_m*n+out_n]=tobf(acc[i]);
    }
}
__global__ void conv_kernel(const bf* x,const bf* w,bf* y,int m,int n,int k){
    const int col=blockIdx.x;
    const int row_base=blockIdx.y*16;
    const int rows=min(16,m-row_base);
    if(rows<=0||col>=n)return;
    float acc[16];
    for(int r=0;r<16;++r)acc[r]=0.f;
    for(int c=threadIdx.x;c<k;c+=blockDim.x){
        float wv=bfval(w[(size_t)col*k+c]);
        for(int r=0;r<rows;++r)acc[r]+=wv*bfval(x[(size_t)(row_base+r)*k+c]);
    }
    __shared__ float sm[8][16];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    for(int r=0;r<rows;++r){
        float v=acc[r];
        for(int d=16;d>0;d>>=1)v+=__shfl_down_sync(0xffffffffu,v,d);
        if(lane==0)sm[warp][r]=v;
    }
    __syncthreads();
    if(threadIdx.x<rows){
        float v=0.f;
        int nw=blockDim.x>>5;
        for(int wp=0;wp<nw;++wp)v+=sm[wp][threadIdx.x];
        y[(size_t)(row_base+threadIdx.x)*n+col]=tobf(v);
    }
}

// ---- dispatch helpers ----------------------------------------------------
struct SegPlan { int segments=1,terms=1; bool quarters=false,group=false; };

int internal_segments(const Job& j,int width){
    int seg=1;
    if(j.a.a){
        if(width<=512)seg=8;
        else if(width<=8192)seg=4;
        else if(width<16000)seg=4;
    }else{
        if(width<=8192)seg=4;
        else if(width<16000)seg=2;
    }
    int G=j.w[0].l.groups();
    if(seg>G)seg=G;
    if(seg<1)seg=1;
    return seg;
}
SegPlan make_plan(const Job& j,const Shape& sh){
    SegPlan p;
    if(j.head!=Head::none){p.segments=p.terms=1;return p;}
    if(j.quarters&&j.split>1){
        p.quarters=true;p.segments=j.split;p.terms=j.split;return p;
    }
    if(j.a.a&&j.split>1&&!j.compact){
        p.group=true;p.segments=j.split;p.terms=j.w[0].l.groups();return p;
    }
    p.segments=(j.split>1)?j.split:internal_segments(j,sh.outw);
    p.terms=p.segments;
    return p;
}
int select_tile(const Job& j){
    if(j.tile)return j.tile;
    if(j.m==16&&j.head==Head::none&&!j.swiglu){
        auto l=j.w[0].l;
        if(j.a.a&&(l.k<=4992||(l.k==6656&&l.n<=6656)||j.quarters))return 16;
        if(!j.a.a&&l.k<=1024)return 16;
    }
    return 64;
}

// swiglu_a8 buffers (not used inside graph capture; ensure before use).
bf* g_swi_bf=nullptr;
float* g_swi_part=nullptr;
size_t g_swi_bytes=0;
cudaError_t ensure_swi(size_t bytes){
    if(!g_swi_bf){
        if(hipMalloc((void**)&g_swi_bf,size_t(16)*19968*sizeof(bf))!=hipSuccess){
            g_swi_bf=nullptr;return hipErrorOutOfMemory;
        }
    }
    if(bytes>g_swi_bytes){
        if(g_swi_part){hipFree(g_swi_part);g_swi_part=nullptr;g_swi_bytes=0;}
        if(hipMalloc((void**)&g_swi_part,bytes)!=hipSuccess){
            g_swi_part=nullptr;return hipErrorOutOfMemory;
        }
        g_swi_bytes=bytes;
    }
    return hipSuccess;
}
__global__ void swiglu_quant_kernel(const bf* in,A8 dst,float* peaks,int rows,int ncols){
    const int row=blockIdx.x;
    if(row>=rows)return;
    const bf* x=in+(size_t)row*ncols;
    const int t=threadIdx.x;
    __shared__ float red[8];
    float mx=0.f;
    for(int i=t;i<ncols;i+=blockDim.x)mx=fmaxf(mx,fabsf(bfval(x[i])));
    #pragma unroll
    for(int d=16;d>0;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    if((t&31)==0)red[t>>5]=mx;
    __syncthreads();
    if(t==0){
        float m=red[0];
        for(int w=1;w<int(blockDim.x>>5);++w)m=fmaxf(m,red[w]);
        half sh=__float2half_rn(fmaxf(0x1p-24f,m*(1.f/127.f)));
        dst.scale[row]=sh;
        red[0]=__half2float(sh);
    }
    __syncthreads();
    const float s=red[0];
    const int chunks=(ncols+127)/128;
    for(int c=t;c<chunks;c+=blockDim.x){
        int lo=c*128,hi=min(ncols,lo+128);
        float pm=0.f;
        for(int i=lo;i<hi;++i)pm=fmaxf(pm,fabsf(bfval(x[i])));
        peaks[(size_t)row*chunks+c]=pm;
    }
    for(int i=t;i<ncols;i+=blockDim.x){
        float v=bfval(x[i]);
        int z=max(-127,min(127,__float2int_rn(__fdiv_rn(v,s))));
        dst.a[(size_t)row*ncols+i]=(int8_t)z;
    }
    __syncthreads();
    const int G=(ncols+255)/256;
    for(int g=t;g<G;g+=blockDim.x){
        int lo=g*256,hi=min(ncols,lo+256);
        int sum=0;
        for(int i=lo;i<hi;++i)sum+=(int)dst.a[(size_t)row*ncols+i];
        dst.sums[(size_t)row*G+g]=sum;
    }
}
} // namespace

void hip_prepare(){
    ensure_swi(size_t(2)*16*19968*sizeof(float));
}

cudaError_t quantize(const bf* x,int m,int k,int phase,A8 a,bf* qdq,
                     const half* fixed_scale,cudaStream_t stream){
    if(!x||!a.a||!a.scale||!a.sums||m<1||(m>16&&m!=64&&m!=128)||!valid_k(k,phase))
        return cudaErrorInvalidValue;
    quant_kernel<<<(m+255)/256,256,0,stream>>>(x,m,k,phase,a,qdq,fixed_scale);
    return hipGetLastError();
}

size_t workspace(const Job& j){
    if(j.count<=0||j.count>4)return 0;
    Shape sh=make_shape(j);
    if(sh.outw<=0)return 0;
    SegPlan p=make_plan(j,sh);
    size_t total=(size_t)j.m*sh.outw;
    size_t planes=p.quarters?size_t(p.terms):
                size_t(p.terms)*(j.swiglu?2:1);
    size_t bytes=total*planes*sizeof(float);
    if(j.head==Head::greedy)bytes=((bytes+15)&~size_t(15))+(size_t)j.m*sizeof(ArgMaxRow);
    return bytes;
}

cudaError_t launch(const Job& request,void* scratch,size_t bytes,cudaStream_t s){
    Job j=request;
    j.tile=select_tile(request);
    if(j.m<1||(j.m>16&&j.m!=64&&j.m!=128)||j.count<=0||j.count>4||j.split<1||j.split>16||
       (j.subgroup!=8&&j.subgroup!=16&&j.subgroup!=32)||
       (j.tile!=64&&j.tile!=32&&j.tile!=8&&j.tile!=16)||
       (j.head!=Head::none&&j.head!=Head::greedy&&j.head!=Head::draft16)||
       (!j.out&&!j.rounded&&!j.direct[0]&&j.head==Head::none)||
       (j.direct[0]&&(j.count<3||j.swiglu||!j.direct[1]||!j.direct[2]||(j.count==4&&!j.direct[3])))||
       (j.a.a?(!j.a.scale||!j.a.sums||bool(uintptr_t(j.a.a)&15)):(!j.x||bool(uintptr_t(j.x)&15)))||
       (j.swiglu&&(j.m<3||j.count!=2||j.w[0].l.n!=j.w[1].l.n))||
       (j.head!=Head::none&&(j.m<3||j.m>16||j.count!=1||j.split!=1||j.tile!=64||!j.top||
        j.base_id<0||j.base_id>INT_MAX-202048)))return cudaErrorInvalidValue;
    if(j.q_split&&(j.q_split<1||j.q_split>j.split||j.count!=3||j.m!=16||j.a.a||
       j.tile!=64||j.w[0].l.k!=6656||j.w[0].l.phase))return cudaErrorInvalidValue;
    if(j.quarters&&(!j.a.a||!j.compact||j.count!=1||!j.half_sums||
       (j.split!=2&&j.split!=4)||j.w[0].l.phase||
       (j.w[0].l.k!=1024*j.split&&j.w[0].l.k!=4992*j.split)))return cudaErrorInvalidValue;
    for(int i=0;i<j.count;++i){
        auto w=j.w[i];
        if(j.q_split&&w.l.n%16)return cudaErrorInvalidValue;
        if(!w.codes||!w.meta||(uintptr_t(w.codes)&15)||(uintptr_t(w.meta)&3)||
           w.l.n<=0||w.l.n>202048||!valid_k(w.l.k,w.l.phase)||
           j.split>w.l.groups()||w.l.k!=j.w[0].l.k||w.l.phase!=j.w[0].l.phase)
            return cudaErrorInvalidValue;
    }
    Shape sh=make_shape(j);
    SegPlan plan=make_plan(j,sh);
    const size_t need=workspace(j);
    if(need&&(!scratch||bytes<need||(uintptr_t(scratch)&15)))return cudaErrorInvalidValue;
    float* part=reinterpret_cast<float*>(scratch);
    const int m=j.m,outw=sh.outw;
    const int nblocks_w=j.swiglu?(j.w[0].l.n+63)/64:([&]{
        int b=0;for(int i=0;i<j.count;++i)b+=(j.w[i].l.n+63)/64;return b;})();
    if(plan.quarters&&j.w[0].l.k>=9984){
        boundary_sums_kernel<<<m,128,0,s>>>(j.a.a,j.half_sums,j.w[0].l.k);
        auto e=hipGetLastError();
        if(e!=hipSuccess)return e;
    }
    if(plan.quarters){
        const int qwaves=2,qtile=qwaves*16;
        int qbw=0;for(int i=0;i<j.count;++i)qbw+=(j.w[i].l.n+qtile-1)/qtile;
        if(m>16){ dim3 grid((m+31)/32,qbw,j.split); a8_quarters32_kernel<<<grid,32*qwaves,0,s>>>(j,sh,part,j.split); }
        else { dim3 grid((m+15)/16,qbw,j.split); a8_quarters_kernel<<<grid,32*qwaves,0,s>>>(j,sh,part,j.split); }
    }else if(j.a.a){
        const int G=j.w[0].l.groups();
        const size_t shmem=(size_t)G*2*256*sizeof(float);
        const bool gswi=j.m<=16&&j.swiglu&&j.count==2&&j.split==1&&!j.quarters&&plan.segments==1
                        &&!plan.group&&G<=30&&shmem<=60*1024;
        if(gswi){
            static const bool attr=[](){cudaFuncSetAttribute(a8_gswi_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,60*1024);return true;}();
            (void)attr;
            dim3 grid((m+15)/16,(j.w[0].l.n+15)/16,1);
            a8_gswi_kernel<<<grid,512,shmem,s>>>(j,sh,G,part);
            auto ge=hipGetLastError();
            if(ge!=hipSuccess)return ge;
        }else{
            const int swaves=j.swiglu?4:2,stile=swaves*16;
            int sbw=0;
            if(j.swiglu)sbw=(j.w[0].l.n+stile-1)/stile;
            else for(int i=0;i<j.count;++i)sbw+=(j.w[i].l.n+stile-1)/stile;
            if(!j.swiglu&&m>16&&!plan.group){
                dim3 grid((m+31)/32,sbw,plan.segments);
                a8_seg32_kernel<<<grid,32*swaves,0,s>>>(j,sh,part,plan.segments);
            }else if(j.swiglu&&m>16&&j.split==1&&plan.segments==1&&!plan.group){
                dim3 grid((m+31)/32,sbw,1);
                a8_swi32_kernel<<<grid,32*swaves,0,s>>>(j,sh,part);
            }else{
                dim3 grid((m+15)/16,sbw,plan.segments);
                if(j.swiglu)a8_seg_kernel<true><<<grid,32*swaves,0,s>>>(j,sh,part,plan.segments,plan.group);
                else a8_seg_kernel<false><<<grid,32*swaves,0,s>>>(j,sh,part,plan.segments,plan.group);
            }
        }
    }else{
        dim3 grid(nblocks_w,(m+15)/16,plan.segments);
        if(j.swiglu)bf16_seg_kernel<true><<<grid,128,0,s>>>(j,sh,part,plan.segments);
        else bf16_seg_kernel<false><<<grid,128,0,s>>>(j,sh,part,plan.segments);
    }
    auto e=hipGetLastError();
    if(e!=hipSuccess)return e;
    // combine / epilogue
    const bool head=(j.head!=Head::none);
    const bool gswi_done=j.m<=16&&j.a.a&&j.swiglu&&j.count==2&&j.split==1&&!j.quarters&&plan.segments==1
                        &&!plan.group&&j.w[0].l.groups()<=30&&((size_t)j.w[0].l.groups()*2*256*sizeof(float)<=60*1024);
    if(gswi_done)return hipGetLastError();
    size_t total=(size_t)m*outw;
    unsigned cblocks=(unsigned)((total+255)/256);
    if(cblocks>4096)cblocks=4096;
    if(head){
        if(j.a.a)combine_kernel<true,false><<<cblocks,256,0,s>>>(j,sh,part,1,true);
        else combine_kernel<false,false><<<cblocks,256,0,s>>>(j,sh,part,1,true);
        e=hipGetLastError();
        if(e!=hipSuccess)return e;
        if(j.head==Head::greedy){
            const size_t logbytes=((total*sizeof(float))+15)&~size_t(15);
            ArgMaxRow* rows=reinterpret_cast<ArgMaxRow*>(reinterpret_cast<char*>(part)+logbytes);
            const int n=j.w[0].l.n;
            const int nb=min(128,max(1,(n+4095)/4096));
            const int per_block=(n+nb-1)/nb;
            auto me=hipMemsetAsync(rows,0,(size_t)m*sizeof(ArgMaxRow),s);
            if(me!=hipSuccess)return me;
            dim3 grid((unsigned)nb,(unsigned)m,1);
            argmax_rows_kernel<<<grid,256,0,s>>>(j.out?j.out:part,n,per_block,rows,j.top,j.base_id,m);
        }else{
            select_top_kernel<<<m,256,0,s>>>(j,part);
        }
    }else if(plan.quarters){
        combine_kernel<true,true><<<cblocks,256,0,s>>>(j,sh,part,plan.terms,false);
    }else if(j.a.a){
        combine_kernel<true,false><<<cblocks,256,0,s>>>(j,sh,part,plan.terms,false);
    }else{
        combine_kernel<false,false><<<cblocks,256,0,s>>>(j,sh,part,plan.terms,false);
    }
    return hipGetLastError();
}

cudaError_t swiglu_a8(const Job& j,A8 dst,float* peaks,cudaStream_t s){
    if(j.m!=16||j.count!=2||!j.swiglu||j.split!=1||!j.a.a||!j.a.sums||!j.a.scale||
       !dst.a||!dst.scale||!dst.sums||!peaks||dst.a==j.a.a||dst.sums==j.a.sums||
       dst.scale==j.a.scale||(uintptr_t(dst.a)&1)||(uintptr_t(j.a.a)&15))
        return cudaErrorInvalidValue;
    for(int i=0;i<2;++i){
        auto w=j.w[i];
        if(w.l.k!=6656||w.l.n!=19968||w.l.phase||!w.meta||!w.codes||
           (uintptr_t(w.codes)&15))return cudaErrorInvalidValue;
    }
    Job w=j;
    w.out=nullptr;w.rounded=nullptr;w.head=Head::none;
    for(int i=0;i<4;++i)w.direct[i]=nullptr;
    w.compact=false;w.quarters=false;w.half_sums=nullptr;w.q_split=0;
    const size_t need=workspace(w);
    auto e=ensure_swi(need);
    if(e!=hipSuccess)return e;
    w.rounded=g_swi_bf;
    e=launch(w,g_swi_part,need,s);
    if(e!=hipSuccess)return e;
    swiglu_quant_kernel<<<16,256,0,s>>>(g_swi_bf,dst,peaks,16,19968);
    return hipGetLastError();
}

cudaError_t conv_projection(const bf* x,const bf* w,bf* y,int n,int k,cudaStream_t stream){
    return conv_prefill(x,w,y,16,n,k,stream);
}

cudaError_t conv_prefill(const bf* x,const bf* w,bf* y,int m,int n,int k,cudaStream_t stream){
    if(m!=16&&m!=64&&m!=128)return cudaErrorInvalidValue;
    if(!x||!w||!y||n<=0||n%8||n>202048||!valid_k(k,0)||size_t(n)*k>INT_MAX||
       ((uintptr_t(x)|uintptr_t(w))&15))return cudaErrorInvalidValue;
    if(n>=64){
        dim3 g((n+63)/64,(m+15)/16);
        conv_wmma_kernel<<<g,128,0,stream>>>(x,w,y,m,n,k);
    }else{
        dim3 grid(n,(m+15)/16);
        conv_kernel<<<grid,256,0,stream>>>(x,w,y,m,n,k);
    }
    return hipGetLastError();
}
} // namespace glimmer::linear
