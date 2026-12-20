#pragma once
#include "attn_tile.cuh"
namespace glimmer::target {
// Short M16 buckets have only 2-3 populated 256-key partitions.
// One CTA per (split, head) with 16 warps; warp w owns query row w.
// Keeping the SlabTile type preserves the header's public surface even
// though the scalar fallback needs no dynamic shared memory.
struct SlabTile {
    alignas(16) B kv[256][136];
    Word weights[16][8][32];
    float mx[16][16],old[16][16],sum[16][16];
};
template<bool Global>
__global__ __launch_bounds__(512) void parallel_slab(Cache c,const B* q,Partial* p){
    int r=threadIdx.x/32,lane=threadIdx.x%32,h=blockIdx.y;
    int pos=*c.pos;
    int start=(Global?0:(max(0,pos-2047)/256)*256)+blockIdx.x*256;
    int end=min(start+256,pos+16);
    Partial& dst=p[(r*c.heads+h)*gridDim.x+blockIdx.x];
    if(start>=end||(c.error&&*c.error)){
        if(lane==0)dst.mass=0.f;
        return;
    }
    attn_split_row<Global,false>(c,q+(r*c.heads+h)*128,nullptr,nullptr,h,pos,pos+r,
                                 start,end,lane,dst);
}
}
