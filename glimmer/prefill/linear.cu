// HIP/gfx1100 wide-prefill path (M=256/512).
//
// The CUDA reference splits M into 64-row tiles with its own split-K tree.
// On gfx1100 the linear kernels already accumulate every output element in
// the same order (int dot per group, ordered term() adds, ordered split
// partials), so both Methods execute 128-row chunks through linear::launch.
// That keeps the Blocks/Exact contract (same outputs, same per-option
// semantics) without a second sm86-specific tensor kernel.
#include "linear.hpp"
#include <stdexcept>
namespace glimmer::prefill {
using namespace glimmer::linear;
struct Linear::Impl {
    Method method;
    int tile;
};
Linear::Linear(Method m,int t):impl(std::make_unique<Impl>(Impl{m,t})){
    if(m!=Method::Blocks&&m!=Method::Exact)
        throw std::runtime_error("configure GLIMMER_LT_ROOT to enable Lt comparison");
}
Linear::~Linear()=default;
cudaError_t Linear::run(const Job& j,void* scratch,size_t bytes,cudaStream_t st,bool){
    if(j.m!=256&&j.m!=512)return cudaErrorInvalidValue;
    const int k=j.w[0].l.k;
    const int G=j.w[0].l.groups();
    int width=0;
    for(int i=0;i<j.count&&i<4;++i)width+=j.w[i].l.n;
    if(j.swiglu)width/=2;
    for(int r=0;r<j.m;r+=128){
        Job b=j;
        b.m=128;
        if(b.x)b.x+=(size_t)r*k;
        if(b.a.a){
            b.a.a+=(size_t)r*k;
            b.a.sums+=(size_t)r*G;
            b.a.scale+=r;
        }
        if(b.half_sums)b.half_sums+=(size_t)r*4;
        for(int i=0;i<j.count&&i<4;++i)
            if(b.direct[i])b.direct[i]+=(size_t)r*j.w[i].l.n;
        if(b.out)b.out+=(size_t)r*width;
        if(b.rounded)b.rounded+=(size_t)r*width;
        auto e=launch(b,scratch,bytes,st);
        if(e!=cudaSuccess)return e;
    }
    return hipGetLastError();
}
} // namespace glimmer::prefill
