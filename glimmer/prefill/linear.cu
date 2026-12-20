// HIP fallback: route wide prefill projections through linear::launch.
#include "linear.hpp"
namespace glimmer::prefill {
struct Linear::Impl { Method method; int tile; };
Linear::Linear(Method m, int t): impl(std::make_unique<Impl>(Impl{m, t})) {}
Linear::~Linear() = default;
cudaError_t Linear::run(const linear::Job& j, void* scratch, size_t bytes, cudaStream_t st, bool) {
    return linear::launch(j, scratch, bytes, st);
}
} // namespace glimmer::prefill
