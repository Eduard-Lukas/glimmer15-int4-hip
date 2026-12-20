#pragma once
// CUDA -> HIP compatibility for glimmer15 gfx1100 port.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_math_constants.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Default to the single-GPU gfx1100 port: peer/TP>1 paths are stubbed out.
// Override with -DGLIMMER_SINGLE_GPU=0 when porting multi-device collectives.
#ifndef GLIMMER_SINGLE_GPU
#define GLIMMER_SINGLE_GPU 1
#endif

// CUDA system-scope release store / acquire load (PTX st.release.sys /
// ld.acquire.sys) replaced with HIP device-scope-parameterized atomics.
__device__ __forceinline__ void glimmer_store_release_sys(unsigned* addr, unsigned v) {
    __hip_atomic_store(addr, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned glimmer_load_acquire_sys(unsigned* addr) {
    return __hip_atomic_load(addr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaDeviceProp = hipDeviceProp_t;
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaEventRecordDefault hipEventRecordDefault
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaEventRecordWithFlags hipEventRecordWithFlags

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemGetInfo hipMemGetInfo
#define cudaSetDevice hipSetDevice
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
// CUDA accepts kernel function pointers here; HIP requires const void*.
template <typename F>
static inline cudaError_t cudaFuncSetAttribute(F func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphLaunch hipGraphLaunch
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#define cudaLaunchKernel hipLaunchKernel

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
#define cudaHash_placeholder 1

static inline __device__ __host__ __nv_bfloat16 __float2bfloat16_rn(float x) { return __float2bfloat16(x); }
static inline __device__ __host__ __nv_bfloat16 __float2bfloat16_rz(float x) { return __float2bfloat16(x); }
static inline __device__ __host__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return __hip_bfloat162(__float2bfloat16(a), __float2bfloat16(b)); }

#ifndef __grid_constant__
#define __grid_constant__
#endif
#ifndef CUDART_INF_F
#define CUDART_INF_F __builtin_inff()
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F __builtin_nanf("")
#endif

static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) {
    (void)flags;
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
static inline cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, void* result) {
    (void)exec; (void)graph; (void)result; return hipSuccess;
}

#ifndef __ldcg
#define __ldcg(p) (*(p))
#endif
#ifndef __ldca
#define __ldca(p) (*(p))
#endif
#ifndef __ldcs
#define __ldcs(p) (*(p))
#endif
#ifndef __ldg
#define __ldg(p) (*(p))
#endif

// CUDA uses a 32-bit warp mask; HIP 7.x requires a 64-bit mask.
template <typename T> __device__ __forceinline__ T __shfl_xor_sync(unsigned int m, T v, int laneMask, int width = 32)
{ return __shfl_xor_sync((unsigned long long)m, v, laneMask, width); }
template <typename T> __device__ __forceinline__ T __shfl_sync(unsigned int m, T v, int srcLane, int width = 32)
{ return __shfl_sync((unsigned long long)m, v, srcLane, width); }
template <typename T> __device__ __forceinline__ T __shfl_up_sync(unsigned int m, T v, unsigned int delta, int width = 32)
{ return __shfl_up_sync((unsigned long long)m, v, delta, width); }
template <typename T> __device__ __forceinline__ T __shfl_down_sync(unsigned int m, T v, unsigned int delta, int width = 32)
{ return __shfl_down_sync((unsigned long long)m, v, delta, width); }
#ifndef __cvta_generic_to_shared
#define __cvta_generic_to_shared(p) ((unsigned)(uintptr_t)(p))
#endif

#define __reduce_add_sync(mask, val) __reduce_add_sync((unsigned long long)(mask), (val))
#define __reduce_max_sync(mask, val) __reduce_max_sync((unsigned long long)(mask), (val))
#define __all_sync(mask, val) __all_sync((unsigned long long)(mask), (val))
