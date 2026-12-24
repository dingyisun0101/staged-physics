// Independent sites retain their own velocity for the complete chunk.
// Neither field transfers nor clock lookups occur between local stages.
using staged_random_v1::U64;
extern "C" __global__ void isolated(double* v, int n, U64 count,
#ifdef HAS_BATH
                                    U64 heat_seed, U64 heat_first,
#endif
#ifdef HAS_IMPULSE
                                    U64 jump_seed, U64 jump_first,
#endif
                                    unsigned int* failed) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    // The host caps each launch at 128 steps with 256 threads per block.
    // All threads participate before any partial block lane may return.
#ifdef HAS_BATH
    __shared__ staged_random_v1::Step heat[128];
    if (threadIdx.x < count) heat[threadIdx.x] =
        staged_random_v1::step_0(heat_seed,heat_first+threadIdx.x);
#endif
#ifdef HAS_IMPULSE
    __shared__ staged_random_v1::Step jump[128];
    if (threadIdx.x < count) jump[threadIdx.x] =
        staged_random_v1::step_1(jump_seed,jump_first+threadIdx.x);
#endif
    __syncthreads();
    if (i >= n) return;
    const U64 site = static_cast<U64>(i);
    double value = v[i];
    if (!isfinite(value)) atomicExch(failed,1u);
    // Independent event coordinates expose instruction-level parallelism.
    // Keep each site's velocity additions in their original order.
#ifdef HAS_BATH
    #pragma unroll 4
#else
    #pragma unroll 8
#endif
    for (U64 k = 0; k < count; ++k) {
#ifdef HAS_BATH
        const double z = staged_random_v1::sample_0(heat[k],site,0ULL);
        value = bath(value,z);
        if (!isfinite(z) || !isfinite(value)) atomicExch(failed,1u);
#endif
#ifdef HAS_IMPULSE
        value = apply_impulse(value,jump[k],site,failed);
#endif
    }
    v[i] = value;
}
