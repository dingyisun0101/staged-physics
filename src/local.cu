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
    if (i >= n) return;
    const U64 site = static_cast<U64>(i);
    double value = v[i];
    if (!isfinite(value)) atomicExch(failed,1u);
    for (U64 k = 0; k < count; ++k) {
#ifdef HAS_BATH
        const double z = staged_random_v1::sample_0(heat_seed,heat_first+k,site,0ULL);
        value = bath(value,z);
        if (!isfinite(z) || !isfinite(value)) atomicExch(failed,1u);
#endif
#ifdef HAS_IMPULSE
        value = apply_impulse(value,jump_seed,jump_first+k,site,failed);
#endif
    }
    v[i] = value;
}
