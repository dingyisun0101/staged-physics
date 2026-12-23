using staged_random_v1::U64;
extern "C" __global__ void isolated(double* v, int n, U64 seed, U64 first, U64 end,
                                    unsigned int* failed) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    double value = v[i];
    if (!isfinite(value)) atomicExch(failed,1u);
    for (U64 t = first; t < end; ++t) {
        const double z = staged_random_v1::sample_0(seed,t,static_cast<U64>(i),0ULL);
        value = bath(value,z);
        if (!isfinite(z) || !isfinite(value)) atomicExch(failed,1u);
    }
    v[i] = value;
}
