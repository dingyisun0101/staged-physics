// A post-step jump consumes the velocity after the final conservative kick.
// No thread can increment the global coordinate until every block has read it.
using staged_random_v1::U64;
extern "C" __global__ void impulse(double* v, int n, U64 seed, const U64* next,
                                   unsigned int* failed) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) v[i] = apply_impulse(v[i],staged_random_v1::step_1(seed,*next),static_cast<U64>(i),failed);
}
extern "C" __global__ void advance_jump(U64* next) {
    *next += 1ULL;
}
