// Read the old position and velocity planes. Write one independent next state.
extern "C" __global__ void ring(const double *old, double *out, unsigned size,
                               unsigned columns, double h, double omega2,
                               unsigned forward, unsigned *failed) {
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    double a = omega2 * (old[(j + size - columns) % size] + old[(j + columns) % size] - 2.0 * old[j]);
    double v = old[size + j] + h * a;
    out[size + j] = v;
    out[j] = old[j] + h * (forward ? old[size + j] : v);
    if (!isfinite(v) || !isfinite(out[j])) atomicExch(failed, 1u);
}
