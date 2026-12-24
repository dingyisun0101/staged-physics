// Direct unordered pairs. Each lane owns one logical particle. For a
// particle i the host's ordered contributions are (0,i)..(i-1,i) followed
// by (i,i+1)..(i,n-1), exactly the order of this gather. No atomic sums.
extern "C" __global__ void motion(double* x, double* v, const double* m, double* clock,
        double* work, int n, int stage, double h, double radius, unsigned* failed
#ifdef LINK_FACTOR
        , const int* links
#endif
        ) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int cells = n * DIM;
    const double half_step = h * 0.5;
    const double* q = stage == 0 ? x : (stage == 2 ? work + cells : work);
    BIND_PERIODS
    double force[DIM] = {};
    unsigned invalid = law_nonfinite(m[i]) | static_cast<unsigned>(m[i] <= 0.0);
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        const int a = i < j ? i : j, b = i < j ? j : i;
        double d[DIM];
        if (!staged_geometry_v1::displacement<DIM>(q+a*DIM, q+b*DIM, periods, d)) continue;
        const double r = staged_distance_v1::length<DIM>(d);
        if (r > radius) continue;
        const double factor = staged_local_law(r, &invalid);
        for (int k = 0; k < DIM; ++k) {
            const double f = factor * d[k];
            force[k] += i == a ? -f : f;
            invalid |= law_nonfinite(force[k]);
        }
    }
#ifdef LINK_FACTOR
    // Each row follows increasing lifetime ID. Apply all active springs
    // after geometric contributions, even beyond the formation cutoff.
    for (int edge = links[i]; edge < links[i+1]; ++edge) {
        const int j = links[edge];
        const int a = i < j ? i : j, b = i < j ? j : i;
        double d[DIM];
        if (!staged_geometry_v1::displacement<DIM>(q+a*DIM, q+b*DIM, periods, d)) {
            invalid = 1u;
            continue;
        }
        for (int k = 0; k < DIM; ++k) {
            const double f = LINK_FACTOR * d[k];
            force[k] += i == a ? -f : f;
            invalid |= law_nonfinite(force[k]);
        }
    }
#endif
    // Two alternating position tables and three acceleration tables. The
    // final gather reads only the last stage, so x and v can be written in place.
    double* acc = work + 2*cells;
    for (int k = 0; k < DIM; ++k) {
        const int p = i*DIM+k;
        const double speed = v[p], position = x[p];
        const double a = force[k] / m[i];
        invalid |= law_nonfinite(position) | law_nonfinite(speed) | law_nonfinite(a);
        if (stage < 3) {
            const double dt = stage < 2 ? half_step : h;
            const double u = stage == 0 ? speed : speed + half_step * acc[(stage-1)*cells+p];
            const double next = position + dt * u;
            invalid |= law_nonfinite(next) | law_nonfinite(speed + dt*a);
            work[(stage == 1 ? cells : 0)+p] = next;
            acc[stage*cells+p] = a;
        } else {
            const double a1 = acc[p], a2 = acc[cells+p], a3 = acc[2*cells+p];
            const double u2 = speed + half_step*a1, u3 = speed + half_step*a2;
            const double u4 = speed + h*a3;
            x[p] = position + (h/6.0)*(speed + 2.0*u2 + 2.0*u3 + u4);
            v[p] = speed + (h/6.0)*(a1 + 2.0*a2 + 2.0*a3 + a);
            invalid |= law_nonfinite(x[p]) | law_nonfinite(v[p]);
        }
    }
    if (i == 0 && stage == 3) {
        const double t = clock[0], mid = t + half_step, end = t + h;
        if (!(isfinite(t) && t < mid && mid < end && isfinite(end))) invalid = 1u;
        clock[0] = end;
    }
    if (invalid) atomicExch(failed,1u);
}

// The two alternating reduction regions reuse the position scratch between
// completed steps. Negative input selects the first pass over live fields.
extern "C" __global__ void kinetic(const double* v, const double* m,
        double* work, int count, int input, int output) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    double term = 0.0;
    if (i < count) {
        if (input < 0) {
            double speed2 = 0.0;
            for (int k = 0; k < DIM; ++k) {
                const double speed = v[i*DIM+k];
                speed2 += speed * speed;
            }
            term = m[i] > 0.0 ? 0.5*m[i]*speed2 : __longlong_as_double(0x7ff8000000000000LL);
        } else {
            term = work[input+i];
        }
    }
    reduce(term, work+output);
}

#ifdef LINK_FACTOR
// CPU sums impulses in event order. Apply the total once per component.
// The zero branch preserves signed zeros in the original velocity.
extern "C" __global__ void jump(double* v, const double* m, const double* impulse,
                                int n, unsigned* failed) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    for (int k = 0; k < DIM; ++k) {
        const int p = i*DIM + k;
        if (impulse[p] != 0.0) v[p] += impulse[p] / m[i];
        if (!isfinite(v[p])) atomicExch(failed,1u);
    }
}
#endif
