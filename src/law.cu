// The two positive coefficients are fixed by the declaration. Coupling is a run input.
__device__ __forceinline__ double force(double l,double x,double r,double c) {
    if (TETHER==1.0 && MASS==1.0) return -x+c*(l-x)+c*(r-x);
    return ((-TETHER*x+(-c)*(x-l))+(-c)*(x-r))/MASS;
}
__device__ __forceinline__ double term(double x,double v,double r,double c) {
    const double dx=r-x;
    return 0.5*((MASS*(v*v)+TETHER*(x*x))+c*(dx*dx));
}
