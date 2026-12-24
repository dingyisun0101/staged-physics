// Direct v1 draws using global coordinates even on the CUDA suffix.
using U = unsigned long long;
__device__ U hash64(U x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
__device__ U feed(U s, U x) {
    return hash64(s ^ hash64(x+0x9e3779b97f4a7c15ULL));
}
__device__ U event(U seed,U step,U purpose,U site) {
    U base=feed(feed(hash64(seed^0x6a09e667f3bcc909ULL),step),purpose);
    return feed(feed(base,site),0);
}
__device__ double thermal(U seed,U t,U site) {
    U e=event(seed,t+11,THERMAL,site);
    double u=(static_cast<double>(feed(e,0)>>11)+0.5)/9007199254740992.;
    double v=static_cast<double>(feed(e,1)>>11)/9007199254740992.;
    return sqrt(-2.*log(u))*cos(6.2831853071795864769*v);
}
__device__ double delta(U seed,U t,U site) {
    U w=feed(event(seed,t+23,IMPULSE,site),0);
    double x=REAL ? 2.*(static_cast<double>(w>>11)/9007199254740992.)-1. : (w>>63 ? 1. : -1.);
    return x/32.;
}

__device__ __forceinline__ double force(double l, double x, double r, double c) {
    return -x + c*(l-x) + c*(r-x);
}

extern "C" __global__ void step(const double* __restrict__ q, double* __restrict__ v,
                                double* __restrict__ nq, double* __restrict__ nv,
                                int n, double c, double h, U seed, U base, U* tick,
                                const double* strip, unsigned* failed) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;

    U t=tick[i], site=base+static_cast<U>(i);
#if !CHAIN
    double value=v[i];
    #pragma unroll 1
    for(int j=0;j<PERIOD;++j,++t) {
        if(HEAT) value=DECAY*value+SCALE*thermal(seed,t,site);
        if(JUMP) value+=delta(seed,t,site);
        if(!isfinite(value)) atomicExch(failed,1u);
    }
    v[i]=value;
    tick[i]=t;
#elif HEAT
    double u=v[i]+0.5*h*force(q[max(0,i-1)],q[i],q[min(n-1,i+1)],c);
    double z=(base && i<4*PERIOD) ? strip[(t%PERIOD)*(4*PERIOD)+i] : thermal(seed,t,site);
    nv[i]=DECAY*u+SCALE*z;
    nq[i]=(q[i]+0.5*h*u)+0.5*h*nv[i];
    if(!isfinite(nq[i]) || !isfinite(nv[i])) atomicExch(failed,1u);
#else
    double x[5], u[5], second[5];
    const double half = 0.5*h;
    #pragma unroll
    for (int j=0; j<5; ++j) {
        int p=i+j-2;
        if (p<0) p=-1-p;
        if (p>=n) p=2*n-1-p;
        x[j]=q[p];
        u[j]=v[p];
        second[j]=x[j]+half*u[j];
    }
    // Recompute the three neighboring stage derivatives in registers.
    double a[3], b[3], third[3], fourth[3];
    #pragma unroll
    for (int j=0; j<3; ++j) {
        a[j]=force(x[j],x[j+1],x[j+2],c);
        b[j]=force(second[j],second[j+1],second[j+2],c);
        third[j]=x[j+1]+half*(u[j+1]+half*a[j]);
        fourth[j]=x[j+1]+h*(u[j+1]+half*b[j]);
    }
    double d=force(third[0],third[1],third[2],c);
    double e=force(fourth[0],fourth[1],fourth[2],c);
    double dq=u[2]+2.0*(u[2]+half*a[1])+2.0*(u[2]+half*b[1])+(u[2]+h*d);
    double dv=a[1]+2.0*b[1]+2.0*d+e;
    nq[i]=x[2]+(h/6.0)*dq;
    nv[i]=u[2]+(h/6.0)*dv;
    if(JUMP) nv[i]+=delta(seed,t,site);
    if(!isfinite(nq[i]) || !isfinite(nv[i])) atomicExch(failed,1u);
    tick[i]=t+1;
#endif
}
extern "C" __global__ void kick(const double* q,double* v,int n,double c,double h,
                                U seed,U base,U* tick,unsigned* failed) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if(i>=n) return;
    U t=tick[i];
    v[i]+=0.5*h*force(q[max(0,i-1)],q[i],q[min(n-1,i+1)],c);
    if(JUMP) v[i]+=delta(seed,t,base+static_cast<U>(i));
    if(!isfinite(v[i])) atomicExch(failed,1u);
    tick[i]=t+1;
}

// Both energy and later partial-sum passes use the same fixed 256-lane tree.
__device__ __forceinline__ void reduce(double value,double* out) {
    __shared__ double block[256];
    int j=threadIdx.x;
    block[j]=value;
    #pragma unroll
    for (int stride=128; stride; stride/=2) {
        __syncthreads();
        if (j<stride) block[j]+=block[j+stride];
    }
    if (j==0) out[blockIdx.x]=block[0];
}

extern "C" __global__ void energy(const double* q,const double* v,double* sums,int n,double c) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double value=0.0;
    if (i<n) {
        double dx=i+1<n ? q[i+1]-q[i] : 0.0;
        value=0.5*((v[i]*v[i]+q[i]*q[i])+c*(dx*dx));
    }
    reduce(value,sums);
}

extern "C" __global__ void total(const double* input,double* output,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    reduce(i<n ? input[i] : 0.0,output);
}
