// W01 uses one thread per site. Reflect at the half-site beyond each open end.
__device__ __forceinline__ double force(double l, double x, double r, double c) {
    return -x + c*(l-x) + c*(r-x);
}

extern "C" __global__ void step(const double* __restrict__ q, const double* __restrict__ v,
                                double* __restrict__ nq, double* __restrict__ nv,
                                int n, double c, double h) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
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
