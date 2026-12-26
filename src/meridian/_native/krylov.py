"""Ordered FP64 two-vector Krylov expansion between convergence checks."""

from __future__ import annotations

import ctypes
from .reduce import NORM_CHUNK, sum_tile

_KRY = r"""
// Run the ordered two-vector Rayleigh-Ritz recurrence on a single matrix.
// The host still performs every original convergence check; only its
// intervening batches of matrix-vector products stay in one block.
__device__ __forceinline__ double fold_sum(double u, int width, double *s) {
    int t=threadIdx.x;
    __syncthreads();
    s[t]=u;
    __syncthreads();
    for(int d=width/2;d;d>>=1){
        if(t<d)s[t]+=s[t+d];
        __syncthreads();
    }
    return s[0];
}
template<int col> __device__ __forceinline__ double add(double prev, double2 z){
    if(col==0)return fma(z.x,z.x,prev);
    if(col==1)return fma(z.y,z.y,prev);
    return prev+__dmul_rn(z.x,z.y);
}
template<int col> __device__ __forceinline__ double inner(double2* w,int n,int width,double *s,bool vec){
    // The generic contiguous reduction uses four independently rounded
    // accumulators per lane. Its aligned word starts at the physical column.
    int t=threadIdx.x;
    double a[4]={};
    if(t<width){
        if(vec){
            int shift=(blockIdx.x*n)%4, head=shift?4-shift:0;
            if(shift && t>=shift && t<4)a[0]=add<col>(0.,w[t-shift]);
            int end=head+(n-head)/4*4;
            for(int i=head+4*t;i<end;i+=4*width){
                #pragma unroll
                for(int j=0;j<4;++j)a[j]=add<col>(a[j],w[i+j]);
            }
            if(end+t<n)a[0]=add<col>(a[0],w[end+t]);
        }else{
            for(int i=t;i<n;i+=4*width){
                #pragma unroll
                for(int j=0;j<4;++j)if(i+j*width<n)a[j]=add<col>(a[j],w[i+j*width]);
            }
        }
    }
    return fold_sum(((a[0]+a[1])+a[2])+a[3],width,s);
}
template<int col> __device__ __forceinline__ void unit(double2 *w,int n,int width,double *s,bool vec,double tol){
    double norm=sqrt(inner<col>(w,n,width,s,vec));
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        double *a=col ? &w[i].y : &w[i].x;
        *a=norm>tol ? *a/norm : 0.;
    }
    __syncthreads();
}
extern "C" __global__ void advance(const double *at,const double2 *start,double *V,double *AV,
        int n,int first,int cols,int width,int vec,double tol){
    __shared__ double2 w[NORM_CHUNK], tmp[NORM_CHUNK];
    __shared__ double s[256];
    int t=threadIdx.x;
    long long dx=(long long)blockIdx.x*n;
    V+=dx*cols;AV+=dx*cols;at+=dx*n;
    for(int r=t;r<n;r+=blockDim.x){
        if(first)w[r]=make_double2(AV[r*cols+first-2],AV[r*cols+first-1]);
        else w[r]=start[r];
    }
    __syncthreads();
    for(int k=first;k<cols;k+=2){
        for(int pass=0;pass<2;++pass){
            for(int j=t;j<k;j+=blockDim.x){
                double a=0.,b=0.;
                for(int i=0;i<n;++i){
                    double z=V[i*cols+j];a=fma(z,w[i].x,a);b=fma(z,w[i].y,b);
                }
                tmp[j]=make_double2(a+0.,b+0.);
            }
            __syncthreads();
            for(int r=t;r<n;r+=blockDim.x){
                double a=0.,b=0.;
                for(int j=0;j<k;++j){
                    double z=V[r*cols+j];a=fma(z,tmp[j].x,a);b=fma(z,tmp[j].y,b);
                }
                w[r].x-=a+0.;w[r].y-=b+0.;
            }
            __syncthreads();
        }
        unit<0>(w,n,width,s,vec,tol);
        for(int pass=0;pass<2;++pass){
            double d=inner<2>(w,n,width,s,vec);
            for(int i=t;i<n;i+=blockDim.x)w[i].y-=__dmul_rn(w[i].x,d);
            __syncthreads();
        }
        unit<1>(w,n,width,s,vec,tol);
        for(int r=t;r<n;r+=blockDim.x){
            V[r*cols+k]=w[r].x;V[r*cols+k+1]=w[r].y;
            double a=0.,b=0.;
            for(int i=0;i<n;++i){
                double z=at[i*n+r];a=fma(z,w[i].x,a);b=fma(z,w[i].y,b);
            }
            tmp[r]=make_double2(a+0.,b+0.);
        }
        __syncthreads();
        for(int r=t;r<n;r+=blockDim.x){
            w[r]=tmp[r];AV[r*cols+k]=w[r].x;AV[r*cols+k+1]=w[r].y;
        }
        __syncthreads();
    }
}
""".replace("NORM_CHUNK", str(NORM_CHUNK))


def advance(at, seed, v, av, columns, tol):
    """Append vector pairs without changing the alignment or order of any dot."""
    count, n, _ = at.shape
    first = v.shape[-1]
    width, _, vec = sum_tile(count, n)
    new = at.new_empty((count, n, columns))
    mat = at.new_empty((count, n, columns))
    if first:
        new[:, :, :first].copy_(v)
        mat[:, :, :first].copy_(av)
    args = at, seed, new, mat, n, first, columns, width, vec, ctypes.c_double(tol)
    at.gpu.launch(_KRY, "advance", args, count)
    return new, mat
