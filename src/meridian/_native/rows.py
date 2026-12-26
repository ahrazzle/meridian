"""Warp implementations of the native direct-graph row reductions.

Unlike the encoded all-row graph, these consume and return single precision
values. Keep the addition tree of a contiguous row sum (see reduce.py).
"""

from __future__ import annotations

import math
import numpy as np


_ROWS = r"""
constexpr unsigned ALL = 0xffffffffu;
// Four values per lane. For a short row each lane walks across subwarps;
// for an aligned wide row it reads four adjacent elements at a time.
template<int U> __device__ __forceinline__ int column(int i,int lane,int w) {
    return U==4?i*w+lane:(i/4)*128+lane*4+i%4;
}
template<int U> __device__ __forceinline__ float total(float (&a)[U]) {
    float v=0.f;
    #pragma unroll
    for(int i=0;i<4;i++) v+=U==4?a[i]:a[i]+a[i+4];
    #pragma unroll
    for(int gap=16;gap;gap>>=1)v+=__shfl_xor_sync(ALL,v,gap);
    return v;
}
// Inputs are already span-normalized. Their minimum is exactly zero,
// so softmax does not need an extra shift. Keep the four operations
// p=exp(...), divide by sum, log(p), multiply by p separately rounded.
template<int U> __device__ __forceinline__ void search(const float* x,const bool* span,
       float* y,float* sigma,int n,int k,int w,float target,float lower,int steps) {
    int lane=threadIdx.x%32,r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(r>=n)return;
    long long base=(long long)r*k;
    float d[U],p[U];bool active[U];
    #pragma unroll
    for(int i=0;i<U;i++){
        int j=column<U>(i,lane,w);
        active[i]=lane<w && j<k;
        d[i]=active[i]?x[base+j]:0.f;
    }
    float a=lower,b=0.f,high=10.f;
    for(int step=-6;step<=steps;step++) {
        if(!step)b=logf(high);
        float mid=.5f*(a+b),inv=expf(-mid);
        #pragma unroll
        for(int i=0;i<U;i++)p[i]=active[i]?expf(step<0?-d[i]/high:-d[i]*inv):0.f;
        float value=total(p);
        if(!sigma){
            float h[U];
            #pragma unroll
            for(int i=0;i<U;i++){
                p[i]/=value;
                h[i]=__fmul_rn(p[i],logf(fmaxf(1.e-12f,p[i])));
            }
            value=-total(h);
        }
        if(step<0){if(span[r] && value<target)high*=4.f;}
        else if(step==steps){
            float t=fmaxf(expf(mid),1.e-30f);
            if(sigma && lane==0)sigma[r]=t;
            #pragma unroll
            for(int i=0;i<U;i++)if(active[i]){
                int j=column<U>(i,lane,w);
                y[base+j]=sigma?fminf(1.f,fmaxf(1.e-6f,expf(-d[i]/t))):p[i];
            }
        }else if(value<target)a=mid;else b=mid;
    }
}
extern "C" __global__ void bisect(const float* x,const bool* span,float* y,float* sigma,
       int n,int k,int w,float target,float lower,int steps){
    if(k<128)search<4>(x,span,y,sigma,n,k,w,target,lower,steps);
    else search<8>(x,span,y,sigma,n,k,w,target,lower,steps);
}
// One warp per edge. Compare sorted id lists at the lower bound. This
// preserves the first agreeing position even for repeated neighbour ids.
template<int U> __device__ __forceinline__ void join(const long long* ids,const int* sorted,
       const float* mass,float* out,int n,int k,int w){
    int lane=threadIdx.x%32;
    long long edge=(long long)blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(edge>=(long long)n*k)return;
    long long u=edge/k*k,v=ids[edge];
    float p[U];
    #pragma unroll
    for(int i=0;i<U;i++){
        int j=column<U>(i,lane,w);float value=0.f;
        if(lane<w && j<k && v>=0 && v<n){
            int key=sorted[u+j],lo=0,hi=k;
            while(lo<hi){int b=(lo+hi)/2;if(sorted[v*k+b]<key)lo=b+1;else hi=b;}
            if(key<n && lo<k && sorted[v*k+lo]==key)value=__fmul_rn(mass[u+j],mass[v*k+lo]);
        }
        p[i]=value;
    }
    float t=total(p);
    if(!lane)out[edge]=t;
}
extern "C" __global__ void overlap(const long long* ids,const int* sorted,const float* mass,
                                   float* out,int n,int k,int w){
    if(k<128)join<4>(ids,sorted,mass,out,n,k,w);
    else join<8>(ids,sorted,mass,out,n,k,w);
}
// Chart rows use the same reduction tree. k <= 64; the lane spacing is
// the greatest power of two no larger than k, capped at one warp.
extern "C" __global__ void dimensions(const float* dist,float* dst,int n,int k,int w){
    int lane=threadIdx.x%32,r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(r>=n)return;
    const float *row=dist+(long long)r*k;
    float a=fmaxf(row[k-1],1.e-12f),cut=__fmul_rn(2.e-3f,a);
    float logs[4],count[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=i*w+lane;
        float x=lane<w && j<k-1?row[j]:0.f;
        bool keep=x>cut && a>1.e-12f;
        count[i]=float(keep);
        logs[i]=keep?logf(fmaxf(1.f,a/fmaxf(x,1.e-12f))):0.f;
    }
    float sum=total(logs),v=total(count);
    if(!lane)dst[r]=v>0.f?sum/v:__int_as_float(0x7fc00000);
}
extern "C" __global__ void chart(const float* distance,const float* mix,float* dest,
                                 int n,int groupsize,int k,int w,float inv,float target,const bool* all_soft){
    const bool soft=*all_soft;
    int lane=threadIdx.x%32,r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(r>=n)return;
    long long base=(long long)r*k;
    const float* row=distance+base;
    float x[4],s[4],e[4];bool ok[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=i*w+lane;
        ok[i]=lane<w && j<k;
        x[i]=ok[i]?row[j]-row[0]:0.f;
    }
    float mean=__fmul_rn(total(x),inv);
    #pragma unroll
    for(int i=0;i<4;i++)s[i]=ok[i]?expf(-x[i]/fmaxf(mean,1.e-9f)):0.f;
    float zsoft=total(s),z=1.f;
    if(!soft){
        float hi=fmaxf(row[k-1]-row[0],1.e-24f);
        float lo=logf(fmaxf(hi*1.e-12f,1.e-30f));
        hi=logf(hi*8.f);
        float sig=fminf(hi,fmaxf(lo,logf(fmaxf(mean,1.e-30f))));
        for(int t=0;t<6;t++){
            float g[4],u=expf(-sig);
            #pragma unroll
            for(int i=0;i<4;i++){
                float a=__fmul_rn(x[i],u);
                e[i]=ok[i]?expf(-a):0.f;
                g[i]=__fmul_rn(e[i],a);
            }
            float mass=fmaxf(1.e-12f,total(e));
            float err=target-logf(mass),fp=total(g)/mass;
            float step=fminf(3.f,fmaxf(-3.f,err/fmaxf(fp,1.e-4f)));
            sig=fminf(hi,fmaxf(lo,sig+step));
        }
        #pragma unroll
        for(int i=0;i<4;i++)e[i]=ok[i]?expf(-x[i]*expf(-sig)):0.f;
        z=fmaxf(1.e-12f,total(e));
    }
    float a=mix[r/groupsize];
    #pragma unroll
    for(int i=0;i<4;i++)if(ok[i]){
        float p=s[i]/zsoft;
        dest[base+i*w+lane]=soft?p:__fadd_rn(__fmul_rn(1.f-a,e[i]/z),__fmul_rn(a,p));
    }
}
// Preserve the rounded subtraction and multiplication used before the
// original integer saturation. In particular do not use a scaled FMA.
extern "C" __global__ void keys(const float* xy,const float* low,const float* unit,
                                long long* out,int n,int depth){
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    long long key=0;
    #pragma unroll
    for(int c=0;c<2;c++){
        float x=__fmul_rn(__fsub_rn(xy[2*i+c],low[c]),*unit);
        long long v=min((1LL<<depth)-1,max(0LL,__float2ll_rz(x)));
        for(int b=0;b<depth;b++)key|=((v>>b)&1)<<(2*b+c);
    }
    out[i]=key;
}

"""


def _width(n, k):
    if not 0 < n < 1 << 31 or not 0 < k <= 256 or (k >= 128 and k % 4):
        return None
    a = k if k < 128 else k // 4
    w = 1 << (a.bit_length() - 1)
    h = min(1 << (n.bit_length() - 1), 512 // min(w, 32))
    return min(w, 512 // h) if min(w, 512 // h) <= 32 else None


def bisect(x, span, target, gaussian, steps=24):
    n, k = x.shape
    w = _width(n, k)
    if not w or not x.is_cuda or x.dtype != np.float32 or not 0 <= steps < 1 << 31:
        return None
    sigma = None if gaussian else x.new_empty((n, 1))
    y = x.new_empty((n, k))
    lower = math.log(1e-24 if gaussian else 1e-12)
    args = x.contiguous(), span.contiguous(), y, sigma, n, k, w, float(target), lower, int(steps)
    x.gpu.launch(_ROWS, "bisect", args, (n + 7) // 8)
    return y if gaussian else (sigma, y)


def overlap(ids, sorted_ids, mass):
    n, k = ids.shape
    w = _width(n * k, k)
    if not w or ids.dtype != np.int64 or sorted_ids.dtype != np.int32:
        return None
    out = mass.new_empty((n, k))
    args = ids.contiguous(), sorted_ids.contiguous(), mass.contiguous(), out, n, k, w
    mass.gpu.launch(_ROWS, "overlap", args, (n * k + 7) // 8)
    return out


def chart(d, mix=None, *, soft=None):
    """First the inverse-dimension observations; then the chart weights."""
    groups, size, k = d.shape
    n = groups * size
    w = _width(n, k if mix is not None else k - 1)
    if not w or not d.is_cuda or d.dtype != np.float32 or k > 64:
        return None
    if mix is None:
        out = d.new_empty((groups, size))
        args = d.contiguous(), out, n, k, w
        d.gpu.launch(_ROWS, "dimensions", args, (n + 7) // 8)
    else:
        if mix.shape != (groups,) or mix.dtype != d.dtype or mix.gpu is not d.gpu:
            return None
        out = d.new_empty(d.shape)
        inv = float(np.float32(n) / np.float32(k * n))
        target = math.log(math.log2(max(k, 2)))
        if soft is None or soft.dtype != np.bool_ or soft.gpu is not d.gpu or soft.shape != ():
            raise TypeError("Expected a device Boolean scalar for chart weighting")
        args = d.contiguous(), mix.contiguous(), out, n, size, k, w, inv, target, soft
        d.gpu.launch(_ROWS, "chart", args, (n + 7) // 8)
    return out


def keys(y, low, unit, depth):
    n = len(y)
    if (
        not y.is_cuda
        or y.dtype != np.float32
        or y.shape != (n, 2)
        or low.shape != (2,)
        or low.gpu is not y.gpu
        or unit.gpu is not y.gpu
        or unit.ndim
        or not 0 < n < 1 << 31
        or low.dtype != y.dtype
        or unit.dtype != y.dtype
        or not 0 < depth <= 31
    ):
        return None
    out = y.new_empty(n, dtype=np.int64)
    args = y.contiguous(), low.contiguous(), unit, out, n, depth
    y.gpu.launch(_ROWS, "keys", args, (n + 255) // 256)
    return out
