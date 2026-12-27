"""Ordered reductions and extrema, with explicit wide integer and double accumulators."""

from __future__ import annotations
import math
import numpy as np
from collections import namedtuple
from .numeric import _HEADER, ref, I
from .buffer import View, axis_at
from .ops import Arithmetic

Result = namedtuple("Result", "values indices")
MinMax = namedtuple("MinMax", "min max")

_REDUCE = (
    _HEADER
    + r"""
// Partition a contiguous dimension, reducing partials inside a warp
// before merging the results in a second launch. The first equal
// extremum, including the first NaN, owns the output index.
__device__ __forceinline__ double plus_d(double a,double b){return a+b;}
__device__ __forceinline__ I plus_d(I a,I b){return (I)((U)a+(U)b);}
template<class T> __device__ __forceinline__ void mergeval(T& v,I& idx,T candidate,I j,int op){
    if(op==0 || op==3 || op==4){v=plus_d(v,candidate);return;}
    if(j<0)return;
    bool nanx=v!=v, nany=candidate!=candidate;
    bool choose=nanx==nany ? ((nanx || candidate==v)?j<idx:(op==1?candidate<v:candidate>v)) : nany;
    if(idx<0 || choose){v=candidate;idx=j;}
}
template<class T> __device__ __forceinline__ void mergewarp(T& x,I& i,int op,int width){
    for(int s=width/2;s;s>>=1){
        T y=__shfl_down_sync(0xffffffffu,x,s,width);
        I j=__shfl_down_sync(0xffffffffu,i,s,width);
        mergeval(x,i,y,j,op);
    }
}
template<class T,int W> __device__ __forceinline__ void group(Ref data,const I *index,Ref out,I *order,
                                                               I rows,I n,I stride,I parts,int op,I total){
    I p=((I)blockIdx.x*blockDim.x+threadIdx.x)/W;
    I row=p/parts,part=p%parts;
    int lane=threadIdx.x%W;
    I start=(row/stride)*stride*n+(row%stride);
    T v=0;I idx=-1;
    if(row<rows){
        for(I j=part*W+lane;j<n;j+=parts*W){
            I a=start+j*stride;
            T x=read<T>(data,a);
            if(op==4 && !total)x=x*x;
            mergeval(v,idx,x,index?index[a]:j,op);
        }
    }
    mergewarp(v,idx,op,W<32?W:32);
    if(W>32){
        __shared__ T tmp[8];__shared__ I ix[8];
        if(!(threadIdx.x%32)){tmp[threadIdx.x/32]=v;ix[threadIdx.x/32]=idx;}
        __syncthreads();
        if(threadIdx.x>=32)return;
        v=threadIdx.x<W/32?tmp[threadIdx.x]:0;idx=threadIdx.x<W/32?ix[threadIdx.x]:-1;
        mergewarp(v,idx,op,32);
    }
    if(!lane && row<rows){
        if(op==3 && parts==1)v/=T(total?total:n);
        if(op==4 && parts==1)v=T(sqrt((double)v));
        write(out,p,v);if(order)order[p]=idx;
    }
}
#define GROUP(tag,T,W) extern "C" __global__ void group_##tag##_##W(Ref x,const I *ix,Ref out,I *order,I rows,I n,I stride,I parts,int op,I total){group<T,W>(x,ix,out,order,rows,n,stride,parts,op,total);}

// Keep the addition order independent of scheduling. Each team has h
// reductions of w lanes. First reduce along x, then y. Cross-block partials
// are indexed by block, not completion order, and merged y first, then x.
// Norms use the same lane order as sums, but a fused square and
// accumulation in the requested precision. Round the square root once,
// never on a partial sum or on rounded higher-precision products.
// A squared sum rounds each product *before* accumulation. This is
// distinct from a vector norm, which permits fused multiply-add.
__device__ __forceinline__ float square_rn(float a){return __fmul_rn(a,a);}
__device__ __forceinline__ double square_rn(double a){return __dmul_rn(a,a);}
template<bool norm,bool square,bool centered,class T,class Input>
__device__ __forceinline__ T update(T acc, const Input* src, I i, const double* mean, int d){
    T x=src[i];
    if(centered)x-=mean[i%d];
    if(square)return acc+square_rn(x);
    return norm ? acc+x*x : acc+x;
}
template<bool norm,bool square=false,bool centered=false,class Input,class T>
__device__ __forceinline__ void totals(const Input* in,T* out,I rows,I n,I inner,
                                                         int w,int h,int parts,int vec,int merge,double scale,
                                                         const double* mean=nullptr,int d=0){
    int size=w*h, lane=threadIdx.x%size;
    I dst=((I)blockIdx.x*blockDim.x+threadIdx.x)/size;
    I row=dst/parts;
    I start=lane+(dst%parts)*size, stride=(I)parts*size;
    T a[4]={};
    if(row<rows){
        const Input* x=in+(row/inner)*inner*n+row%inner;
        if(merge){
            for(I i=lane;i<n;i+=size)a[0]+=x[i];
        }else if(vec){
            // Lane positions in the first aligned word include the gap
            // before x. A short last word goes into accumulator zero.
            // The original elementwise square wrote an aligned temporary.
            int shift=square || sizeof(Input)!=sizeof(T) ? (row*n)%4 : (U(x)/sizeof(T))%4;
            int head=shift?4-shift:0;
            if(shift && start>=shift && start<4)a[0]=update<norm,square,centered>(T(0),x,start-shift,mean,d);
            I tail=head+(n-head)/4*4;
            for(I i=head+start*4;i<tail;i+=4*stride){
                #pragma unroll
                for(int q=0;q<4;q++)a[q]=update<norm,square,centered>(a[q],x,i+q,mean,d);
            }
            if(tail+start<n)a[0]=update<norm,square,centered>(a[0],x,tail+start,mean,d);
        }else{
            for(I i=start;i<n;i+=4*stride){
                #pragma unroll
                for(int q=0;q<4;q++)if(i+q*stride<n)a[q]=update<norm,square,centered>(a[q],x,(i+q*stride)*inner,mean,d);
            }
        }
    }
    T total=((a[0]+a[1])+a[2])+a[3];
    __shared__ T shared[512];
    #pragma unroll
    for(int pass=0;pass<2;pass++){
        bool across=(pass==merge);
        int unit=across?1:w, full=across?w:size;
        for(int gap=full/2;gap>=unit;gap/=2){
            if(gap>=32){
                shared[threadIdx.x]=total;
                __syncthreads();
                if(!(lane&gap))total+=shared[threadIdx.x+gap];
                __syncthreads();
            }else total+=__shfl_down_sync(0xffffffffu,total,gap);
        }
    }
    if(!lane && row<rows)out[dst]=(norm && parts==1) ? sqrt(total) : total*T(scale);
}
#define TOTAL(name,T,norm) extern "C" __global__ void name(const T* a,T* b,I rows,I n,I inner,int w,int h,int parts,int vec,int merge,double scale){totals<norm>(a,b,rows,n,inner,w,h,parts,vec,merge,scale);}
TOTAL(total_s,float,false) TOTAL(total_d,double,false)
TOTAL(norm_s,float,true) TOTAL(norm_d,double,true)
#define SQUARE(name,I1,T) extern "C" __global__ void name(const I1* a,T* b,I rows,I n,I inner,int w,int h,int parts,int vec,int merge,double scale){totals<false,true>(a,b,rows,n,inner,w,h,parts,vec,merge,scale);}
SQUARE(square_s,float,float) SQUARE(square_d,double,double) SQUARE(square_sd,float,double)
extern "C" __global__ void wide_sum(const float* a,double* b,I rows,I n,I inner,int w,int h,
        int parts,int vec,int merge,double scale){
    totals<false>(a,b,rows,n,inner,w,h,parts,vec,merge,scale);
}
extern "C" __global__ void variance_sum(const float* a,double* b,I rows,I n,I inner,int w,int h,
        int parts,int vec,int merge,double scale,const double* mean,int d){
    totals<false,true,true>(a,b,rows,n,inner,w,h,parts,vec,merge,scale,mean,d);
}
GROUP(i,I,4) GROUP(i,I,8) GROUP(i,I,32) GROUP(i,I,256)
GROUP(f,double,4) GROUP(f,double,8) GROUP(f,double,32) GROUP(f,double,256)
"""
)


def axes(x, dim):
    if dim is None or isinstance(dim, (tuple, list)) and not dim:
        return tuple(range(x.ndim))
    if not x.ndim and dim in (0, -1):
        return ()
    pick = dim if isinstance(dim, (tuple, list)) else (dim,)
    a = tuple(sorted(axis_at(j, x.ndim) for j in pick))
    if len(set(a)) != len(a):
        raise ValueError("Repeated axis")
    return a


def _ordered(x, dims):
    n = math.prod(x.shape[a] for a in dims)
    if dims and dims[-1] - dims[0] + 1 != len(dims):
        rem = [i for i in range(x.ndim) if i not in dims]
        return x.permute(*rem, *dims).contiguous(), n, 1
    return x.contiguous(), n, math.prod(x.shape[dims[-1] + 1 :]) if dims else 1


# Both the general reductions and the two-column Krylov operator use
# this exact summation layout. The single-block solver uses up to 1024 rows.
NORM_CHUNK = 1024


def norm_width(n):
    return 4 if n <= 4 else 8 if n <= 8 else 32 if n <= 256 else 256


def sum_tile(rows, n, contiguous=True, outputs=1):
    def pow2(n):
        return 1 << (int(n).bit_length() - 1)

    vec = int(contiguous and n >= 128)
    a, b = (n // 4 if vec else n, rows) if contiguous else (rows // outputs, n)
    budget = 512 // outputs
    height = min(pow2(b), budget // min(32, pow2(a)))
    return min(pow2(a), budget // height), height, vec


def _totals(x, y, rows, n, inner, kind, center=None):
    """Reference reduction-tree dimensions, not a numerical tolerance.

    Four neighboring loads per thread or four adjacent outputs, at most
    512 thread-values per block. Preserve the reference's range of 16 to
    256 input elements per lane when dividing a sum across blocks.
    """
    import ctypes

    if x.dtype not in (np.float32, np.float64):
        return False
    if x.dtype != y.dtype and not (kind in ("square", "widen", "scatter")
                                  and x.dtype == np.float32 and y.dtype == np.float64):
        return False

    def ceil_div(n, m):
        return (n + m - 1) // m

    contiguous = inner == 1
    offset = 0 if kind in ("widen", "scatter", "square") else x.data_ptr() // x.element_size()
    outputs = 1 if contiguous else math.gcd(inner, offset, 4)
    width, height, vec = sum_tile(rows, n, contiguous, outputs)
    w = width if contiguous else 1
    split = ceil_div(n, w) >= min(height * 16, 256)
    h = height if split else 1
    demand = ceil_div(n, w * h)
    grid = ceil_div(rows, outputs * (1 if contiguous else width) * (1 if split else height))
    target = x.gpu.sm * (x.gpu.threads // (width * height))
    parts = 1
    if split and demand >= 256 and grid <= target:
        parts = min(max(ceil_div(target, grid), ceil_div(demand, 256)), ceil_div(demand, 16))
    block = max(32, width * height)
    suffix = "_s" if y.dtype == np.float32 else "_d"
    name = ("norm" if kind == "norm" else "total") + suffix
    scale = float(x.dtype.type(rows) / x.dtype.type(n * rows)) if kind == "mean" else 1.0
    buf = y.new_empty((rows, parts)) if parts > 1 else y

    def run(src, dest, size, inc, count, aligned, merge, weight):
        args = src, dest, I(rows), I(size), I(inc), w, h, count, aligned, merge, ctypes.c_double(weight)
        kernel = name
        if kind == "square" and not merge:
            kernel = "square" + ("_sd" if src.dtype != dest.dtype else suffix)
        elif kind == "widen" and not merge:
            kernel = "wide_sum"
        elif kind == "scatter" and not merge:
            kernel = "variance_sum"
            args = *args, center, len(center)
        x.gpu.launch(_REDUCE, kernel, args, ceil_div(rows * count * w * h, block), block)

    run(x, buf, n, inner, parts, vec, 0, 1.0 if parts > 1 else scale)
    if parts > 1:
        run(buf, y, parts, 1, 1, 0, 1, scale)
    return True


def moments(x, center=None):
    """Column sums, then the total centered square sum, of a raw float tile."""
    n, d = x.shape
    if not x.is_cuda or x.dtype != np.float32 or not x.is_contiguous() or not n or not d:
        raise ValueError("Expected a contiguous device matrix of observations")
    if center is None:
        out = x.new_empty(d, dtype=np.float64)
        _totals(x, out, d, n, d, "widen")
    else:
        if (center.shape != (d,) or center.gpu is not x.gpu or not center.is_contiguous()
                or center.dtype != np.float64):
            raise ValueError("Expected the mean of each feature in double precision")
        out = x.new_empty((), dtype=np.float64)
        _totals(x, out, 1, n*d, 1, "scatter", center)
    return out


def square_sum(x, dtype):
    """x.to(dtype).square().sum(1) without either matrix-sized copy."""
    n, d = x.shape
    if not x.is_cuda or not n or not d:
        return x.to(dtype).square().sum(1)
    y = x.new_empty(n, dtype=dtype)
    if not _totals(x.contiguous(), y, n, d, 1, "square"):
        raise TypeError("Unsupported square-sum precision")
    return y


def reduce(x, kind="sum", dim=None, keepdim=False, *, dtype=None, index=False, out=None):
    dims = axes(x, dim)
    shape = tuple(1 if i in dims else n for i, n in enumerate(x.shape) if keepdim or i not in dims)
    if dtype is not None:
        x = x.to(dtype)
    if kind in ("any", "all"):
        x = x.bool()
    if kind in ("mean", "norm") and x.dtype.kind != "f":
        raise TypeError("Expected a floating-point input")
    if x.dtype.kind == "c":
        raise TypeError("Use real or imaginary part explicitly")
    ty = np.dtype(np.int64 if dtype is None and kind == "sum" and x.dtype.kind in "biu" else x.dtype)
    rows = math.prod(shape)
    t, n, inner = _ordered(x, dims)
    op = {"sum": 0, "amin": 1, "amax": 2, "all": 1, "any": 2, "mean": 3, "norm": 4}[kind]
    if out is not None and (
        out.shape != shape or out.dtype != ty or not out.is_contiguous() or out.gpu is not x.gpu
    ):
        raise ValueError("Invalid reduction output")
    y = out if out is not None else x.new_empty(shape, dtype=ty)
    ix = x.new_empty(shape, dtype=np.int64) if index else None
    if not n:
        if kind in ("amin", "amax"):
            raise ValueError("Cannot reduce an empty axis without an identity")
        y.fill_(float("nan") if kind == "mean" else 1 if kind == "all" else 0)
    elif rows and not x.is_cuda:
        arg = x.buffer
        if op == 4:
            a = np.sqrt(np.sum(np.square(arg, dtype="f8"), axis=dims))
        else:
            fn = {
                "sum": np.sum,
                "mean": np.mean,
                "amin": np.min,
                "amax": np.max,
                "all": np.all,
                "any": np.any,
            }[kind]
            a = fn(arg, axis=dims, **({"dtype": ty} if kind == "sum" else {}))
        y.buffer[...] = a.reshape(shape)
        if index:
            b = t.buffer.reshape(rows // inner, n, inner)
            ix.buffer[...] = (np.argmin if op == 1 else np.argmax)(b, axis=1).reshape(shape)
    elif rows and op in (0, 3, 4) and _totals(t, y, rows, n, inner, kind):
        pass
    elif rows:
        m = "f" if ty.kind == "f" else "i"
        acc = np.float64 if m == "f" else np.int64
        level = None
        size = n
        while True:
            w = norm_width(size)
            # Only split long rows. Keep combined live partials within
            # one item per 1024 inputs plus a per-row tail.
            parts = (size + NORM_CHUNK - 1) // NORM_CHUNK
            z = y if parts == 1 else t.new_empty((rows, parts), dtype=acc)
            ids = ix if parts == 1 or not index else t.new_empty((rows, parts), dtype=np.int64)
            count = rows * parts
            if (count * w + 255) // 256 >= 1 << 31:
                raise ValueError("Reduction grid is too large")
            args = (
                ref(t),
                level,
                ref(z),
                ids,
                I(rows),
                I(size),
                I(inner),
                I(parts),
                op,
                I(n if size != n else 0),
            )
            x.gpu.launch(_REDUCE, f"group_{m}_{w}", args, (count * w + 255) // 256)
            if parts == 1:
                break
            t, level = z, ids
            size, inner = parts, 1
    return Result(y, ix) if index else y


def variance(x, dim=None, unbiased=True, keepdim=False, *, correction=None):
    dims = axes(x, dim)
    n = math.prod(x.shape[j] for j in dims)
    off = int(unbiased) if correction is None else correction
    z = x.double()
    d = z - z.mean(dim, True)
    result = d.square().sum(dim, keepdim)
    if n <= off:
        result.fill_(float("nan"))
    else:
        result.div_(n - off)
    return result.to(x.dtype)


def vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None, out=None):
    if dtype is not None:
        x = x.to(dtype)
    if ord == 2 or ord == "fro" or ord is None:
        return reduce(x, "norm", dim, keepdim, out=out)
    if ord == 1:
        return x.abs().sum(dim, keepdim)
    if ord == math.inf:
        return x.abs().amax(dim, keepdim)
    return x.abs().pow(ord).sum(dim, keepdim).pow(1 / ord)


def aminmax(x, *, dim=None, keepdim=False):
    return MinMax(x.amin(dim, keepdim), x.amax(dim, keepdim))


class Reduced(Arithmetic):
    aminmax = aminmax

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        return reduce(self, "sum", dim, keepdim, dtype=dtype)

    def mean(self, dim=None, keepdim=False, *, dtype=None):
        return reduce(self, "mean", dim, keepdim, dtype=dtype)

    def amax(self, dim=None, keepdim=False):
        return reduce(self, "amax", dim, keepdim)

    def amin(self, dim=None, keepdim=False):
        return reduce(self, "amin", dim, keepdim)

    def argmax(self, dim=None, keepdim=False):
        return reduce(self, "amax", dim, keepdim, index=True).indices

    def argmin(self, dim=None, keepdim=False):
        return reduce(self, "amin", dim, keepdim, index=True).indices

    def max(self, dim=None, keepdim=False):
        if isinstance(dim, View):
            return self.maximum(dim)
        return reduce(self, "amax", dim, keepdim, index=dim is not None)

    def min(self, dim=None, keepdim=False):
        if isinstance(dim, View):
            return self.minimum(dim)
        return reduce(self, "amin", dim, keepdim, index=dim is not None)

    def all(self, dim=None, keepdim=False):
        return reduce(self, "all", dim, keepdim)

    def any(self, dim=None, keepdim=False):
        return reduce(self, "any", dim, keepdim)

    def norm(self, p="fro", dim=None, keepdim=False, *, dtype=None):
        return vector_norm(self, p, dim, keepdim, dtype=dtype)

    def std(self, *args, **kw):
        return variance(self, *args, **kw).sqrt_()

    var = variance
