"""Row-wise inclusive sums and stable, integer-key radix order on a CUDA stream."""

from __future__ import annotations
import ctypes as ct
import numpy as np

I = ct.c_longlong
U = ct.c_ulonglong
_SCAN = r"""
typedef long long I;
// Run-start flags hold nonnegative offsets. Their prefix maximum
// returns the most recent boundary (zero before the first boundary).
template<class T, bool boundary> __device__ __forceinline__ T combine(T a,T b){
    if(boundary)return a>b?a:b;
    return a+b;
}
template<class T, bool boundary> __device__ __forceinline__ T integrate(T x,int lane) {
    #pragma unroll
    for (int s=1; s<32; s<<=1) {
        T z=__shfl_up_sync(0xffffffffu,x,s);
        if(lane>=s)x=combine<T,boundary>(x,z);
    }
    return x;
}
template<class T, bool boundary> __device__ __forceinline__ void prefix(T* x,T* carry,int cols,int parts) {
    __shared__ T subtotal[32];
    int part=blockIdx.x%parts, row=blockIdx.x/parts;
    int t=threadIdx.x, lane=t%32, warp=t/32;
    I i=I(part)*1024+4*t, pos=I(row)*cols+i;
    T s[4], acc=0;
    #pragma unroll
    for(int j=0;j<4;j++) {acc=combine<T,boundary>(acc,i+j<cols?x[pos+j]:T(0));s[j]=acc;}
    T high=integrate<T,boundary>(acc,lane);
    T prev=__shfl_up_sync(0xffffffffu,high,1);
    if(lane==31)subtotal[warp]=high;
    __syncthreads();
    if(!warp) {
        T z=integrate<T,boundary>(lane<8?subtotal[lane]:T(0),lane);
        if(lane<8)subtotal[lane]=z;
        if(lane==7 && carry)carry[blockIdx.x]=z;
    }
    __syncthreads();
    T prior=combine<T,boundary>(warp?subtotal[warp-1]:T(0),lane?prev:T(0));
    #pragma unroll
    for(int j=0;j<4;j++)if(i+j<cols)x[pos+j]=combine<T,boundary>(s[j],prior);
}
#define SCAN(name,T,boundary) \
extern "C" __global__ void prefix_##name(T* x,T* hi,int cols,int parts) {prefix<T,boundary>(x,hi,cols,parts);} \
extern "C" __global__ void carry_##name(T* x,const T* hi,int cols,int parts) { \
    int part=blockIdx.x%parts,row=blockIdx.x/parts; if(!part) return; \
    T val=hi[blockIdx.x-1]; I i=I(part)*1024+threadIdx.x; \
    for(int j=0;j<4 && i<cols;j++,i+=256)x[I(row)*cols+i]=combine<T,boundary>(x[I(row)*cols+i],val); \
}
SCAN(i4,int,false)
SCAN(i8,I,false)
SCAN(f4,float,false)
SCAN(f8,double,false)
SCAN(starts,I,true)
"""

_ORDER = r"""
typedef long long I;
typedef unsigned long long U;
// Map every supported signed key to an unsigned monotonically increasing
// key. Keep equal zeros and all NaNs in original order. Retain raw payload
// bytes separately rather than trying to undo the mapping on output.
__device__ __forceinline__ U raw(const void* x,I i,int b){
    if(b==8)return ((const U*)x)[i];
    if(b==4)return ((const unsigned*)x)[i];
    if(b==2)return ((const unsigned short*)x)[i];
    return ((const unsigned char*)x)[i];
}
__device__ __forceinline__ void put(void* dst,I i,int b,U z){
    if(b==8)((U*)dst)[i]=z;
    else if(b==4)((unsigned*)dst)[i]=(unsigned)z;
    else if(b==2)((unsigned short*)dst)[i]=(unsigned short)z;
    else ((unsigned char*)dst)[i]=(unsigned char)z;
}
__device__ __forceinline__ U rad(U v,int b,int kind,U mask,int desc){
    U sign=1ULL<<(b*8-1);
    if(kind==1)v^=sign;
    if(kind==2) {
        U abs=v & (sign-1), inf=b==4?0x7f800000ULL:0x7ff0000000000000ULL;
        if(!abs)v=sign;
        else if(abs>inf)v=mask;
        else v=v&sign ? ~v : v^sign;
    }
    return (desc?~v:v)&mask;
}
template<class T> __device__ __forceinline__ void prepare(const void* x,T* keys,unsigned* index,I n,int width,int b,int kind,U mask,int desc){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n){keys[i]=(T)rad(raw(x,i,b),b,kind,mask,desc);index[i]=(unsigned)(i%width);}
}
template<class T> __device__ __forceinline__ void counts(const T* key,int* hist,int width,int parts,int shift){
    __shared__ int bins[8][16];
    int t=threadIdx.x,w=t/32;
    if(t<128)bins[w*2+(t%32)/16][t%16]=0;
    __syncthreads();
    int part=blockIdx.x%parts, row=blockIdx.x/parts;
    I start=I(row)*width,i=I(part)*1024+t;
    #pragma unroll
    for(int j=0;j<4;j++,i+=256)if(i<width)atomicAdd(&bins[w][(key[start+i]>>shift)&15],1);
    __syncthreads();
    if(t<16){int total=0;
        #pragma unroll
        for(int j=0;j<8;++j)total+=bins[j][t];
        hist[(I(row)*16+t)*parts+part]=total;
    }
}
template<class T> __device__ __forceinline__ void scatter(const T* keys,const unsigned* idx,T* out,unsigned* ids,
        const int* hist,int width,int parts,int shift){
    __shared__ int bins[32][17];
    int t=threadIdx.x, w=t/32, lane=t%32, part=blockIdx.x%parts, row=blockIdx.x/parts;
    I start=I(row)*width, i=I(part)*1024+t;
    #pragma unroll
    for(int j=t;j<512;j+=256)bins[j/16][j%16]=0;
    __syncthreads();
    T key[4];unsigned col[4];int digit[4],rank[4];
    #pragma unroll
    for(int j=0;j<4;++j){
        I p=i+j*256;
        key[j]=p<width?keys[start+p]:0;
        col[j]=p<width?idx[start+p]:0;
        int d=digit[j]=p<width?int((key[j]>>shift)&15):16;
        unsigned peers=__match_any_sync(0xffffffffu,d);
        rank[j]=__popc(peers&((1u<<lane)-1u));
        if(d<16 && !rank[j])bins[8*j+w][d]=__popc(peers);
    }
    __syncthreads();
    #pragma unroll
    for(int digit=w;digit<16;digit+=8) {
        int x=bins[lane][digit];int prefix=x;
        #pragma unroll
        for(int s=1;s<32;s<<=1){int v=__shfl_up_sync(0xffffffffu,prefix,s);if(lane>=s)prefix+=v;}
        int word=digit*parts+part;
        int offset=word?hist[I(row)*parts*16+word-1]:0;
        bins[lane][digit]=offset+(prefix-x);
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<4;j++)if(i+256*j<width){
        I p=start+bins[8*j+w][digit[j]]+rank[j];
        out[p]=key[j];ids[p]=col[j];
    }
}
#define KEY(name,T) \
extern "C" __global__ void prepare_##name(const void* x,T* keys,unsigned* ids,I n,int width,int b,int kind,U mask,int desc){prepare(x,keys,ids,n,width,b,kind,mask,desc);} \
extern "C" __global__ void counts_##name(const T* k,int* h,int width,int parts,int shift){counts(k,h,width,parts,shift);} \
extern "C" __global__ void scatter_##name(const T* x,const unsigned* ix,T* y,unsigned* iy,const int* hist,int width,int parts,int shift){scatter(x,ix,y,iy,hist,width,parts,shift);}
KEY(u4,unsigned)
KEY(u8,U)
extern "C" __global__ void extract(const void* rawdata,const unsigned* order,void* output,I* ids,I n,int width,int keep,int b){
    I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n)return;
    I base=i/keep*width;unsigned col=order[base+i%keep];
    if(ids)ids[i]=col;
    if(output)put(output,i,b,raw(rawdata,base+col,b));
}

// Each lane retains its four best (ordered key, original column) pairs.
// A value below the first four in its lane cannot make the first four
// across the warp. Pop the globally best lane front once per output.
extern "C" __global__ void short_rows(const void* src,void* dst,I* ids,I rows,int width,int k,int kind,int desc){
    I row=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    int lane=threadIdx.x&31;
    U x0=~0ULL,x1=~0ULL,x2=~0ULL,x3=~0ULL;
    for(I j=lane;j<width;j+=32){
        U t=(rad(raw(src,row*width+j,4),4,kind,0xffffffffu,desc)<<32)|U(j);
        U v=max(x0,t);x0=min(x0,t);
        t=max(x1,v);x1=min(x1,v);
        v=max(x2,t);x2=min(x2,t);x3=min(x3,v);
    }
    for(int j=0;j<k;j++){
        U head=x0;
        #pragma unroll
        for(int shift=16;shift;shift>>=1)head=min(head,__shfl_down_sync(0xffffffffu,head,shift));
        U pick=__shfl_sync(0xffffffffu,head,0);
        if(x0==pick){x0=x1;x1=x2;x2=x3;x3=~0ULL;}
        if(lane==j){
            unsigned col=(unsigned)pick;ids[row*k+j]=col;
            put(dst,row*k+j,4,raw(src,row*width+col,4));
        }
    }
}

__device__ __forceinline__ void bitonic(int lane,int& id,U& bits,U& key){
#pragma unroll
for(int group=2;group<=32;group*=2){
    #pragma unroll
    for(int bit=group>>1;bit;bit>>=1){
        int other=__shfl_xor_sync(0xffffffffu,id,bit);
        U vk=__shfl_xor_sync(0xffffffffu,key,bit);
        U vb=__shfl_xor_sync(0xffffffffu,bits,bit);
        bool high=lane&bit;
        bool first=high? (id<0 || (other>=0 && vk<key)) : (other<0 || (id>=0 && key<vk));
        if(first==bool(lane&group)){id=other;bits=vb;key=vk;}
    }
}

}

// Match the legacy CUDA top-k tie convention. The unsorted prefix
// is in column order: strictly better than the cutoff first, then the
// remaining equal keys. The short-row bitonic network has 32 slots,
// invalid keys last. Equal valid keys exchange on its ascending steps.
extern "C" __global__ void ordered_ties(void* values,I* ids,I rows,int k,int b,int kind,int desc,int sorted){
    I row=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    int lane=threadIdx.x&31;bool valid=lane<k;
    I i=row*k+lane;
    U bits=valid?raw(values,i,b):0;
    int id=valid?(int)ids[i]:-1;
    U mask=~0ULL>>(64-8*b);
    U key=rad(bits,b,kind,mask,desc);
    U left=__shfl_up_sync(0xffffffffu,key,1);
    if(sorted && !__any_sync(0xffffffffu,valid && lane && key==left))return;
    U last=__shfl_sync(0xffffffffu,key,k-1);
    U pos=valid?(U(key==last)<<32)|unsigned(id):~0ULL;
    // Reverse the column permutation by ranking each retained position.
    int rank=0;
    for(int j=0;j<k;j++)rank+=__shfl_sync(0xffffffffu,pos,j)<pos;
    int take=lane;
    for(int j=0;j<k;j++)if(__shfl_sync(0xffffffffu,rank,j)==lane)take=j;
    bits=__shfl_sync(0xffffffffu,bits,take);
    key=__shfl_sync(0xffffffffu,key,take);
    id=__shfl_sync(0xffffffffu,id,take);
    if(sorted){
        bitonic(lane,id,bits,key);
    }
    if(valid){put(values,i,b,bits);ids[i]=id;}
}
// A separate column breaks all ties, including NaNs, infinities and signed
// zero. The invalid tail has the largest key and an out-of-range column.
extern "C" __global__ void warp_rows(const void* src,void* dst,I* ids,I rows,int width,int keep,
                                    int b,int kind,int desc,int stable){
    I row=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    int lane=threadIdx.x&31;
    int id=lane;
    U value=lane<width ? raw(src,row*width+lane,b):0;
    U key=lane<width ? rad(value,b,kind,~0ULL>>(64-8*b),desc) : ~0ULL;
    if(!stable){
        if(lane>=width)id=-1;
        bitonic(lane,id,value,key);
    } else
    #pragma unroll
    for(int length=2;length<=32;length<<=1){
        #pragma unroll
        for(int bit=length/2;bit;bit>>=1){
            int other=__shfl_xor_sync(0xffffffffu,id,bit);
            U k=__shfl_xor_sync(0xffffffffu,key,bit);
            U v=__shfl_xor_sync(0xffffffffu,value,bit);
            bool take=(k<key || (k==key && other<id));
            if(take ^ bool(lane&bit) ^ bool(lane&length)){
                id=other;key=k;value=v;
            }
        }
    }
    if(lane<keep){
        if(ids)ids[row*keep+lane]=id;
        if(dst)put(dst,row*keep+lane,b,value);
    }
}

__device__ __forceinline__ U label(const unsigned *x,int j,int kind,int desc){
    return (rad(x[j],4,kind,0xffffffffu,desc)<<32) | unsigned(j);
}

// The k-th smallest of one witness per lane upper-bounds the k-th key
// over all columns. Select all keys <= that limit, including the witness.
// If more than two keys per thread on average survived, find the exact
// cutoff over the same unsigned keys by a parallel binary search.
extern "C" __global__ void panel_rows(const unsigned* src,unsigned* dst,I* ids,
                                     int width,int k,int kind,int desc){
    constexpr int lanes=128, room=2*lanes;
    const int t=threadIdx.x;
    I base=I(blockIdx.x)*k;
    const unsigned* x=src+I(blockIdx.x)*width;
    U first=~0ULL;
    for(I j=t;j<width;j+=lanes)first=min(first,label(x,j,kind,desc));
    __shared__ U compact[room],cutoff;
    __shared__ int used;
    compact[t]=first;
    if(!t)used=0;
    __syncthreads();
    if(t<32){
        U list[lanes/32];
        #pragma unroll
        for(int i=0;i<lanes/32;i++)list[i]=compact[32*i+t];
        #pragma unroll
        for(int h=2;h<=lanes;h*=2){
            #pragma unroll
            for(int bit=h/2;bit;bit/=2){
                U temp[lanes/32];
                #pragma unroll
                for(int i=0;i<lanes/32;i++){
                    U v=bit<32?__shfl_xor_sync(0xffffffffu,list[i],bit):list[i^(bit/32)];
                    int p=32*i+t;
                    temp[i]=(bool(p&h)^bool(p&bit))?max(list[i],v):min(list[i],v);
                }
                #pragma unroll
                for(int i=0;i<lanes/32;i++)list[i]=temp[i];
            }
        }
        #pragma unroll
        for(int i=0;i<lanes/32;i++)if(t+32*i==k-1)cutoff=list[i];
    }
    __syncthreads();
    for(I j=t;j<width;j+=lanes){
        U key=label(x,j,kind,desc);
        if(key<=cutoff){int p=atomicAdd(&used,1);if(p<room)compact[p]=key;}
    }
    __syncthreads();
    if(used>room){
        U lo=0,hi=cutoff;
        while(lo<hi){
            U mid=lo+(hi-lo)/2;
            int n=0;
            for(I j=t;j<width;j+=lanes)n+=label(x,j,kind,desc)<=mid;
            compact[t]=n;
            __syncthreads();
            if(t<32){
                int count=compact[t]+compact[t+32]+compact[t+64]+compact[t+96];
                #pragma unroll
                for(int bit=16;bit;bit>>=1)count+=__shfl_down_sync(0xffffffffu,count,bit);
                if(!t)used=count;
            }
            __syncthreads();
            if(used>=k)hi=mid;else lo=mid+1;
        }
        __syncthreads();
        if(!t)used=0;
        __syncthreads();
        for(I j=t;j<width;j+=lanes){U key=label(x,j,kind,desc);if(key<=lo)compact[atomicAdd(&used,1)]=key;}
        __syncthreads();
    }
    for(int j=t;j<used;j+=lanes){
        U key=compact[j];int rank=0;
        #pragma unroll 8
        for(int u=0;u<used;u++)rank+=compact[u]<key;
        if(rank<k){ids[base+rank]=(unsigned)key;dst[base+rank]=x[(unsigned)key];}
    }
}

// Single order statistic without the key and permutation workspaces of
// a full sort. Consecutive slabs preserve input order in a mixed-sign
// zero or NaN tie. Histograms count exact radix digits, not rounded data.
extern "C" __global__ void rank_counts(const unsigned* x, int n, int span,
        const unsigned* state, int* hist, int shift, int parts) {
    int group=blockIdx.x/parts, stride=gridDim.x==parts ? 1 : 2;
    state+=group*3;
    __shared__ int count[257];
    int t=threadIdx.x;
    count[t]=0;
    if(!t)count[256]=0;
    __syncthreads();
    I start=I(blockIdx.x%parts)*span, end=min(start+span,I(n));
    unsigned high=shift==24 ? 0u : state[0];
    unsigned mask=0xffffff00u<<shift;
    for(I i=start+t;i<end;i+=256){
        unsigned key=(unsigned)rad(x[i*stride+group%2],4,2,0xffffffffu,group/2);
        if((key&mask)==high)atomicAdd(&count[(key>>shift)&255],1);
        if(shift==24 && key==0xffffffffu)atomicAdd(&count[256],1);
    }
    __syncthreads();
    hist[blockIdx.x*257+t]=count[t];
    if(!t)hist[blockIdx.x*257+256]=count[256];
}
extern "C" __global__ void rank_digit(unsigned* state, const int* hist,
        int parts, int n, int shift, int omit, int rank) {
    state+=blockIdx.x*3;
    hist+=blockIdx.x*257*parts;
    __shared__ int r[256];
    __shared__ unsigned high, position;
    int t=threadIdx.x, total=0;
    for(int i=0;i<parts;i++)total+=hist[257*i+t];
    if(t==0){
        if(shift==24){
            int bad=0;
            for(int i=0;i<parts;i++)bad+=hist[257*i+256];
            high=0;
            position=rank>=0 ? rank : omit ? max(n-bad-1,0)/2 : bad?n-1:(n-1)/2;
        }else{high=state[0];position=state[1];}
    }
    r[t]=total;
    __syncthreads();
    #pragma unroll
    for(int delta=1;delta<256;delta*=2){
        int prev=t>=delta?r[t-delta]:0;
        __syncthreads();
        r[t]+=prev;
        __syncthreads();
    }
    unsigned left=r[t]-total;
    if(left<=position && position<(unsigned)r[t]){
        state[0]=high|(unsigned(t)<<shift);
        state[1]=position-left;
        state[2]=0;
    }
}
// Collect strictly earlier keys plus exactly the remaining multiplicity of
// the boundary. Ties here are coordinate values, not particle identities.
extern "C" __global__ void tail_values(const unsigned* x, unsigned* state,
        unsigned* out, int parts, int n, int span, int k) {
    int group=blockIdx.x/parts, axis=group%2, desc=group/2;
    state+=3*group;
    out+=group*k;
    unsigned cut=state[0], count=state[1]+1;
    unsigned key=desc ? ~cut : cut;
    unsigned bits=key&0x80000000u ? key^0x80000000u : ~key;
    I lo=I(blockIdx.x%parts)*span, hi=min(lo+span,I(n));
    for(I i=lo+threadIdx.x;i<hi;i+=256){
        if(i<count)out[k-count+i]=bits;
        unsigned x0=x[2*i+axis];
        if(rad(x0,4,2,0xffffffffu,desc)<cut)
            out[atomicAdd(&state[2],1u)]=x0;
    }
}
// For all ordinary values the complete key has one exact inverse.
// Only zero and NaN keys can cover more than one bit pattern. In that
// case locate the residual ordinal in the final bin, in original order.
extern "C" __global__ void median_value(const unsigned* x, int n, int span,
        const unsigned* state, const int* hist, int parts, unsigned* result) {
    unsigned key=state[0];
    int t=threadIdx.x;
    if(key!=0x80000000u && key!=0xffffffffu){
        if(!t)*result=key&0x80000000u?key^0x80000000u:~key;
        return;
    }
    __shared__ int chosen, ordinal, counts[8];
    if(!t){
        int k=state[1];
        for(int i=0;i<parts;i++){
            int count=hist[i*257+(key&255)];
            if(k<count){chosen=i;ordinal=k;break;}
            k-=count;
        }
    }
    __syncthreads();
    int k=ordinal;
    I first=I(chosen)*span, end=min(first+span,I(n));
    for(I i=first;i<end;i+=256){
        unsigned v=i+t<end?x[i+t]:0;
        bool same=i+t<end && rad(v,4,2,0xffffffffu,0)==key;
        unsigned bits=__ballot_sync(0xffffffffu,same);
        if(!(t%32))counts[t/32]=__popc(bits);
        int found=__syncthreads_count(same);
        if(k<found){
            int rank=__popc(bits&((1u<<(t%32))-1u));
            for(int w=0;w<t/32;w++)rank+=counts[w];
            if(same && k==rank)*result=v;
            return;
        }
        k-=found;
    }
}
"""


def _boundaries(data, n, *, omit=False, k=None):
    dev = data.gpu
    if not 0 < n < (1 << 31) or (k is not None and not 0 < k <= n):
        raise ValueError("Invalid order statistic extent")
    # One wave of complete 256-thread slabs per statistic. The histogram
    # is independent of input size. Each scan fixes one exact key byte.
    limit = dev.sm * (dev.threads // 256)
    span = ((n + limit * 256 - 1) // (limit * 256)) * 256
    parts = (n + span - 1) // span
    groups = 1 if k is None else 4
    state = dev.allocate(12 * groups)
    hist = dev.allocate(parts * groups * 257 * 4)
    for shift in (24, 16, 8, 0):
        args = data, n, span, state, hist, shift, parts
        dev.launch(_ORDER, "rank_counts", args, parts * groups)
        args = state, hist, parts, n, shift, int(omit), -1 if k is None else k - 1
        dev.launch(_ORDER, "rank_digit", args, groups)
    return state, hist, span, parts


def median_float(data, omit_nan):
    """Scalar lower median of contiguous float32, exact, with bounded storage."""
    dev = data.gpu
    n = data.numel()
    state, hist, span, parts = _boundaries(data, n, omit=omit_nan)
    out = data.new_empty(())
    dev.launch(_ORDER, "median_value", (data, n, span, state, hist, parts, out), 1)
    return out


def _tails(rows, out):
    n, k = len(rows), out.shape[1]
    state, _, span, parts = _boundaries(rows, n, k=k)
    args = rows, state, out, parts, n, span, k
    rows.gpu.launch(_ORDER, "tail_values", args, parts * 4)


def tails_float(data, k):
    """Both tails of both map axes. No permutation or full input sort."""
    from .commands import emit
    if data.shape != (len(data), 2) or data.dtype != np.float32:
        raise ValueError("Expected a float32 two-coordinate map")
    out = data.new_empty((4, k))
    emit(_tails, (data.contiguous(), out))
    edges = out.cpu().numpy()
    edges.sort(axis=1)
    return edges[:2].T, edges[2:, ::-1].T


def prefix_inplace(dev, x, dtype, rows, cols, *, starts=False):
    """Inclusive scan; each row owns a disjoint range of global positions."""
    d = np.dtype(dtype)
    kind = d.kind + str(d.itemsize)
    if not 0 <= cols < (1 << 31) or rows < 0 or kind not in ("i4", "i8", "f4", "f8"):
        raise ValueError("Invalid prefix sum type or shape")
    if starts:
        if kind != "i8":
            raise TypeError("Run starts must be int64")
        kind = "starts"
    if not cols or not rows:
        return
    parts = (cols + 1023) // 1024
    if parts * rows >= 1 << 31:
        raise ValueError("Too many prefix tiles")
    carry = dev.allocate(rows * parts * d.itemsize) if parts > 1 else None
    args = x, carry, cols, parts
    dev.launch(_SCAN, "prefix_" + kind, args, rows * parts)
    if carry is not None:
        prefix_inplace(dev, carry, d, rows, parts, starts=starts)
        dev.launch(_SCAN, "carry_" + kind, args, rows * parts)


def rank(
    dev,
    data,
    dtype,
    rows,
    width,
    keep=None,
    *,
    desc=False,
    bits=None,
    keys=False,
    ids=True,
    values=True,
    stable=True,
):
    """Return values and int64 row-relative positions, stable within equal values."""
    if keep is None:
        keep = width
    d = np.dtype(dtype)
    b = d.itemsize
    if d.kind not in "bifu" or b not in (1, 2, 4, 8) or d.kind == "f" and b < 4:
        raise TypeError("Unsupported order key")
    if bits is None:
        bits = 8 * b
    if not 0 <= bits <= 8 * b or (bits < 8 * b and d.kind != "u"):
        raise ValueError("Expected low bits of unsigned keys")
    if keys and b != 8:
        raise ValueError("Random order requires uint64 keys")
    if not 0 <= keep <= width < (1 << 31) or rows < 0:
        raise ValueError("Incorrect sort shape")
    n = width * rows
    take = rows * keep
    if not take:
        return dev.allocate(0) if values or keys else None, dev.allocate(0) if ids else None
    # A warp holds one register per key, padding the final at most 31 lanes.
    # For a wide panel, all witnesses and the returned keys fit a block;
    # thin batches still use the tiled radix pass to fill the device.
    if width <= 32 and not keys and bits == 8 * b and rows < 8 * (1 << 31):
        result = dev.allocate(take * b) if values else None
        indices = dev.allocate(take * 8) if ids else None
        args = (
            data,
            result,
            indices,
            I(rows),
            width,
            keep,
            b,
            {"i": 1, "f": 2}.get(d.kind, 0),
            int(desc),
            int(stable),
        )
        dev.launch(_ORDER, "warp_rows", args, (rows + 7) // 8)
        return result, indices
    if (
        b == 4
        and keep <= 128
        and ids
        and values
        and not keys
        and bits == 32
        and dev.sm <= rows < (1 << 31)
    ):
        result = dev.allocate(take * 4)
        indices = dev.allocate(take * 8)
        args = data, result, indices, width, keep, {"i": 1, "f": 2}.get(d.kind, 0), int(desc)
        dev.launch(_ORDER, "panel_rows", args, rows, 128)
        return result, indices
    parts = (width + 1023) // 1024
    if rows * parts >= 1 << 31:
        raise ValueError("Too many order tiles")
    keysize = 4 if b <= 4 else 8
    tag = "u" + str(keysize)
    src = dev.allocate(n * keysize)
    index = dev.allocate(n * 4)
    args = (
        data,
        src,
        index,
        I(n),
        width,
        b,
        {"i": 1, "f": 2}.get(d.kind, 0),
        U((1 << bits) - 1),
        int(desc),
    )
    dev.launch(_ORDER, "prepare_" + tag, args, (n + 255) // 256)
    del args
    out = dev.allocate(n * keysize)
    target = dev.allocate(n * 4)
    counts = dev.allocate(parts * rows * 16 * 4)
    for shift in range(0, bits, 4):
        dev.launch(_ORDER, "counts_" + tag, (src, counts, width, parts, shift), rows * parts)
        prefix_inplace(dev, counts, np.int32, rows, parts * 16)
        dev.launch(
            _ORDER,
            "scatter_" + tag,
            (src, index, out, target, counts, width, parts, shift),
            rows * parts,
        )
        src, out, index, target = out, src, target, index
    del out, target, counts
    if keys:
        result = src
    else:
        del src
        result = dev.allocate(take * b) if values else None
    indices = dev.allocate(take * 8) if ids else None
    dev.launch(
        _ORDER,
        "extract",
        (data, index, None if keys else result, indices, I(take), width, keep, b),
        (take + 255) // 256,
    )
    return result, indices


def top_prefix(dev, data, dtype, rows, width, keep, desc, sorted):
    """Select the same prefix without a full workspace for short requests."""
    d = np.dtype(dtype)
    b = d.itemsize
    kind = {"i": 1, "f": 2}.get(d.kind, 0)
    if not 0 <= keep <= width < (1 << 31) or rows < 0:
        raise ValueError("Incorrect selection shape")
    groups = (rows + 7) // 8
    if rows and 0 < keep <= 4 and b == 4:
        values = dev.allocate(rows * keep * 4)
        ids = dev.allocate(rows * keep * 8)
        dev.launch(
            _ORDER, "short_rows", (data, values, ids, I(rows), width, keep, kind, int(desc)), groups
        )
    else:
        values, ids = rank(dev, data, d, rows, width, keep, desc=desc)
    if rows and 1 < keep <= 32:
        args = values, ids, I(rows), keep, b, kind, int(desc), int(sorted)
        dev.launch(_ORDER, "ordered_ties", args, groups)
    return values, ids
