// The spatial map uses one probe set per query. Keep the probe order and
// the existing max-heap tie rule, also for the graph-descent refinement.
#pragma once
#include "packet.hpp"

namespace meridian::local {
template<class T> struct Heap {
    int length;
    I* id;
    T* score;
    void clear() {
        std::fill_n(id,length,I(0));
        std::fill_n(score,length,std::numeric_limits<T>::infinity());
    }
    void swap(int i,int j) {
        std::swap(id[i],id[j]); std::swap(score[i],score[j]);
    }
    void sift(int end) {
        for(int i=0;i<end/2;) {
            int j=2*i+1;
            if(j+1<end && score[j+1]>score[j]) ++j;
            if(score[i]>=score[j]) break;
            swap(i,j); i=j;
        }
    }
    void add(I j,T value) {
        if(value<score[0]) { id[0]=j; score[0]=value; sift(length); }
    }
    void order() { for(int j=length-1;j>0;j--) { swap(0,j); sift(j); } }
    void finish() {
        order();
        for(int j=0;j<length;j++) score[j]=std::sqrt(score[j]);
    }
};

// Fix the reduction tree independently of both scheduling and the
// compiler's preferred vector width. Each group is four cache lines,
// then a half-line remainder and finally the scalar suffix. Both paths
// put a partial sum in lane zero before consuming the next group.
template<typename T,class Pair>
inline __attribute__((always_inline)) T product_sum(int d,Pair pair) {
    constexpr int line=64/sizeof(T),half=line/2,span=4*line;
    T sum=0;
    int j=0;
    if(d>=span) {
        alignas(64) T acc[span]{};
        for(;j<=d-span;j+=span) {
            #pragma omp simd
            for(int l=0;l<span;l++) {
                auto ab=pair(j+l);
                acc[l]=std::fma(ab.first,ab.second,acc[l]);
            }
        }
        for(int l=0;l<line;l++) acc[l]=((acc[l]+acc[l+line])+acc[l+2*line])+acc[l+3*line];
        for(int k=half;k;k/=2) for(int l=0;l<k;l++) acc[l]+=acc[l+k];
        sum=acc[0];
    }
    if(j<=d-half) {
        alignas(32) T acc[half]={sum};
        for(;j<=d-half;j+=half) {
            #pragma omp simd
            for(int l=0;l<half;l++) {
                auto ab=pair(j+l);
                acc[l]=std::fma(ab.first,ab.second,acc[l]);
            }
        }
        for(int k=half/2;k;k/=2) for(int l=0;l<k;l++) acc[l]+=acc[l+k];
        sum=acc[0];
    }
    for(;j<d;j++) {
        auto ab=pair(j);
        sum=std::fma(ab.first,ab.second,sum);
    }
    return sum;
}

template<typename T=float>
inline __attribute__((always_inline)) T distance(const float* x,const float* y,int d) {
    return product_sum<T>(d,[=](int i) {
        T v=T(x[i])-T(y[i]);
        return std::pair{v,v};
    });
}

struct Lists {
    int n,d,m,k,p;
    const float *rows,*queries;
    const I *order,*offset,*probe;
    bool self;
    double threshold;
    I* ids;
    float* dist;
    Lists(const Call& a):n(a[0].rows()),d(a[0].cols()),m(a[3].rows()),k(a[5].cols()),p(a[4].cols()),
        rows(a[0].mat<float>(n,d)),queries(a[3].mat<float>(m,d)),order(a[1].read<I>(n)),
        offset(a[2].read<I>(a[2].rows())),probe(a[4].mat<I>(m,p)),self(a.n(0)),threshold(a.d(1)),
        ids(a[5].dest<I>(m,k)),dist(a[6].dest<float>(m,k)) {
        int b=a[2].rows()-1;
        require(d>0 && k>0 && p>0 && b>0 && k<=n-self && (!self || m==n));
        require(offset[0]==0 && offset[b]==n);
        for(int j=0;j<b;j++) require(offset[j]<=offset[j+1]);
        for(I i=0;i<I(m)*p;i++) require(probe[i]>=0 && probe[i]<b);
    }
};

MERIDIAN_MULTIVERSION
static void visit(const Lists& a,int i,double* far_scores) {
    int k=a.k,d=a.d;
    const float* q=a.queries+I(i)*d;
    Heap<float> best{k,a.ids+I(i)*k,a.dist+I(i)*k};
    auto cells=a.probe+I(i)*a.p;
    I available=0;
    for(int t=0;t<a.p;t++) available+=a.offset[cells[t]+1]-a.offset[cells[t]];
    bool all=available<k+int(a.self);
    double norm=0;
    if(!a.self) {
        norm=std::sqrt(product_sum<double>(d,[q](int j){return std::pair{double(q[j]),double(q[j])};}));
    }
    bool far=!a.self && norm>a.threshold;
    Heap<double> proj{k,best.id,far_scores};
    if(far) proj.clear(); else best.clear();
    for(int t=0;t<(all?1:a.p);t++) {
        I beg=all?0:a.offset[cells[t]],end=all?a.n:a.offset[cells[t]+1];
        if(!far) {
            for(I j=beg;j<end;j++) {
                if(a.self && a.order[j]==i) continue;
                best.add(a.order[j],distance(q,a.rows+j*d,d));
            }
        } else {
            // Drop the common query norm for distant inputs, where even
            // a double precision distance can make all rows look equal.
            for(I j=beg;j<end;j++) {
                auto x=a.rows+j*d;
                double sq=product_sum<double>(d,[x](int c){return std::pair{double(x[c]),double(x[c])};});
                double dot=product_sum<double>(d,[x,q](int c){return std::pair{double(x[c]),double(q[c])};});
                proj.add(j,(sq-2*dot)/norm);
            }
        }
    }
    if(!far) { best.finish(); return; }
    proj.order();
    for(int t=0;t<k;t++) {
        I pos=proj.id[t]; best.id[t]=a.order[pos];
        double s=distance<double>(q,a.rows+pos*d,d);
        best.score[t]=float(min(std::sqrt(s),double(std::numeric_limits<float>::max())));
    }
}

#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
using namespace packet;
// A lane owns one candidate. For vectors shorter than the four-line
// reduction in product_sum, each lane can hold all eight partial sums
// in registers. Keep the same three additions before the scalar suffix.
__attribute__((noinline)) static void visit_short(const Lists& a,int i,const float* packed,double* tmp) {
    int d=a.d;const float* x=a.queries+I(i)*d;
    if(!a.self) {
        double norm=std::sqrt(product_sum<double>(d,[x](int j){return std::pair{double(x[j]),double(x[j])};}));
        if(norm>a.threshold) { visit(a,i,tmp);return; }
    }
    Heap<float> best{a.k,a.ids+I(i)*a.k,a.dist+I(i)*a.k};
    best.clear();
    auto cells=a.probe+I(i)*a.p;
    I available=0;
    for(int j=0;j<a.p;j++)available+=a.offset[cells[j]+1]-a.offset[cells[j]];
    bool all=available<a.k+int(a.self);
    for(int t=0;t<(all?1:a.p);t++) {
        I start=all?0:a.offset[cells[t]],end=all?a.n:a.offset[cells[t]+1];
        for(I j=start-start%16;j<end;j+=16) {
            auto block=packed+j*d;
            V totals[8]{};
            int z=0;
            for(;z<=d-8;z+=8) {
                #pragma GCC unroll 8
                for(int l=0;l<8;l++) {
                    V v=val(x[z+l])-_mm512_loadu_ps(block+(z+l)*16);
                    totals[l]=_mm512_fmadd_ps(v,v,totals[l]);
                }
            }
            #pragma GCC unroll 3
            for(int h=4;h;h/=2)for(int l=0;l<h;l++)totals[l]+=totals[l+h];
            V scores=totals[0];
            for(;z<d;z++) {
                V v=val(x[z])-_mm512_loadu_ps(block+z*16);
                scores=_mm512_fmadd_ps(v,v,scores);
            }
            Mask active=prefix(end-j)&~prefix(max(I(0),start-j));
            unsigned keep=_mm512_mask_cmp_ps_mask(active,scores,val(best.score[0]),_CMP_LT_OQ);
            if(!keep)continue;
            alignas(64) float values[16];_mm512_store_ps(values,scores);
            while(keep) {
                int at=std::countr_zero(keep);keep&=keep-1;
                if(!a.self || a.order[j+at]!=i)best.add(a.order[j+at],values[at]);
            }
        }
    }
    best.finish();
}
#pragma GCC pop_options
#endif

static void scan(const Call& a) {
    Lists lists(a);
    auto far=scratch<double>(a.threads,lists.k);
#if MERIDIAN_PACKET
    int cells=a[2].rows()-1;
    // Pack only if the query panel covers at least one list sweep.
    if(lists.d<int(4*64/sizeof(float)) && I(lists.m)*lists.p>=cells && __builtin_cpu_supports("x86-64-v4")) {
        auto packed=scratch<float>(ceil_div(lists.n,16),16*lists.d);
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(I j=0;j<lists.n;j+=16) {
            int count=int(min(I(16),lists.n-j));
            auto out=packed.get()+j*lists.d;
            for(int d=0;d<lists.d;d++)for(int l=0;l<16;l++)
                out[16*d+l]=l<count?lists.rows[(j+l)*lists.d+d]:0;
        }
        #pragma omp parallel for num_threads(a.threads) schedule(dynamic)
        for(int i=0;i<lists.m;i++)visit_short(lists,i,packed.get(),far.get()+I(omp_get_thread_num())*lists.k);
        return;
    }
#endif
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic)
    for(int i=0;i<lists.m;i++) visit(lists,i,far.get()+I(omp_get_thread_num())*lists.k);
}

MERIDIAN_MULTIVERSION
static void descent(const float* x,int d,const I* graph,int i,int k,I* ids,float* dist,int* stamp) {
    auto q=x+I(i)*d;
    Heap<float> best{k,ids+I(i)*k,dist+I(i)*k};
    auto near=graph+I(i)*k;
    stamp[i]=i;
    for(int t=0;t<k;t++) {
        I j=near[k-1-t]; best.id[t]=j; stamp[j]=i;
        best.score[t]=distance(q,x+j*d,d);
    }
    for(int t=0;t<k;t++) {
        auto row=graph+near[t]*k;
        for(int j=0;j<k;j++) {
            I p=row[j];
            if(stamp[p]==i) continue;
            stamp[p]=i;
            best.add(p,distance(q,x+p*d,d));
        }
    }
    best.finish();
}
static void refine(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),k=a[1].cols();
    auto x=a[0].mat<float>(n,d);
    auto graph=a[1].mat<I>(n,k);
    auto ids=a[2].dest<I>(n,k); auto dist=a[3].dest<float>(n,k);
    require(k>0 && graph!=ids);
    for(I j=0;j<I(n)*k;j++) require(graph[j]>=0 && graph[j]<n);
    // Once a candidate has been scored, it cannot improve a later
    // heap: it either remains there, or was evicted by a closer point.
    // One timestamp per vertex per worker, bounded by one neighbor table.
    int workers=min(a.threads,k);
    auto seen=scratch<int>(workers,n);
    #pragma omp parallel num_threads(workers)
    {
        auto stamp=seen.get()+I(omp_get_thread_num())*n;
        std::fill_n(stamp,n,-1);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++) descent(x,d,graph,i,k,ids,dist,stamp);
    }
}

static void overlap(const Call& a) {
    int n=a[0].rows(),k=a[0].cols();
    auto id=a[0].mat<I>(n,k); auto w=a[1].mat<float>(n,k);
    auto near=a[2].mat<I>(n,k); auto valid=a[3].mat<Byte>(n,k);
    auto out=a[4].dest<float>(n,k);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        I p=I(i)*k;
        for(int b=0;b<k;b++) {
            I j=near[p+b];
            double sum=0;
            if(valid[p+b] && j>=0 && j<n) {
                I f=j*k;
                for(int t=0,u=0;t<k && u<k;) {
                    I x=id[p+t],y=id[f+u];
                    if(x>=n || y>=n) break;
                    if(x==y) { sum+=w[p+t]*w[f+u]; ++t; ++u; }
                    else if(x<y) ++t;
                    else ++u;
                }
            }
            out[p+b]=float(sum);
        }
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="list_heaps") scan(a);
    else if(name=="refine_heaps") refine(a);
    else if(name=="neighbor_overlap") overlap(a);
    else return false;
    return true;
}
} // namespace meridian::local
