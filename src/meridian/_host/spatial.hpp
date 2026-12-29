// Host arithmetic for spatial maps. Each particle owns its force; patch
// scatters visit all particles in the same order as the array operations.
#pragma once
#include "array.hpp"

namespace meridian::spatial {
struct Point { float x, y, z; };
static_assert(sizeof(Point)==3*sizeof(float));
inline Point operator-(Point a,Point b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline Point operator*(float w,Point p) { return {w*p.x,w*p.y,w*p.z}; }
inline Point& operator+=(Point& p,Point b) { p.x+=b.x; p.y+=b.y; p.z+=b.z; return p; }
inline Point& operator-=(Point& p,Point b) { p.x-=b.x; p.y-=b.y; p.z-=b.z; return p; }
inline float norm2(Point p) { return p.x*p.x+p.y*p.y+p.z*p.z; }
inline const Point* points(const Buffer& b,int n) { return reinterpret_cast<const Point*>(b.mat<float>(n,3)); }
inline Point* result(const Buffer& b,int n) { return reinterpret_cast<Point*>(b.dest<float>(n,3)); }

template<bool correct>
static void attract(const Call& a) {
    int n=a[0].rows(),edges=a[2].rows();
    auto y=points(a[0],n);
    auto head=a[1].read<int>(I(n)+1),to=a[2].read<int>(edges);
    auto weight=a[3].read<float>(edges);
    auto grad=result(a[4],n);
    auto sub=correct?result(a[5],n):nullptr;
    float tail=a.f(0),scale=correct?a.f(1):1,rep=correct?a.f(2):0,h2=correct?a.f(3):0;
    require(head[0]==0 && head[n]==edges);
    for(int i=0;i<n;i++) require(head[i]<=head[i+1]);
    for(int j=0;j<edges;j++) require(to[j]>=0 && to[j]<n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        Point pos=y[i],pull{},short_range{};
        for(int j=head[i];j<head[i+1];j++) {
            Point d=pos-y[to[j]];
            float r2=norm2(d);
            // Keep the two original rounded denominators: the correction
            // needs the squared radius itself; ordinary attraction does not.
            float inv=correct ? 1.f/(1.f+r2) : 1.f/(1.f+d.x*d.x+d.y*d.y+d.z*d.z);
            pull+=weight[j]*(inv+tail*std::sqrt(inv))*d;
            if constexpr(correct) {
                float soft=1.f/(1.f+h2+r2);
                short_range+=(inv*inv-soft*soft)*d;
            }
        }
        grad[i]=scale*pull;
        if constexpr(correct) sub[i]=rep*short_range;
    }
}

// The reference map and its adjoint use row-major particle/patch edges.
static void transfer(const Call& a,bool reduce) {
    int n=a[1].rows(),k=a[1].cols(),m=reduce?a[4].rows():a[0].rows();
    auto y=points(a[0],reduce?n:m);
    auto to=a[1].mat<I>(n,k);
    auto wt=a[2].mat<float>(n,k);
    auto out=result(a[3],reduce?m:n);
    for(I j=0;j<I(n)*k;j++) require(to[j]>=0 && to[j]<m);
    if(reduce) {
        auto mass=a[4].read<float>(m);
        std::fill_n(out,m,Point{});
        for(int i=0;i<n;i++) for(I j=I(i)*k;j<I(i+1)*k;j++) out[to[j]]+=wt[j]*y[i];
        for(int p=0;p<m;p++) {
            float w=max(mass[p],1.e-8f);
            out[p].x/=w; out[p].y/=w; out[p].z/=w;
        }
    } else {
        #pragma omp parallel for num_threads(a.threads) schedule(static)
        for(int i=0;i<n;i++) {
            Point value{};
            for(I j=I(i)*k;j<I(i+1)*k;j++) value+=wt[j]*y[to[j]];
            out[i]=value;
        }
    }
}

// Match the column-wise index_add order, including rounding after the
// centroid divide, before computing any distance to a live centroid.
static void moments(const Call& a) {
    int n=a[0].rows(),m=a[3].rows(),k=a[1].cols();
    auto y=points(a[0],n);
    auto to=a[1].mat<I>(n,k);
    auto wt=a[2].mat<float>(n,k),inv=a[3].read<float>(m);
    auto z=result(a[4],m);
    auto v=a[5].write<float>(m);
    float factor=a.f(0),offset=a.f(1);
    for(I p=0;p<I(n)*k;p++) require(to[p]>=0 && to[p]<m);
    std::fill_n(z,m,Point{}); std::fill_n(v,m,0.f);
    for(int l=0;l<k;l++) for(int i=0;i<n;i++) {
        I p=I(i)*k+l;
        z[to[p]]+=wt[p]*y[i];
    }
    for(int j=0;j<m;j++) z[j]=inv[j]*z[j];
    if(factor!=0.f) for(int l=0;l<k;l++) for(int i=0;i<n;i++) {
        I p=I(i)*k+l;
        v[to[p]]+=wt[p]*norm2(y[i]-z[to[p]]);
    }
    for(int j=0;j<m;j++) v[j]=max(v[j]*inv[j]*factor,0.f)+offset;
}

MERIDIAN_MULTIVERSION
static void update(float* y,float* v,float* gain,const float* grad,I n,float lr,float mom) {
    #pragma omp simd
    for(I j=0;j<n;j++) {
        float g=grad[j],vel=v[j],h=gain[j];
        h=g*vel<0.f?h+0.2f:max(h*0.8f,0.01f);
        vel=mom*vel-lr*h*g;
        gain[j]=h; v[j]=vel; y[j]+=vel;
    }
}

static void momentum(const Call& a) {
    I count=a[0].count();
    auto y=a[0].write<float>(count),v=a[1].write<float>(count),gain=a[2].write<float>(count);
    auto grad=a[3].read<float>(count);
    float lr=a.f(0),mom=a.f(1);
    int blocks=parts(num(a[0].axis(0)));
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int p=0;p<blocks;p++) {
        I start=p*count/blocks,stop=(p+1)*count/blocks;
        update(y+start,v+start,gain+start,grad+start,stop-start,lr,mom);
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="pull3") attract<false>(a);
    else if(name=="pull_and_correct3") attract<true>(a);
    else if(name=="push_to_patch3") transfer(a,true);
    else if(name=="pull_from_patch3") transfer(a,false);
    else if(name=="patch_moments3") moments(a);
    else if(name=="momentum") momentum(a);
    else return false;
    return true;
}
} // namespace meridian::spatial
