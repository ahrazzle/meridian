// One-ended population correlation on CPU. A packet spans particles,
// not a partition of any one sum. Every particle visits its landmarks in
// the original order; every component visits its particles in row order.
#pragma once
#include "spatial.hpp"
#include "packet.hpp"
namespace meridian::contrast {
using spatial::Point;

struct Stats { double mass,dist,square,target,cross; };
struct Fit { float mean,slope; };
struct Model {
    int n,m,groups;
    const Point *y,*z;
    const float *spread,*q,*target,*p;
    const int *membership,*first,*cols;
    Point* output;
    double shift,r0,a0,scale;
    Model(const Call& a):n(a[0].rows()),m(a[1].rows()),groups(a.n(0)),
        y(spatial::points(a[0],n)),z(spatial::points(a[1],m)),
        spread(a[2].read<float>(m)),q(a[3].read<float>(m)),
        target(a[4].mat<float>(n,m)),p(a[5].read<float>(n)),
        membership(a[6].opt<int>(n)),first(a[7].opt<int>(I(groups)+1)),
        cols(a[8].opt<int>(a[8].count())),output(spatial::result(a[9],n)),
        shift(max(a.d(1),0.)),r0(std::sqrt(shift)),a0(std::sqrt(r0)),scale(-.5/max(n,1)) {
        require(groups>0 && (!membership || (first && (cols || !a[8].count()))));
        if(membership) {
            for(int c=0;c<groups;c++) require(0<=first[c] && first[c]<=first[c+1]);
            require(first[groups]<=a[8].count());
            for(int j=0;j<first[groups];j++) require(U(cols[j])<U(m));
            for(int i=0;i<n;i++) require(membership[i]<groups);
        }
    }
    int group(int i) const { return membership?membership[i]:0; }
};

constexpr int width=8; // independent double precision lanes in 64 bytes
struct Block { int group,offset,rows; };
struct Batches {
    vector<int> rows;
    vector<Block> tasks;
    explicit Batches(const Model& data):rows(data.n) {
        auto add=[this](int c,int start,int stop) {
            for(I i=start;i<stop;i+=width) tasks.push_back({c,int(i),min(width,stop-int(i))});
        };
        if(!data.membership) {
            std::iota(rows.begin(),rows.end(),0);
            add(0,0,data.n);
            return;
        }
        vector<int> ends(I(data.groups)+1);
        for(int i=0;i<data.n;i++) if(data.group(i)>=0) ++ends[data.group(i)+1];
        std::partial_sum(ends.begin(),ends.end(),ends.begin());
        for(int c=0;c<data.groups;c++) add(c,ends[c],ends[c+1]);
        for(int i=0;i<data.n;i++) if(data.group(i)>=0) rows[ends[data.group(i)]++]=i;
    }
};

template<bool derivative>
MERIDIAN_MULTIVERSION
static void solve(const Model& data,const Block& task,const int* rows,Stats* stats,const Fit* fit) {
    int c=task.group,stop=task.rows;
    alignas(64) float x[width],y[width],z[width],gx[width]{},gy[width]{},gz[width]{};
    alignas(64) double td[width]{},td2[width]{},tb[width]{},tdb[width]{};
    alignas(64) I index[width];
    double mean=fit[c].mean,slope=fit[c].slope,mass=0;
    for(int s=0;s<width;s++) {
        int i=rows[min(s,stop-1)];
        Point v=data.y[i]; x[s]=v.x; y[s]=v.y; z[s]=v.z; index[s]=I(i)*data.m;
    }
    int start=data.membership?data.first[c]:0;
    int end=data.membership?data.first[c+1]:data.m;
    for(int j=start;j<end;j++) {
        int l=data.membership?data.cols[j]:j;
        float q=data.q[l];
        if(q<=0) continue;
        Point v=data.z[l];
        float var=data.spread[l];
        if constexpr(!derivative) mass+=q;
        #pragma omp simd
        for(int s=0;s<width;s++) {
            float dx=x[s]-v.x,dy=y[s]-v.y,dz=z[s]-v.z;
            float b=data.target[index[s]+l];
            float sq=std::fma(dx,dx,var);
            sq=std::fma(dy,dy,sq);
            sq=std::fma(dz,dz,sq);
            double e=max(double(sq),0.);
            double d2=e+data.shift;
            if constexpr(derivative) d2=max(d2,1.e-12);
            double r=std::sqrt(d2),a=std::sqrt(r);
            double da=data.shift>0 ? e/((r+data.r0)*(a+data.a0)) : a;
            if constexpr(derivative) {
                double denom=max(a*r,1.e-12);
                float w=float((data.scale*q)*std::fma(-slope,da-mean,double(b))/denom);
                gx[s]=std::fma(w,dx,gx[s]);
                gy[s]=std::fma(w,dy,gy[s]);
                gz[s]=std::fma(w,dz,gz[s]);
            } else {
                double qd=q*da;
                td[s]+=qd;
                td2[s]=std::fma(qd,da,td2[s]);
                tb[s]+=q*b;
                tdb[s]=std::fma(qd,double(b),tdb[s]);
            }
        }
    }
    for(int s=0;s<stop;s++) {
        int i=rows[s];
        if constexpr(derivative) data.output[i]={gx[s],gy[s],gz[s]};
        else {
            double w=data.p[i];
            stats[i]={mass*w,td[s]*w,td2[s]*w,tb[s]*w,tdb[s]*w};
        }
    }
}


#if MERIDIAN_PACKET
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
// Each lane follows one particle through both passes, so the square
// roots, quotients and sums have exactly the scalar dependency order.
template<bool derivative>
__attribute__((noinline)) static void packet_solve(const Model& data,const Block& task,const int* rows,Stats* stats,const Fit* fit) {
    using F=__m256;
    using D=__m512d;
    int c=task.group,stop=task.rows;
    alignas(64) float x[width],y[width],z[width];
    alignas(64) I index[width];
    for(int s=0;s<width;s++) {
        int i=rows[min(s,stop-1)];
        Point v=data.y[i]; x[s]=v.x; y[s]=v.y; z[s]=v.z; index[s]=I(i)*data.m;
    }
    F px=_mm256_load_ps(x),py=_mm256_load_ps(y),pz=_mm256_load_ps(z);
    auto offset=_mm512_load_si512(index);
    D td{},td2{},tb{},tdb{};
    F gx{},gy{},gz{};
    D mean=_mm512_set1_pd(fit[c].mean),slope=_mm512_set1_pd(fit[c].slope);
    D shift=_mm512_set1_pd(data.shift),r0=_mm512_set1_pd(data.r0),a0=_mm512_set1_pd(data.a0);
    double mass=0;
    int start=data.membership?data.first[c]:0;
    int end=data.membership?data.first[c+1]:data.m;
    const D floor=_mm512_set1_pd(1.e-12);
    for(int j=start;j<end;j++) {
        int l=data.membership?data.cols[j]:j;
        float q=data.q[l];
        if(q<=0) continue;
        Point v=data.z[l];
        F dx=px-_mm256_set1_ps(v.x),dy=py-_mm256_set1_ps(v.y),dz=pz-_mm256_set1_ps(v.z);
        F b=_mm512_mask_i64gather_ps(F{},255,offset,data.target+l,4);
        F sq=_mm256_fmadd_ps(dx,dx,_mm256_set1_ps(data.spread[l]));
        sq=_mm256_fmadd_ps(dy,dy,sq);
        sq=_mm256_fmadd_ps(dz,dz,sq);
        D e=_mm512_cvtps_pd(_mm256_max_ps(sq,F{}));
        D d2=e+shift;
        if constexpr(derivative) d2=_mm512_max_pd(d2,floor);
        D r=_mm512_sqrt_pd(d2),a=_mm512_sqrt_pd(r);
        D da=data.shift>0 ? e/((r+r0)*(a+a0)) : a;
        if constexpr(derivative) {
            D denom=_mm512_max_pd(a*r,floor);
            D residual=_mm512_fnmadd_pd(slope,da-mean,_mm512_cvtps_pd(b));
            F w=_mm512_cvtpd_ps((_mm512_set1_pd(data.scale*q)*residual)/denom);
            gx=_mm256_fmadd_ps(w,dx,gx);
            gy=_mm256_fmadd_ps(w,dy,gy);
            gz=_mm256_fmadd_ps(w,dz,gz);
        } else {
            D qd=da*_mm512_set1_pd(q);
            mass+=q;
            td+=qd;
            td2=_mm512_fmadd_pd(qd,da,td2);
            tb+=_mm512_cvtps_pd(b*_mm256_set1_ps(q));
            tdb=_mm512_fmadd_pd(qd,_mm512_cvtps_pd(b),tdb);
        }
    }
    for(int s=0;s<stop;s++) {
        int i=rows[s];
        if constexpr(derivative) data.output[i]={gx[s],gy[s],gz[s]};
        else {
            double w=data.p[i];
            stats[i]={mass*w,td[s]*w,td2[s]*w,tb[s]*w,tdb[s]*w};
        }
    }
}
#pragma GCC pop_options
#endif

static void population(const Call& a) {
    auto count_values=solve<false>;
    auto gradients=solve<true>;
#if MERIDIAN_PACKET
    if(__builtin_cpu_supports("x86-64-v4")) {
        count_values=packet_solve<false>;
        gradients=packet_solve<true>;
    }
#endif
    Model data(a);
    Batches batches(data);
    auto row=scratch<Stats>(data.n,1);
    vector<Stats> sums(data.groups);
    vector<Fit> fits(data.groups);
    int count=num(batches.tasks.size());
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int k=0;k<count;k++) {
        auto t=batches.tasks[k];
        count_values(data,t,batches.rows.data()+t.offset,row.get(),fits.data());
    }
    for(int i=0;i<data.n;i++) {
        int c=data.group(i);
        if(c<0) { data.output[i]={}; continue; }
        Stats s=row[i]; auto& acc=sums[c];
        acc.mass+=s.mass; acc.dist+=s.dist; acc.square+=s.square;
        acc.target+=s.target; acc.cross+=s.cross;
    }
    for(int c=0;c<data.groups;c++) {
        auto s=sums[c];
        if(s.mass<=0) continue;
        double x=s.dist/s.mass,x2=s.square/s.mass,y=s.target/s.mass,xy=s.cross/s.mass;
        double var=max(std::fma(-x,x,x2),0.);
        fits[c].mean=float(x);
        if(var>1.e-10*max(x2,1.e-24)) fits[c].slope=float(std::fma(-x,y,xy)/var);
    }
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int k=0;k<count;k++) {
        auto t=batches.tasks[k];
        gradients(data,t,batches.rows.data()+t.offset,row.get(),fits.data());
    }
}

// Balanced landmarks are individual particles, not population centroids.
static void balanced(const Call& a) {
    int n=a[0].rows(),m=a[1].rows();
    auto y=spatial::points(a[0],n),z=spatial::points(a[1],m);
    auto b=a[2].mat<float>(n,m),w=a[3].opt<float>(n);
    auto grad=spatial::result(a[4],n);
    require(n>0 && m>0);
    double inv=1./double(I(n)*m);
    auto rows=scratch<Stats>(n,1);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        double s=0,second=0,cross=0;
        for(int j=0;j<m;j++) {
            Point u=y[i]-z[j];
            double r2=1.e-6+sq(u.x)+sq(u.y)+sq(u.z);
            double v=std::sqrt(std::sqrt(r2)+1.e-2);
            s+=v; second=std::fma(v,v,second);
            cross=std::fma(v,double(b[I(i)*m+j]),cross);
        }
        double weight=w?w[i]:1;
        rows[i]={0,s*weight,second*weight,0,cross*weight};
    }
    double s=0,second=0,cross=0;
    for(int i=0;i<n;i++) { s+=rows[i].dist; second+=rows[i].square; cross+=rows[i].cross; }
    double mean=s*inv;
    double scale=1./std::sqrt(max(std::fma(-mean,mean,second*inv),1.e-12));
    float slope=float(cross*inv*scale*scale);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        Point g{};
        for(int j=0;j<m;j++) {
            Point u=y[i]-z[j];
            float r2=std::fma(u.z,u.z,std::fma(u.y,u.y,std::fma(u.x,u.x,1.e-6f)));
            float r=std::sqrt(r2),val=float(std::sqrt(double(r)+1.e-2));
            float target=b[I(i)*m+j];
            float h=-std::fma(-slope,val-float(mean),target)*float(inv)/(2.f*val*(r+1.e-2f));
            g.x=std::fma(h,u.x,g.x); g.y=std::fma(h,u.y,g.y); g.z=std::fma(h,u.z,g.z);
        }
        grad[i]=g;
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="population3") population(a);
    else if(name=="balanced3") balanced(a);
    else return false;
    return true;
}
} // namespace meridian::contrast
