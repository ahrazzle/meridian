// Whole-query reductions for shortlisted neighbors and all landmark pairs.
// Each worker owns an entire output row. The two distance formulas are
// distinct: the shortlist uses NumPy's contiguous sum; pair distances
// for the diagnostic are summed in increasing feature order.
#pragma once
#include "pairwise.hpp"

namespace meridian::locate {

inline double distance_sum(const float* x,const float* y,int d) {
    return contiguous_sum<double>(d,[&](int j){double t=double(x[j])-y[j];return t*t;});
}

static bool verify(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows(),lists=a[2].rows(),w=a[3].cols(),k=a[6].cols();
    require(k>0 && k<=INT32_MAX/2 && d>0 && w>0);
    auto x=a[0].mat<float>(n,d),q=a[1].mat<float>(m,d),c=a[2].mat<float>(lists,d);
    auto tab=a[3].mat<Code>(m,w);
    auto low=a[4].mat<float>(m,2*k);
    auto offer=a[5].mat<int>(m,2*k);
    auto ids=a[6].dest<I>(m,k);
    auto unsure=a[7].write<Byte>(m);
    double bound=a.d(0);
    require(n>0 && I(n)+m<=INT32_MAX);
    using Pair=std::pair<double,int>;
    const int count=2*k;
    auto work=scratch<Pair>(a.threads,count);
    int bad=0;
    #pragma omp parallel for num_threads(a.threads) schedule(static) reduction(|:bad)
    for(int i=0;i<m;i++) {
        auto key=work.get()+I(omp_get_thread_num())*count;
        auto query=q+I(i)*d;
        // The id offset prevents a query from excluding itself at search time.
        // Unfilled slots always sort at +inf. Ties among finite distances
        // use increasing id, just as sorting the ids first, stably, would.
        for(int j=0;j<count;j++) {
            I p=I(offer[I(i)*count+j])-m;
            double dist=INFINITY;
            if(p>=0) {
                if(p>=n) bad=1;
                else dist=distance_sum(query,x+p*d,d);
            }
            if(std::isnan(dist)){bad=1;dist=INFINITY;}
            key[j]={dist,std::isfinite(dist)?int(p):-1};
        }
        std::sort(key,key+count);
        for(int j=0;j<k;j++)ids[I(i)*k+j]=key[j].second;
        double b=0;
        for(int j=0;j<w;j++) {
            int t=tab[I(i)*w+j];
            if(t>=lists) {bad=1;continue;}
            b=max(b,distance_sum(query,c+I(t)*d,d));
        }
        double last=low[(I(i)+1)*count-1];
        unsure[i]=last<INFINITY && !(last-bound*max(last,4*b)>key[k-1].first);
    }
    return !bad;
}

static bool weights(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows(),k=a[2].cols();
    require(d>0 && k>0);
    auto y=a[0].mat<float>(n,d),p=a[1].mat<float>(m,d);
    auto ids=a[2].mat<I>(m,k);auto result=a[3].dest<float>(m,k);
    int bad=0;
    #pragma omp parallel for num_threads(a.threads) schedule(static) reduction(|:bad)
    for(int i=0;i<m;i++) {
        auto v=result+I(i)*k;
        for(int j=0;j<k;j++) {
            I row=ids[I(i)*k+j];
            if(row<0||row>=n){bad=1;v[j]=0;continue;}
            v[j]=contiguous_sum<float>(d,[&](int t){return sq(p[I(i)*d+t]-y[row*d+t]);});
            if(!std::isfinite(v[j])) bad=1;
        }
        float width=v[k-1];
        for(int at:{(k-1)>>1,(k-1)>>2}) {
            float r=float(double(k)/(at+1))*v[at];
            if(r>0)width=min(width,r);
        }
        if(width>0) {
            for(int j=0;j<k;j++)v[j]=max(1.f-v[j]/width,0.f);
            float sum=contiguous_sum<float>(k,[&](int j){return v[j];});
            if(sum>1.e-6f) {
                for(int j=0;j<k;j++)v[j]/=sum;
                continue;
            }
        }
        std::fill_n(v,k,1.f/k);
    }
    return !bad;
}

// The center index occupies a vector lane; the feature loop within a
// lane is not reordered. The tile never materializes pair differences.
MERIDIAN_MULTIVERSION static void gaps(const double* x,const double* centers,int d,int m,int k,double* result) {
    constexpr int lanes=4*64/int(sizeof(double));  // four register-width packets
    for(int i=0;i<m;i++) {
        for(I j=0;j<k;j+=lanes) {
            int count=int(min(I(lanes),k-j));
            double sums[lanes]{};
            for(int t=0;t<d;t++) {
                auto z=centers+I(t)*k+j;
                double f=x[I(i)*d+t];
                #pragma omp simd
                for(int l=0;l<count;l++) {
                    double a=f-z[l];sums[l]+=a*a;
                }
            }
            #pragma omp simd
            for(int l=0;l<count;l++)result[I(i)*k+j+l]=std::sqrt(sums[l]);
        }
    }
}
static void pairs(const Call& a) {
    int m=a[0].rows(),d=a[0].cols(),k=a[1].cols();
    require(d>0 && k>0);
    auto x=a[0].mat<double>(m,d),t=a[1].mat<double>(d,k);
    auto out=a[2].dest<double>(m,k);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(I i=0;i<m;i+=16)gaps(x+i*d,t,d,int(min(I(m)-i,I(16))),k,out+i*k);
}

static void ratios(const Call& a) {
    int m=a[0].rows(),k=a[0].cols();
    auto x=a[0].dest<double>(m,k),y=a[1].dest<double>(m,k),reverse=a[2].dest<double>(m,k);
    double sx=a.d(0),sy=a.d(1),eps=a.d(2);
    #pragma omp parallel for simd num_threads(a.threads) schedule(static)
    for(I i=0;i<I(m)*k;i++) {
        double f=x[i]/sx,g=y[i]/sy;
        double p=1./(1.+f*f),q=1./(1.+g*g);
        x[i]=p;
        y[i]=(p+eps)/(q+eps);
        reverse[i]=((1.-p)+eps)/((1.-q)+eps);
    }
}
MERIDIAN_MULTIVERSION static double divergence(const double* p,const double* u,const double* v,const double* mass,int k) {
    double sum=0;
    for(int j=0;j<k;j++) {
        double loss=p[j]*u[j]+(1.-p[j])*v[j];
        sum=std::fma(loss,mass[j],sum);
    }
    return sum;
}
static void diagnostic(const Call& a) {
    int m=a[0].rows(),k=a[0].cols();
    auto x=a[0].mat<double>(m,k),y=a[1].mat<double>(m,k),z=a[2].mat<double>(m,k);
    require(k>0 && a[3].count()==k);
    auto mass=a[3].read<double>(k);auto out=a[4].write<double>(m);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        I first=I(i)*k;
        out[i]=divergence(x+first,y+first,z+first,mass,k);
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="verify_offers")return verify(a);
    if(name=="chart_weights")return weights(a);
    if(name=="pair_distances")pairs(a);
    else if(name=="ratios")ratios(a);
    else if(name=="diagnostic")diagnostic(a);
    else return false;
    return true;
}
} // namespace meridian::locate
