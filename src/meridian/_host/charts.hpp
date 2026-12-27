// Refinement of independent 3-D charts. Each chart has its own fitted
// bandwidth, exponent and step count. These are the same updates as the
// portable spatial kernel; the order of the two scatters is significant.
#pragma once
#include "spatial.hpp"

namespace meridian::charts {
using spatial::Point;

// Identical limiting exponents and zero-distance convention in _cpu.
inline float power(float r,float nu) {
    if(nu<=1.0001f) return 1.f;
    if(nu>=1.9999f) return r;
    return std::exp((nu-1)*std::log(max(r,1.e-12f)));
}

struct Rule {
    float floor,rate,delta,attenuation;
    int iterations;
    float tolerance,derivative,cap,field,ma,mb,va,vb;
    explicit Rule(const Call& a):floor(a.f(0)),rate(a.f(1)),delta(a.f(2)),attenuation(a.f(3)),
        iterations(a.n(4)),tolerance(a.f(5)),derivative(a.f(6)),cap(a.f(7)),
        field(a.f(8)),ma(a.f(9)),mb(float(1.-a.d(9))),va(a.f(10)),vb(float(1.-a.d(10))) {}
};

struct Chart {
    int n,k,steps;
    Point *y;
    const I *id;
    const float *weight;
    float mix;
    const Rule& rule;
    void solve(Point* tmp,float* work) const {
        if(steps<=0) return;
        Point *base=tmp,*pos=base+n,*m=pos+n,*pull=m+n,*rep=pull+n,*field=rep+n;
        float *tether=work,*var=tether+n;
        float fraction=float(k)/float(n),log_k=float(std::log(double(k)));
        float nu=1.f+mix,floor=rule.floor*(1-mix);
        float rate=rule.rate+rule.delta*mix,scale=1.f-rule.attenuation*mix;
        Point mean{};
        for(int i=0;i<n;i++) mean+=y[i];
        mean.x/=float(n); mean.y/=float(n); mean.z/=float(n);
        float radius=0;
        for(int i=0;i<n;i++) {
            base[i]=y[i]-mean; radius+=norm2(base[i]);
        }
        float width=float(std::log(max(radius/n*std::pow(double(fraction),2./3.),1.e-12)));
        float count=1;
        for(int t=0;t<rule.iterations;t++) {
            float inv=std::exp(-width),sum=0,grad=0;
            for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) {
                float r=norm2(base[i]-base[j])*inv;
                float q=1.f/(1.f+r*power(r,nu));
                sum+=q; grad+=q*(1.f-q);
            }
            count=max(sum/n,1.e-6f);
            float err=log_k-std::log(count);
            if(std::abs(err)<rule.tolerance) break;
            if(t+1<rule.iterations) {
                float slope=max(nu*(grad/n)/count,rule.derivative);
                width+=std::clamp(err/slope,-rule.cap,rule.cap);
            }
        }
        float h2=max(std::exp(width),1.e-12f),h=std::sqrt(h2),inv_h=1.f/h;
        for(int i=0;i<n;i++) {
            float sum=0;
            for(int j=0;j<k;j++) {
                float r=norm2(base[i]-base[id[I(i)*k+j]])/h2;
                sum+=1.f/(1.f+r*power(r,nu));
            }
            float excess=max(sum/k*(n-1)/count-1.f,0.f);
            tether[i]=floor+(1.f-floor)*(fraction/(excess*excess+fraction));
        }
        for(int i=0;i<n;i++) {
            base[i]=inv_h*base[i]; pos[i]=base[i];
            m[i]={}; var[i]=0;
        }
        float inv_count=1.f/count;
        for(int t=0;t<steps;t++) {
            std::fill_n(pull,n,Point{});
            for(int i=0;i<n;i++) for(int j=0;j<k;j++) {
                I e=I(i)*k+j,target=id[e];
                Point d=pos[i]-pos[target];
                float r=norm2(d),rp=power(r,nu);
                Point g=(scale*weight[e]*rp/(1.f+r*rp))*d;
                pull[i]+=g; pull[target]-=g;
            }
            float total=0;
            for(int i=0;i<n;i++) {
                Point f{},d{};
                for(int j=0;j<n;j++) {
                    Point a=pos[i]-pos[j],b=pos[i]-base[j];
                    float r=norm2(a);
                    if(j!=i) {
                        float rp=power(r,nu),q=1.f/(1.f+r*rp);
                        total+=q; f+=(rp*q*q)*a;
                    }
                    float w=rule.field/(1.f+r);
                    float u=rule.field/(1.f+b.x*b.x+b.y*b.y+b.z*b.z);
                    d+=w*a-u*b;
                }
                rep[i]=f; field[i]=d;
            }
            float norm=max(total/n,1.e-6f);
            float mult=(2.f-mix)/((1.f-mix)*norm+mix*count);
            float progress=float(t)/steps,lr=rate*(1.f-progress*progress);
            for(int i=0;i<n;i++) {
                Point g=pull[i]-mult*rep[i]-inv_count*field[i];
                g+=tether[i]*(pos[i]-base[i]);
                m[i]=rule.ma*m[i]; m[i]+=rule.mb*g;
                var[i]=rule.va*var[i]+rule.vb*norm2(g);
                pos[i]-=(lr/(std::sqrt(var[i])+1.e-6f))*m[i];
            }
        }
        for(int i=0;i<n;i++) { y[i]=h*pos[i]; y[i]+=mean; }
    }
};

static void refine(const Call& a) {
    int groups=a[0].rows(),n=a[0].cols(),k=num(a[1].axis(2));
    require(n>0 && k>0 && a[0].axis(2)==3 && k<=n);
    I rows=I(groups)*n,total=product(rows,k);
    auto y=reinterpret_cast<Point*>(a[0].write<float>(product(rows,3)));
    auto id=a[1].read<I>(total);
    auto weight=a[2].read<float>(total);
    auto steps=a[3].read<int>(groups); auto mix=a[4].read<float>(groups);
    for(I i=0;i<total;i++) require(id[i]>=0 && id[i]<n);
    Rule rule(a);
    auto temp=scratch<Point>(a.threads,I(n)*6);
    auto aux=scratch<float>(a.threads,I(n)*2);
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic)
    for(int g=0;g<groups;g++) {
        I base=I(g)*n,lane=I(omp_get_thread_num())*n;
        Chart chart{n,k,steps[g],y+base,id+base*k,weight+base*k,mix[g],rule};
        chart.solve(temp.get()+6*lane,aux.get()+2*lane);
    }
}
static bool execute(Name name,const Call& a) {
    if(name!="chart3") return false;
    refine(a);
    return true;
}
} // namespace meridian::charts
