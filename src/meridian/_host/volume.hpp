// Particle-mesh arithmetic for a trilinear assignment on an open grid.
#pragma once
#include "spatial.hpp"

namespace meridian::volume {
using spatial::Point;

struct Cell {
    I base;
    float x,y,z,decay;
    bool inside;
    Cell(Point pos,Point origin,float inv,int g) {
        Point p=inv*(pos-origin);
        float top=float(g-1.0001);
        auto clip=[top](float v){return max(0.f,min(v,top));};
        Point u={clip(p.x),clip(p.y),clip(p.z)};
        inside=p.x>=0 && p.x<=top && p.y>=0 && p.y<=top && p.z>=0 && p.z<=top;
        I i=I(u.x),j=I(u.y),k=I(u.z);
        base=(i*g+j)*g+k;
        x=u.x-float(i); y=u.y-float(j); z=u.z-float(k);
        float att=1.f/(1.f+norm2(p-u)/(inv*inv));
        decay=att*std::sqrt(att);
    }
    // Each axis has two possible separations from a second copy of
    // the same trilinear cloud: zero, or one cell with probability p.
    double diagonal(double h2) const {
        double a=2.*x*(1.-x),b=2.*y*(1.-y),c=2.*z*(1.-z);
        double u=1.-a,v=1.-b,w=1.-c;
        double q0=u*v*w,q1=a*v*w+u*b*w+u*v*c,q2=a*b*w+a*v*c+u*b*c,q3=a*b*c;
        return q0+q1/(1.+h2)+q2/(1.+2.*h2)+q3/(1.+3.*h2);
    }
    void deposit(float* grid,int g,float m) const {
        I step=I(g)*g;
        float a=m*(1-x),b=m*x;
        float uv=a*(1-y),uy=a*y,xv=b*(1-y),xy=b*y;
        float* p=grid+base;
        p[0]+=uv*(1-z); p[1]+=uv*z;
        p[g]+=uy*(1-z); p[g+1]+=uy*z;
        p+=step;
        p[0]+=xv*(1-z); p[1]+=xv*z;
        p[g]+=xy*(1-z); p[g+1]+=xy*z;
    }
    float value(const float* grid,int g) const {
        const float* p=grid+base;
        const float* q=p+I(g)*g;
        float u=1-x,v=1-y,w=1-z;
        return u*v*w*p[0]+u*v*z*p[1]+u*y*w*p[g]+u*y*z*p[g+1]
             + x*v*w*q[0]+x*v*z*q[1]+x*y*w*q[g]+x*y*z*q[g+1];
    }
};

struct Domain {
    int n,g;
    I volume;
    const Point* y;
    Point origin;
    const float* mass;
    float inv;
    Domain(const Call& a): n(a[0].rows()), g(a.n(0)), volume(product(I(g)*g,g)),
        y(spatial::points(a[0],n)),mass(a[2].read<float>(n)),inv(a.f(1)) {
        auto o=a[1].read<float>(3);
        origin={o[0],o[1],o[2]};
        require(g>=2 && float(g-1.0001)<g-1);
    }
    Cell site(int i) const { return Cell(y[i],origin,inv,g); }
};

static void deposit(const Call& a) {
    Domain d(a);
    auto grid=a[3].write<float>(d.volume);
    bool crop=a.n(2);
    // The assignment is an ordered scatter. No atomics or worker-dependent
    // reductions: keep particle order for every one of the eight bins.
    for(int i=0;i<d.n;i++) {
        Cell c=d.site(i);
        if(!crop || c.inside) c.deposit(grid,d.g,d.mass[i]);
    }
}

static void diagonal(const Call& a) {
    Domain d(a);
    auto q=a[3].write<double>(d.n);
    auto size=a[4].write<I>(1);
    double h2=a.d(2);
    I count=0;
    for(int i=0;i<d.n;i++) {
        Cell c=d.site(i);
        if(c.inside) q[count++]=double(d.mass[i])*d.mass[i]*c.diagonal(h2);
    }
    *size=count;
}

static void gather(const Call& a) {
    Domain d(a);
    auto f=a[3].read<float>(product(3,d.volume));
    auto out=spatial::result(a[4],d.n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<d.n;i++) {
        Cell c=d.site(i);
        Point force={c.value(f,d.g),c.value(f+d.volume,d.g),c.value(f+2*d.volume,d.g)};
        out[i]=(c.decay*d.mass[i])*force;
    }
}

static void octant(const Call& a) {
    int g=a.n(0),width=num(I(g)+1);
    I slab=I(width)*width;
    auto potential=a[0].write<float>(product(width,slab));
    auto force=a[1].write<float>(product(g-1,slab));
    float h=a.f(1),h2=h*h;
    bool core=a.n(2);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<width;i++) {
        float x=float(i)*h;
        for(int j=0;j<width;j++) {
            float xy2=x*x+sq(float(j)*h);
            for(int k=0;k<width;k++) {
                I p=(I(i)*width+j)*width+k;
                float r2=xy2+sq(float(k)*h),v=1.f/(1.f+r2);
                potential[p]=v;
                if(i>0 && i<g) {
                    float dk=v*v;
                    if(core) { float u=1.f/(h2+r2); dk=std::sqrt(v)*u*std::sqrt(u); }
                    force[p-slab]=x*dk;
                }
            }
        }
    }
}

// A potential is even in all three directions; one force is odd in
// its leading axis and even in both remaining axes. Store one octant.
static void multiply(const Call& a) {
    int g=a.n(0),n=num(I(g)*2),axis=a.n(1),w=g+1;
    require(g>0 && axis<3);
    I count=product(product(I(n)*n,w),2);
    auto den=a[0].read<float>(count),pot=a[1].read<float>(product(I(w)*w,w));
    auto force=a[2].read<float>(product(I(w)*w,g-1));
    auto out=a[3].write<float>(count);
    auto energy=a[4].write<double>(n);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<n;i++) {
        int u=min(i,n-i);
        double total=0;
        for(int j=0;j<n;j++) {
            int v=min(j,n-j);
            I ij=I(u)*w+v,row=(I(i)*n+j)*w;
            for(int k=0;k<w;k++) {
                I pos=2*(row+k);
                float re=den[pos],im=den[pos+1];
                if(axis==0) {
                    float e=pot[ij*w+k]*(re*re+im*im);
                    total+=(k==0 || k==g) ? e : 2.*e;
                }
                int l=axis==0?u:axis==1?v:k;
                if(l==0 || l==g) {
                    out[pos]=out[pos+1]=0.f;
                    continue;
                }
                I cross=axis==0 ? I(v)*w+k : axis==1 ? I(u)*w+k : ij;
                float c=force[I(l-1)*w*w+cross];
                if((axis==0 && i>g) || (axis==1 && j>g)) c=-c;
                out[pos]=im*c; out[pos+1]=-re*c;
            }
        }
        if(axis==0) energy[i]=total;
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="deposit3") deposit(a);
    else if(name=="diagonal3") diagonal(a);
    else if(name=="gather3") gather(a);
    else if(name=="octant3") octant(a);
    else if(name=="field_spectrum3") multiply(a);
    else return false;
    return true;
}
} // namespace meridian::volume
