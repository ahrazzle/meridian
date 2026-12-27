// Shortest paths on a supplied sparse metric. No adjacency matrix is
// densified: one addressable heap holds at most one key per vertex.
#pragma once
#include "array.hpp"
namespace meridian::paths {
struct Graph {
    int n;
    I edges;
    const I *first,*to;
    const double* value;
    Graph(const Call& a,bool square):n(a[0].rows()-1),edges(a[1].count()),
        first(a[0].read<I>(I(n)+1)),to(a[1].read<I>(edges)),value(a[2].read<double>(edges)) {
        require(n>=0 && first[0]==0 && first[n]==edges);
        for(int i=0;i<n;i++) require(first[i]<=first[i+1]);
        if(square) for(I j=0;j<edges;j++) require(to[j]>=0 && to[j]<n && value[j]>=0);
    }
};

using Entry=std::pair<I,double>;

// Replay the portable argsort permutation, not only its sorted values.
// In particular, a band of equal weights which crosses the k-th position
// is NOT always resolved by column. The partition order and 15-element
// insertion base case are the Numba quicksort compatibility contract.
// Only the shorter subrange recurses, so stack use is logarithmic.
static void distance_order(Entry* a,I count) {
    while(count>15) {
        I last=count-1,mid=last/2;
        auto sort_pair=[a](I i,I j){if(a[j].second<a[i].second) std::swap(a[i],a[j]);};
        sort_pair(0,mid); sort_pair(mid,last); sort_pair(0,mid);
        std::swap(a[mid],a[last]);
        double pivot=a[last].second;
        I i=0,j=last-1;
        for(;;) {
            while(a[i].second<pivot) ++i;
            while(j>=0 && pivot<a[j].second) --j;
            if(i>=j) break;
            std::swap(a[i++],a[j--]);
        }
        std::swap(a[i],a[last]);
        if(i<last-i) {
            distance_order(a,i); a+=i+1; count=last-i;
        } else {
            distance_order(a+i+1,last-i); count=i;
        }
    }
    for(I i=1;i<count;i++) {
        Entry e=a[i]; I j=i;
        while(j && e.second<a[j-1].second) { a[j]=a[j-1]; --j; }
        a[j]=e;
    }
}

static void neighbors(const Call& a) {
    Graph g(a,false);
    int k=a[3].cols();
    bool exclude=a.n(0);
    auto out=a[3].dest<I>(g.n,k);
    auto dist=a[4].dest<double>(g.n,k);
    auto valid=a[5].dest<Byte>(g.n,k);
    // Keep the shortest edge to a repeated column, including zero.
    I degree=0;
    for(int i=0;i<g.n;i++) degree=max(degree,g.first[i+1]-g.first[i]);
    bool local=degree<=g.edges/a.threads;
    auto storage=scratch<Entry>(local?degree*a.threads:g.edges,1);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<g.n;i++) {
        auto begin=storage.get()+(local?degree*omp_get_thread_num():g.first[i]),end=begin;
        for(I j=g.first[i];j<g.first[i+1];j++) {
            if((exclude && g.to[j]==i) || !std::isfinite(g.value[j])) continue;
            *end++={g.to[j],max(0.,g.value[j])};
        }
        std::sort(begin,end);
        end=std::unique(begin,end,[](Entry u,Entry v){return u.first==v.first;});
        int count=int(min(I(k),I(end-begin)));
        distance_order(begin,end-begin);
        for(int t=0;t<k;t++) {
            I p=I(i)*k+t;
            Entry e=count?begin[min(t,count-1)]:Entry{};
            out[p]=e.first; dist[p]=e.second; valid[p]=t<count;
        }
    }
}

struct Heap {
    double* distance;
    int *heap,*index;
    I size=0;
    Heap(double* d,int* buffer,int n):distance(d),heap(buffer),index(buffer+n) {
        std::fill_n(index,n,-1);
        std::fill_n(distance,n,INFINITY);
    }
    void store(I at,int v) { heap[at]=v; index[v]=int(at); }
    void improve(int v,double cost) {
        if(cost>=distance[v]) return;
        distance[v]=cost;
        I p=index[v]<0 ? size++ : index[v];
        while(p) {
            I parent=(p-1)/2;
            if(distance[heap[parent]]<=cost) break;
            store(p,heap[parent]); p=parent;
        }
        store(p,v);
    }
    int pop() {
        int v=heap[0],last=heap[--size];
        index[v]=-1;
        if(size) {
            I p=0;
            while(p<size/2) {
                I child=2*p+1;
                if(child+1<size && distance[heap[child+1]]<distance[heap[child]]) ++child;
                if(distance[heap[child]]>=distance[last]) break;
                store(p,heap[child]); p=child;
            }
            store(p,last);
        }
        return v;
    }
    // Reusing a settled distance table relaxes exactly the part improved
    // by the new source. A fresh table gives ordinary Dijkstra distances.
    void add(const Graph& g,int source) {
        improve(source,0.);
        while(size) {
            int i=pop();
            for(I j=g.first[i];j<g.first[i+1];j++) improve(int(g.to[j]),distance[i]+g.value[j]);
        }
    }
};

static void shortest(const Call& a) {
    Graph g(a,true);
    int n=g.n,m=a[3].rows(),threads=min(a.threads,max(m,1));
    auto src=a[3].read<I>(m); auto out=a[4].dest<float>(m,n);
    for(int s=0;s<m;s++) require(src[s]>=0 && src[s]<n);
    auto minima=scratch<double>(threads,n);
    auto slots=scratch<int>(threads,I(n)*2);
    #pragma omp parallel for num_threads(threads) schedule(dynamic)
    for(int s=0;s<m;s++) {
        I base=I(omp_get_thread_num())*n;
        Heap h(minima.get()+base,slots.get()+2*base,n);
        h.add(g,int(src[s]));
        for(int i=0;i<n;i++) out[I(s)*n+i]=float(h.distance[i]);
    }
}

static void choose(const Call& a) {
    Graph g(a,true);
    int n=g.n,m=a[6].rows(),groups=a.n(0),next=0,draw=0;
    double exponent=2*a.d(1),zero=a.d(2),mass_floor=a.d(3);
    auto label=a[3].read<I>(n),order=a[4].read<I>(n);
    auto uniform=a[5].read<double>(m);
    auto result=a[6].write<I>(m);
    require(m<=n && groups<=n);
    for(int i=0;i<n;i++) require(label[i]>=0 && label[i]<groups && order[i]>=0 && order[i]<n);
    vector<Byte> covered(groups),used(n);
    auto dist=scratch<double>(n,1); auto slots=scratch<int>(n,2);
    Heap h(dist.get(),slots.get(),n);
    auto record=[&](int v) {
        used[v]=true; result[next++]=v;
        h.add(g,v);
    };
    for(int i=0;i<n && next<m;i++) {
        int v=int(order[i]),c=int(label[v]);
        if(!covered[c]) { covered[c]=true; record(v); }
    }
    // Same component representatives, distance powers, input order and
    // uniforms as the portable density-tempered seeding rule.
    while(next<m) {
        double scale=0,total=0;
        for(int i=0;i<n;i++) if(!used[i] && std::isfinite(dist[i])) scale=max(scale,dist[i]);
        auto eligible=[&](int i){return !used[i] && std::isfinite(dist[i]) && dist[i]>0;};
        auto weight=[&](int i){return std::pow(dist[i]/scale,exponent);};
        if(scale>zero) for(int i=0;i<n;i++) if(eligible(i)) total+=weight(i);
        int chosen=-1;
        if(total>mass_floor) {
            double acc=0,goal=uniform[draw++]*total;
            for(int i=0;i<n;i++) if(eligible(i)) {
                acc+=weight(i);
                if(acc>=goal) { chosen=i; break; }
            }
            if(chosen<0) for(int i=n-1;i>=0;i--) if(!used[i]) { chosen=i; break; }
        } else {
            for(int i=0;i<n;i++) if(!used[order[i]]) { chosen=int(order[i]); break; }
        }
        require(chosen>=0);
        record(chosen);
    }
}

static bool execute(Name name,const Call& a) {
    if(name=="sparse_neighbors") neighbors(a);
    else if(name=="graph_landmarks") choose(a);
    else if(name=="source_distances") shortest(a);
    else return false;
    return true;
}
} // namespace meridian::paths
