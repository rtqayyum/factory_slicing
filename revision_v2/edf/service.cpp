#include <algorithm>
#include <queue>
#include <tuple>
#include <vector>
struct Report { double ready; int part; int view; };

// All five cameras start on arrival. A transmitted report is nonpreemptible.
extern "C" void dispatch(int n, int cut, double deadline, bool edf, const double* arrival,
    const int* scores, const double* runtime, const double* uniform, unsigned char* state,
    double* action_time, int* bytes) {
    const double service = 53.0 * 8.0 / 2000.0;
    const double path = 1.0;
    std::vector<Report> jobs;
    jobs.reserve(5*n);
    std::vector<int> sums(n,0), received(n,0);
    for(int i=0;i<n;++i) for(int v=0;v<5;++v) jobs.push_back({arrival[i]+runtime[5*i+v],i,v});
    std::sort(jobs.begin(),jobs.end(),[](const Report& a,const Report& b) {
        return std::tie(a.ready,a.part,a.view)<std::tie(b.ready,b.part,b.view);
    });
    // The second key is the rank in the FIFO offer order, including simultaneous ties.
    using Key=std::pair<double,int>;
    std::priority_queue<Key,std::vector<Key>,std::greater<Key>> pending;
    double t=0.0;
    int next=0;
    while(next<(int)jobs.size() || !pending.empty()) {
        if(pending.empty()) t=std::max(t,jobs[next].ready);
        while(next<(int)jobs.size() && jobs[next].ready<=t) {
            pending.push({edf ? arrival[jobs[next].part]+deadline : jobs[next].ready,next});
            ++next;
        }
        const Report j=jobs[pending.top().second];
        pending.pop();
        const int i=j.part;
        double finish=t+service;
        if(finish+path>arrival[i]+deadline) continue;
        t=finish;
        bytes[i]+=53;
        if(uniform[5*i+j.view]<0.02) continue;
        ++received[i];
        sums[i]+=scores[5*i+j.view];
        if(state[i]) continue;
        if(sums[i]>=cut) state[i]=2;
        else if(sums[i]+255*(5-received[i])<cut) state[i]=1;
        if(state[i]) action_time[i]=finish+path-arrival[i];
    }
}
