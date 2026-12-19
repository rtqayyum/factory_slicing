// Nonpreemptive shared FIFO, millisecond clock. Dynamic decisions see past reservations only.
#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

using Event = std::tuple<double, int, int, int>;
enum Type { received, trigger, arrival, ready };
constexpr int poll = -1;
struct Part {
    int mask = 0, known = 0, sum = 0, received_first = 0, sent = 0, admitted = 0;
    double timer = 0;
    bool triggered = false;
};
extern "C" int simulate(int n, int cutoff, double deadline, double capacity, double switch_ms,
                         int poll_bytes, double delay, bool unconditional, bool dynamic,
                         const double* arrivals, const int* scores, const double* runtime,
                         const unsigned char* success, const int* low_mask, const double* low_timer,
                         const int* high_mask, const double* high_timer, unsigned char* action,
                         double* latency, int* bytes, double* backlog, unsigned char* chose_high) {
    const double service = 53.0 * 8.0 / (1000.0 * capacity);
    const double poll_service = poll_bytes * 8.0 / (1000.0 * capacity);
    std::vector<Part> parts(n);
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> events;
    for (int i=0; i<n; ++i) events.emplace(arrivals[i],arrival,i,poll);
    auto start_cameras = [&](int i, int mask, double t) {
        for (int v=0; v<5; ++v)
            if (mask & (1<<v)) events.emplace(t+runtime[5*i+v],ready,i,v);
    };
    auto gate = [&](Part& p, int i, double t) {
        if (p.triggered) return;
        p.triggered=true;
        if (!unconditional && (p.sum>=cutoff || p.sum+255*(5-p.known)<cutoff)) return;
        events.emplace(t,ready,i,poll);
    };
    double finish=0;
    while (!events.empty()) {
        auto [t,type,i,v]=events.top();
        events.pop();
        auto& p=parts[i];
        double due=arrivals[i]+deadline;
        if (type==arrival) {
            backlog[i]=std::max(0.0,finish-t);
            chose_high[i]=dynamic && backlog[i]>=switch_ms;
            p.mask=chose_high[i]?high_mask[i]:low_mask[i];
            p.timer=chose_high[i]?high_timer[i]:low_timer[i];
            start_cameras(i,p.mask,t);
            if (p.mask!=31) events.emplace(t+(p.timer<0?.75:p.timer)*deadline,trigger,i,poll);
        } else if (type==trigger) {
            gate(p,i,t);
        } else if (type==received) {
            if (t>due+1e-10) return 1;
            ++p.known;
            p.sum+=scores[5*i+v];
            if (!action[i]) {
                if (p.sum>=cutoff) action[i]=2;
                else if (p.sum+255*(5-p.known)<cutoff) action[i]=1;
                if (action[i]) latency[i]=t-arrivals[i];
            }
            if (p.mask & (1<<v)) {
                ++p.received_first;
                if (p.mask!=31 && p.timer<0 && p.received_first==__builtin_popcount(p.mask))
                    gate(p,i,t);
            }
        } else if (v==poll) {
            double end=std::max(t,finish)+poll_service;
            if (end+service+delay>due) continue;
            finish=end;
            ++p.admitted;
            start_cameras(i,31^p.mask,end);
        } else {
            double end=std::max(t,finish)+service;
            if (end+delay>due) continue;
            finish=end;
            ++p.sent;
            if (success[5*i+v]) events.emplace(end+delay,received,i,v);
        }
    }
    for (int i=0; i<n; ++i) {
        const auto& p=parts[i];
        if (!action[i]) latency[i]=deadline;
        bytes[i]=p.sent*53+p.admitted*poll_bytes;
        int full=0;
        for (int v=0; v<5; ++v) full+=scores[5*i+v];
        if ((action[i]==1 && full>=cutoff) || (action[i]==2 && full<cutoff)
                || p.sent>5 || p.admitted>1 || latency[i]>deadline+1e-8) return 2;
    }
    return 0;
}
