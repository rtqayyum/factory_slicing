// One nonpreemptible FIFO. Time is in ms. A single optional multicast starts each part.
#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

using Event = std::tuple<double, int, int, int>;
enum Type { received, trigger, arrival, ready };
constexpr int selector = -2;
constexpr int poll = -1;

struct Part {
    int mask = 0, known = 0, sum = 0, first_received = 0, sent = 0, polls = 0;
    double timer = 0.0;
    bool triggered = false;
};

extern "C" int simulate_dispatch(int n, int cutoff, double deadline, double switch_ms,
    bool dynamic, bool multicast, int selector_bytes, double selector_path,
    const double* arrivals, const int* scores, const double* runtime, const unsigned char* success,
    const int* low_mask, const double* low_timer, const int* high_mask, const double* high_timer,
    unsigned char* state, double* latency, int* bytes, double* backlog, unsigned char* chose_high,
    unsigned char* start_count, unsigned char* poll_count) {
    const double response = 53.0*8/2000.0;
    const double follow_up = 32.0*8/2000.0;
    const double command = selector_bytes*8.0/2000.0;
    const double report_path = 1.0;
    std::vector<Part> parts(n);
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> events;
    for (int i=0;i<n;++i) events.emplace(arrivals[i],arrival,i,selector);
    auto start = [&](int i,int mask,double t) {
        for (int v=0;v<5;++v)
            if (mask & (1<<v)) events.emplace(t+runtime[5*i+v],ready,i,v);
    };
    auto activate_first = [&](int i,double t) {
        auto& p=parts[i];
        start(i,p.mask,t);
        if (p.mask!=31) {
            const double offset=p.timer<0 ? .75 : p.timer;
            events.emplace(std::max(t,arrivals[i]+offset*deadline),trigger,i,poll);
        }
    };
    auto try_poll = [&](int i,double t) {
        auto& p=parts[i];
        if (p.triggered) return;
        p.triggered=true;
        if (p.sum>=cutoff || p.sum+255*(5-p.known)<cutoff) return;
        events.emplace(t,ready,i,poll);
    };
    double finish=0.0;
    while (!events.empty()) {
        auto [t,type,i,v]=events.top();
        events.pop();
        auto& p=parts[i];
        const double due=arrivals[i]+deadline;
        if (type==arrival) {
            backlog[i]=std::max(0.0,finish-t);
            chose_high[i]=dynamic && backlog[i]>=switch_ms;
            p.mask=chose_high[i] ? high_mask[i] : low_mask[i];
            p.timer=chose_high[i] ? high_timer[i] : low_timer[i];
            if (multicast) events.emplace(t,ready,i,selector);
            else activate_first(i,t);
        } else if (type==trigger) {
            try_poll(i,t);
        } else if (type==received) {
            if(t>due+1e-10) return 1;
            ++p.known;
            p.sum+=scores[5*i+v];
            if (!state[i]) {
                if (p.sum>=cutoff) state[i]=2;
                else if (p.sum+255*(5-p.known)<cutoff) state[i]=1;
                if(state[i]) latency[i]=t-arrivals[i];
            }
            if (p.mask & (1<<v)) {
                ++p.first_received;
                if (p.mask!=31 && p.timer<0 && p.first_received==__builtin_popcount(p.mask))
                    try_poll(i,t);
            }
        } else if(v==selector) {
            const double f=std::max(t,finish)+command;
            const double at_camera=f+selector_path;
            if (at_camera+response+report_path>due) continue;
            finish=f;
            start_count[i]=1;
            activate_first(i,at_camera);
        } else if(v==poll) {
            const double f=std::max(t,finish)+follow_up;
            if (f+response+report_path>due) continue;
            finish=f;
            ++p.polls;
            start(i,31^p.mask,f);
        } else {
            const double f=std::max(t,finish)+response;
            if(f+report_path>due) continue;
            finish=f;
            ++p.sent;
            if(success[5*i+v]) events.emplace(f+report_path,received,i,v);
        }
    }
    for(int i=0;i<n;++i) {
        const auto& p=parts[i];
        if(!state[i]) latency[i]=deadline;
        poll_count[i]=p.polls;
        bytes[i]=53*p.sent+32*p.polls+selector_bytes*start_count[i];
        int full=0;
        for (int v=0;v<5;++v) full+=scores[5*i+v];
        if ((state[i]==1 && full>=cutoff) || (state[i]==2 && full<cutoff) ||
            latency[i]>deadline+1e-8 || p.sent>5 || p.polls>1 ||
            (multicast && !start_count[i] && (p.polls||p.sent||state[i]))) return 2;
    }
    return 0;
}
