// Five-camera FIFO event replay. Times are in milliseconds.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

using Event = std::tuple<double,int,int,int>;
enum EventType {received, alarm, ready};
struct State {
    int known = 0, sum = 0, first_received = 0, requested = 0;
    int issued = 0, admitted = 0, sent = 0;
    bool triggered = false;
};

extern "C" int simulate(int n, int warm, double deadline, int poll_bytes, bool shared,
                        int threshold, const double *arr, const int *scores,
                        const double *runtime, const unsigned char *success,
                        const unsigned char *defect, const int *mask, const double *timer,
                        long long *stats, unsigned char *cert, double *when, int *wire_bytes) {
    constexpr double service = 0.212;    // 53 B at 2 Mbit/s
    constexpr double fixed_delay = 1.0;
    constexpr int control = -1;
    std::vector<State> states(n);
    std::priority_queue<Event,std::vector<Event>,std::greater<Event>> events;
    auto first = [&](int i, int v){return (mask[i] >> v) & 1;};
    auto first_count = [&](int i){return __builtin_popcount((unsigned)mask[i]);};
    for (int i = 0; i < n; ++i) {
        for (int v = 0; v < 5; ++v) {
            if (first(i,v)) events.emplace(arr[i]+runtime[5*i+v],ready,i,v);
        }
        if (mask[i] != 31) {
            double offset = timer[i]<0 ? 0.75 : timer[i];
            events.emplace(arr[i]+deadline*offset,alarm,i,control);
        }
        states[i].requested = first_count(i);
    }
    auto start_remaining = [&](int i, double now) {
        for (int v=0;v<5;++v) {
            if (!first(i,v)) events.emplace(now+runtime[5*i+v],ready,i,v);
        }
    };
    auto gate = [&](int i, double now) {
        State &s = states[i];
        if (s.triggered) return;
        s.triggered = true;
        if (s.sum >= threshold || s.sum+255*(5-s.known) < threshold) return;
        s.issued = 1;
        s.requested += 5-first_count(i);
        if (shared) events.emplace(now,ready,i,control);
        else {
            s.admitted = 1;
            start_remaining(i,now);
        }
    };
    double link = 0.0;
    while (!events.empty()) {
        auto [now,kind,i,v]=events.top();
        events.pop();
        State &s = states[i];
        double due = arr[i] + deadline;
        if (kind == alarm) { gate(i,now); continue; }
        if (kind == received) {
            if (now<=due+1e-10) {
                s.known++;
                s.sum += scores[5*i+v];
                // Observe the first sufficient evidence without changing queue behavior.
                if (!cert[i]) {
                    if (s.sum >= threshold) cert[i] = 2;
                    else if (s.sum + 255*(5-s.known) < threshold) cert[i] = 1;
                    if (cert[i]) when[i] = now-arr[i];
                }
                if (first(i,v)) {
                    s.first_received++;
                    if (timer[i]<0 && s.first_received==first_count(i) && mask[i]!=31) gate(i,now);
                }
            }
            continue;
        }
        double start = std::max(now,link);
        if (v==control) {
            double end = start+poll_bytes*8.0/2000;
            if (end+service+fixed_delay>due) continue;
            link=end;
            s.admitted=1;
            start_remaining(i,end);
        } else {
            double end = start+service;
            if (end+fixed_delay>due) continue;
            link=end;
            s.sent++;
            if (success[5*i+v]) events.emplace(end+fixed_delay,received,i,v);
        }
    }
    for (int i=warm; i<n; ++i) {
        State &s = states[i];
        bool pass = s.sum+255*(5-s.known)<threshold;
        int full=0;
        for (int v=0;v<5;++v) full+=scores[5*i+v];
        if ((pass && full>=threshold) || s.sent>s.requested || s.admitted>s.issued) return 1;
        // An unresolved part issues a fail-closed command at its deadline.
        if (!cert[i]) when[i] = deadline;
        wire_bytes[i] = 53*s.sent + poll_bytes*s.admitted;
        if ((cert[i]==1) != pass || (cert[i]==2 && full<threshold) ||
            when[i]<0 || when[i]>deadline+1e-8) return 2;
        stats[0]+=!defect[i];
        stats[1]+=bool(defect[i]);
        stats[2]+=pass && !defect[i];
        stats[3]+=pass && defect[i];
        stats[4]+=s.requested;
        stats[5]+=s.issued;
        stats[6]+=s.admitted;
        stats[7]+=s.sent;
        stats[8]+=(full<threshold) && !defect[i];
        stats[9]+=(full<threshold) && defect[i];
    }
    return 0;
}
