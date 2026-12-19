// Deadline-expiring inspection responses on one FIFO link. Times are milliseconds.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

using Event = std::tuple<double, int, int, int>;
enum Action { received, alarm, ready, arrival };
enum Policy { eager, staged, backlog };
struct Part {
    int mask = 0, known = 0, sum = 0, initial_received = 0, requested = 0;
    int polls = 0, admitted = 0, sent = 0;
    bool triggered = false;
};

extern "C" int replay(int count, double budget, double capacity_mbps, int poll_bytes,
                      int cutoff, int policy, const double* timestamps, const int* scores,
                      const double* cpu_ms, const uint8_t* received_mask, const int* initial,
                      const double* timer, int* result) {
    constexpr int control = -1;
    constexpr double path_ms = 1.0;
    constexpr int width = 7;
    const double report_time = 53.0 * 8.0 / (capacity_mbps * 1000);
    const double poll_time = poll_bytes * 8.0 / (capacity_mbps * 1000);
    std::vector<Part> part(count);
    std::priority_queue<Event, std::vector<Event>, std::greater<Event>> events;
    for (int i = 0; i < count; ++i) events.emplace(timestamps[i], arrival, i, control);
    double link_free = 0.0;

    auto request_wave = [&](int i, int mask, double start) {
        for (int v = 0; v < 5; ++v)
            if ((mask >> v) & 1) events.emplace(start + cpu_ms[5*i+v], ready, i, v);
    };
    auto fallback = [&](int i, double now) {
        Part& p = part[i];
        if (p.triggered) return;
        p.triggered = true;
        if (p.sum >= cutoff || p.sum + 255*(5-p.known) < cutoff) return;
        p.polls = 1;
        p.requested = 5;
        events.emplace(now, ready, i, control);
    };
    while (!events.empty()) {
        const auto [now, action, i, v] = events.top();
        events.pop();
        Part& p = part[i];
        const double due = timestamps[i] + budget;
        if (action == arrival) {
            p.mask = initial[i];
            if (policy == eager || (policy == backlog && link_free - now <= budget / 4))
                p.mask = 31;
            p.requested = __builtin_popcount(static_cast<unsigned>(p.mask));
            request_wave(i, p.mask, now);
            if (p.mask != 31) {
                const double fraction = timer[i] < 0 ? .75 : timer[i];
                events.emplace(now + budget*fraction, alarm, i, control);
            }
        } else if (action == alarm) {
            fallback(i, now);
        } else if (action == received) {
            if (now > due + 1e-10) continue;
            p.known++;
            p.sum += scores[5*i+v];
            if ((p.mask >> v) & 1) {
                p.initial_received++;
                const int wanted = __builtin_popcount(static_cast<unsigned>(p.mask));
                if (p.initial_received == wanted && timer[i] < 0 && p.mask != 31)
                    fallback(i, now);
            }
        } else {
            double start = std::max(now, link_free);
            if (v == control) {
                const double end = start + poll_time;
                if (end + report_time + path_ms > due) continue;
                link_free = end;
                p.admitted = 1;
                request_wave(i, 31 ^ p.mask, end);
            } else {
                const double end = start + report_time;
                if (end + path_ms > due) continue;
                link_free = end;
                p.sent++;
                if (received_mask[5*i+v]) events.emplace(end+path_ms, received, i, v);
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        const Part& p = part[i];
        const bool pass = p.sum + 255*(5-p.known) < cutoff;
        int full = 0;
        for (int v = 0; v < 5; ++v) full += scores[5*i+v];
        if ((pass && full >= cutoff) || p.sent > p.requested || p.admitted > p.polls) return 1;
        const int fields[width] = {pass, full < cutoff, p.mask != 31, p.requested,
                                    p.polls, p.admitted, p.sent};
        std::copy(fields, fields+width, result+i*width);
    }
    return 0;
}
