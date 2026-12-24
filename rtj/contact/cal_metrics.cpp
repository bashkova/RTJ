// Calibration statistics on the measured 0.2 s clock. One scan per rollout.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
struct Vertex {
    int parent = -1;  // A root holds minus the component size.
    bool wall = false;
    int front = 0;    // 1 same, 2 other, 3 mixed (not used for either ratio)
};

int root(const std::vector<Vertex>& graph, int i) {
    while (graph[i].parent >= 0) i = graph[i].parent;
    return i;
}

struct Robot {
    int run = 0;
    double run_speed = 0.;
    // Free wall steps, contacts ahead with same spin, then with other spin.
    int count[3] = {};
    double omega[3] = {};
};

enum Metric {
    STEPS, CONTACT, LONG, EPISODES, LONG_EPISODES, SPEED, OMEGA,
    POINTS, GROUPED, SAME_SUM, OTHER_SUM, SAME_COUNT, OTHER_COUNT
};
}

extern "C" int measure_contacts(int frames, int n, double diameter, double wall,
                                double dt, int wrap, const double* pos,
                                const double* angle, const std::uint8_t* valid,
                                const std::uint8_t* links, const std::int8_t* spin,
                                double* out) {
    std::vector<Robot> robots(n);
    std::vector<Vertex> graph(n);
    const double cutoff = 1.10 * diameter + 1e-8;
    for (int t = 0; t < frames; ++t) {
        const auto start = static_cast<std::size_t>(t) * n;
        std::fill(graph.begin(), graph.end(), Vertex{});
        for (int i = 0; i < n; ++i) {
            const auto k = start + i;
            if (!valid[k]) continue;
            const double x = pos[2*k], y = pos[2*k+1];
            if (!std::isfinite(x) || !std::isfinite(y)) return -1;
            ++out[POINTS];
            graph[i].wall = std::sqrt(x*x + y*y) > wall;
            for (int j = 0; j < i; ++j) {
                if (!valid[start+j]) continue;
                const double u = pos[2*(start+j)], v = pos[2*(start+j)+1];
                const double dx = x-u, dy = y-v;
                const double d2 = dx*dx + dy*dy;
                // Match round(distance / D, 12) < 1.10 in steps._front.
                if (d2 > cutoff*cutoff ||
                    std::nearbyint(std::sqrt(d2)/diameter * 1e12) >= 1.10e12)
                    continue;
                int a = root(graph, i), b = root(graph, j);
                if (a != b) {
                    if (graph[a].parent > graph[b].parent) std::swap(a, b);
                    graph[a].parent += graph[b].parent;
                    graph[b].parent = a;
                }
                if (graph[i].wall && graph[j].wall) {
                    const int type = spin[i] == spin[j] ? 1 : 2;
                    const double cross = x*v - y*u;
                    if (spin[i]*cross > 0) graph[i].front |= type;
                    if (spin[j]*cross < 0) graph[j].front |= type;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            const auto k = start + i;
            if (graph[i].parent <= -3) out[GROUPED] -= graph[i].parent;
            Robot& r = robots[i];
            if (!t || !links[k] || !valid[k] || !valid[k-n]) {
                r.run = 0;
                continue;
            }
            ++out[STEPS];
            const double delta = angle[k] - angle[k-n];
            if (!std::isfinite(delta)) return -2;
            const double omega = (wrap ? std::atan2(std::sin(delta), std::cos(delta))
                                       : delta) / dt;
            const bool contact = graph[i].parent != -1;
            const int type = graph[i].front;
            if (graph[i].wall && (!contact || type == 1 || type == 2)) {
                ++r.count[type];
                r.omega[type] += omega;
            }
            if (!contact) {
                r.run = 0;
                continue;
            }
            ++out[CONTACT];
            out[OMEGA] += spin[i] * omega;
            const double dx = pos[2*k] - pos[2*(k-n)];
            const double dy = pos[2*k+1] - pos[2*(k-n)+1];
            const double speed = std::sqrt(dx*dx + dy*dy) / dt;
            if (++r.run == 1) {
                ++out[EPISODES];
                r.run_speed = 0.;
            }
            // Count the first four speeds too when the fifth step qualifies.
            r.run_speed += speed;
            if (r.run == 5) {
                ++out[LONG_EPISODES];
                out[LONG] += 5;
                out[SPEED] += r.run_speed;
            } else if (r.run > 5) {
                ++out[LONG];
                out[SPEED] += speed;
            }
        }
    }
    for (const Robot& r : robots) {
        if (r.count[0] < 50) continue;
        const double reference = r.omega[0] / r.count[0];
        if (std::abs(reference) < .1) continue;
        out[SAME_SUM] += r.omega[1] / reference;
        out[OTHER_SUM] += r.omega[2] / reference;
        out[SAME_COUNT] += r.count[1];
        out[OTHER_COUNT] += r.count[2];
    }
    return 0;
}
