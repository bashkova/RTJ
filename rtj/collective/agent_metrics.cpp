// Stage 1 point estimates, accumulated without a T x N x N temporary.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
int root(const int* parent, int i) {
    while (parent[i] >= 0) i = parent[i];
    return i;
}

double rounded(double x) {
    // Match np.round(x, 12) for the geometry tests only.
    return std::nearbyint(x * 1e12) / 1e12;
}
}

extern "C" int score_tracks(int frames, int n, double diameter, double wall,
                            double wall_rounded, const double* xy,
                            const std::uint8_t* valid, const std::uint8_t* links,
                            const std::int8_t* spin, double* totals) {
    if (n < 1 || n > 64) return -1;
    const double cutoff = 1.10 * diameter + 1e-8;
    for (int t = 0; t < frames; ++t) {
        const auto start = static_cast<std::size_t>(t) * n;
        // A root holds minus the component size. Missing vertices stay isolated.
        int parent[64];
        std::fill_n(parent, n, -1);
        for (int i = 0; i < n; ++i) {
            const auto k = start + i;
            if (!valid[k]) continue;
            const double x = xy[2*k], y = xy[2*k+1];
            if (!std::isfinite(x) || !std::isfinite(y)) return -2;
            const double r = std::sqrt(x*x + y*y);
            ++totals[0];
            if (rounded(r) > wall_rounded) ++totals[1];
            // P7 uses the unrounded endpoint radius, unlike P3.
            if (t && r > wall && links[k] && valid[k-n]) {
                const double vx = (x - xy[2*(k-n)]) / 0.2;
                const double vy = (y - xy[2*(k-n)+1]) / 0.2;
                const int group = spin[i] > 0;
                totals[3+group] += (x*vy - y*vx) / r;
                ++totals[5+group];
            }
            for (int j = 0; j < i; ++j) {
                if (!valid[start+j]) continue;
                const double dx = x - xy[2*(start+j)], dy = y - xy[2*(start+j)+1];
                const double d2 = dx*dx + dy*dy;
                if (d2 > cutoff*cutoff || rounded(std::sqrt(d2)/diameter) >= 1.10)
                    continue;
                int a = root(parent, i), b = root(parent, j);
                if (a == b) continue;
                if (parent[a] > parent[b]) std::swap(a, b);
                parent[a] += parent[b];
                parent[b] = a;
            }
        }
        for (int i = 0; i < n; ++i)
            if (parent[i] <= -3) totals[2] -= parent[i];
    }
    return 0;
}
