// Stage 3 rigid discs. All inputs in cm, seconds and radians. No random draws.
// Pair projection order follows rtj7abc.mjs: ascending i, then j<i, then wall.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr int NMAX = 64;
constexpr int MAX_SWEEPS = 50000;
constexpr double D = 4.87, DT = .2, SUB = .02, TOL = 1e-8;
constexpr double CLOSE = 1.20 * D;
constexpr double SKIN = 1.0;  // broad-phase padding, in cm
using Mask = std::uint64_t;

inline Mask bit(int i) { return Mask(1) << i; }
inline double sq(double x) { return x * x; }
struct XY { double x, y; };
inline double dist2(XY a, XY b) { return sq(a.x - b.x) + sq(a.y - b.y); }
inline XY point(const double* p, int i) { return {p[2*i], p[2*i+1]}; }

struct Discs {
    int n;
    double radius;
    bool gate;
    int peak = 0;
    XY p[NMAX];
    XY anchor[NMAX];
    Mask near[NMAX];
    bool list_valid = false;

    Discs(int count, double r, bool gate_only)
        : n(count), radius(r), gate(gate_only) {}

    void reset(const double* initial) {
        for (int i=0; i<n; ++i) p[i] = point(initial, i);
        list_valid = false;
    }

    // Until either endpoint has moved SKIN/2, an omitted pair cannot collide.
    // Small groups are cheaper to scan directly. A violation of the displacement
    // bound switches immediately to all pairs for the rest of the sweep.
    void rebuild() {
        for (int i=0; i<n; ++i) {
            anchor[i] = p[i];
            Mask mask = 0;
            for (int j=0; j<i; ++j)
                if (dist2(p[i], p[j]) <= sq(D + SKIN)) mask |= bit(j);
            near[i] = mask;
        }
        list_valid = true;
    }

    inline void check(int i) {
        if (list_valid && dist2(p[i], anchor[i]) >= sq(.5 * SKIN))
            list_valid = false;
    }

    inline Mask candidates(int i) const {
        return list_valid ? near[i] : bit(i)-1;
    }

    int project() {
        Mask touched = ~Mask(0);
        for (int sweep=1; sweep<=MAX_SWEEPS; ++sweep) {
            if (!list_valid && n>8 && !gate) rebuild();
            Mask changed = 0;
            for (int i=0; i<n; ++i) {
                // A pair unchanged since its last check is still feasible.
                // Newly moved endpoints are eligible in this AND the next sweep.
                const Mask ibit = bit(i);
                bool active = (touched & ibit) != 0;
                Mask pending = gate ? 0 : candidates(i) & (active ? ~Mask(0) : touched);
                while (pending) {
                    const int j = __builtin_ctzll(pending);
                    pending &= pending-1;
                    const double dx = p[i].x-p[j].x, dy = p[i].y-p[j].y;
                    const double d2 = dx*dx + dy*dy;
                    if (d2 >= sq(D-TOL)) continue;
                    if (!(d2>0.)) return -2;
                    const double d = std::sqrt(d2), f = (D-d)/(2.*d);
                    p[i].x += f*dx; p[i].y += f*dy;
                    p[j].x -= f*dx; p[j].y -= f*dy;
                    changed |= ibit | bit(j);
                    touched |= ibit | bit(j);
                    const bool had_list = list_valid;
                    check(i); check(j);
                    if (!active || (had_list && !list_valid)) {
                        pending = candidates(i) & ~(bit(j+1)-1);
                        active = true;
                    }
                }
                if (!active) continue;
                const double r2 = sq(p[i].x)+sq(p[i].y);
                if (!std::isfinite(r2)) return -3;
                if (r2 > sq(radius+TOL)) {
                    const double f = radius/std::sqrt(r2);
                    p[i].x *= f; p[i].y *= f;
                    changed |= ibit;
                    touched |= ibit;
                    check(i);
                }
            }
            if (!changed) {
                peak = std::max(peak, sweep);
                return 0;
            }
            touched = changed;
        }
        return -1;
    }

    int advance(const XY* v) {
        for (int h=0; h<10; ++h) {
            for (int i=0; i<n; ++i) {
                p[i].x += SUB*v[i].x;
                p[i].y += SUB*v[i].y;
                check(i);
            }
            const int error = project();
            if (error) return error;
        }
        return 0;
    }

    // Read v from the previous realized step. Accumulate every neighbor's
    // contribution in proposed, leaving the closing speeds independent of order.
    void interaction(const XY* v, XY* proposed, const double* signs,
                     double a, double same, double diff) const {
        if (gate || (a==0. && same==0. && diff==0.)) return;
        for (int i=0; i<n; ++i) {
            for (int j=0; j<i; ++j) {
                const double dx=p[i].x-p[j].x, dy=p[i].y-p[j].y;
                const double d2=dx*dx+dy*dy;
                if (d2>=sq(CLOSE)) continue;
                const double approach=(v[j].x-v[i].x)*dx+(v[j].y-v[i].y)*dy;
                if (approach<=0.) continue;
                const double factor=approach*(1.20-std::sqrt(d2)/D)/d2;
                const double b=signs[i]==signs[j] ? same : diff;
                proposed[i].x += factor*(a*dx-b*signs[i]*dy);
                proposed[i].y += factor*(a*dy+b*signs[i]*dx);
                proposed[j].x -= factor*(a*dx-b*signs[j]*dy);
                proposed[j].y -= factor*(a*dy+b*signs[j]*dx);
            }
        }
    }
};
}  // namespace

extern "C" int projected_steps(int count, int n, double radius, const double* pos,
                                const double* velocity, double* output) {
    if (n<1 || n>NMAX) return -4;
    Discs d(n, radius, false);
    XY start[NMAX], v[NMAX];
    for (int b=0; b<count; ++b) {
        d.reset(pos);
        if (int err = d.project()) return err;
        for (int i=0; i<n; ++i) {
            start[i] = d.p[i];
            v[i] = point(velocity, i);
        }
        if (int err = d.advance(v)) return err;
        for (int i=0; i<n; ++i) {
            output[2*i] = (d.p[i].x-start[i].x)/DT;
            output[2*i+1] = (d.p[i].y-start[i].y)/DT;
        }
        pos += 2*n; velocity += 2*n; output += 2*n;
    }
    return d.peak;
}

extern "C" int rollout(int steps, int n, double radius, const double* initial,
                         const double* spin, const double* params, const double* phase,
                         const double* noise, double a, double same, double diff,
                         int gate, double* output) {
    if (n<1 || n>NMAX) return -4;
    Discs d(n, radius, gate!=0);
    XY v[NMAX] = {}, proposed[NMAX];
    double angle[NMAX], omega[NMAX];
    d.reset(initial);
    if (int err = d.project()) return err;
    for (int i=0; i<n; ++i) {
        output[2*i] = d.p[i].x;
        output[2*i+1] = d.p[i].y;
        angle[i] = phase[i];
        omega[i] = params[5*i+3];
    }
    for (int t=0; t<steps; ++t) {
        for (int i=0; i<n; ++i) {
            const double *q=params+5*i, *eps=noise+3*i;
            const double forward=q[1]+eps[0], lateral=spin[i]*(q[2]+eps[1]);
            const double c=std::cos(angle[i]), s=std::sin(angle[i]);
            proposed[i].x = q[0]*v[i].x + c*forward - s*lateral;
            proposed[i].y = q[0]*v[i].y + s*forward + c*lateral;
            omega[i] = q[3]+q[4]*(omega[i]-q[3])+eps[2];
            angle[i] += DT*omega[i];
            if (!std::isfinite(angle[i])) return -3;
        }
        d.interaction(v, proposed, spin, a, same, diff);
        if (int err = d.advance(proposed)) return err;
        for (int i=0; i<n; ++i) {
            v[i].x = (d.p[i].x-output[2*i])/DT;
            v[i].y = (d.p[i].y-output[2*i+1])/DT;
            output[2*n+2*i] = d.p[i].x;
            output[2*n+2*i+1] = d.p[i].y;
        }
        output += 2*n;
        noise += 3*n;
    }
    return d.peak;
}
