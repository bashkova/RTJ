// Batch over independent initial conditions and random trials.
// All integration, including start projection, remains in the stage-2 kernel.
#include "../contact/physics.cpp"
#include <vector>

extern "C" int encounter_rollouts(int starts, int repeats, int steps, int n,
                                  double radius, double mu, const double* initial,
                                  const double* spin, const double* params,
                                  const double* phase, const double* noise,
                                  double* pos, double* angle) {
    // Negative mu is a sentinel for M0. M4(0) deliberately goes through
    // the M4 contact path so identity with M0 can be tested independently.
    const int model = mu < 0. ? M0 : M4;
    const double value = mu < 0. ? 0. : mu;
    const auto stride = static_cast<std::size_t>(n) * steps;
    std::vector<double> rate(stride);
    double stats[8];
    for (int e = 0; e < starts; ++e) {
        for (int k = 0; k < repeats; ++k) {
            const int result = contact_rollout(steps, n, radius, initial, spin,
                params, phase, noise, model, value, 1., pos, angle, rate.data(),
                stats, 0, nullptr);
            if (result < 0) return result;
            noise += 3 * stride;
            pos += 2 * (stride + n);
            angle += stride + n;
        }
        initial += 2 * n;
        spin += n;
        params += 5 * n;
        phase += n;
    }
    return 0;
}
