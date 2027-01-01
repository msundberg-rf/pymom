// The limits of the few distances (AD-127c): the law of mom-assembly.md Sec. 5.6 "Few distances"
// step a, as pymom.mom._far_points has it.
#include "tables.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pymom {
namespace {

constexpr double kNever = 1.0e30;  // "m is never enough" (tables.hpp)

// AD-127c: the law at the distance `gap`, every operation as in pymom.mom._far_points.
bool enough(int m, double gap, double h, double wave, double far_tol, const FarLaw& law) {
    const double y = gap / h;
    const double r = y + std::sqrt(1.0 + y * y);
    double decay = 1.0;
    for (int n = 1; n <= m; ++n) decay = decay / r;
    return law.c * decay / (static_cast<double>(m) * m) + law.wave_c * wave <= far_tol;
}

// AD-127c: the limit of m points for h, the half sum of the two sides, rounded up to single precision and
// checked against the law itself there: a pair at the limit gets a point more, never one less.
float limit_of(int m, double h, double wave, double far_tol, const FarLaw& law) {
    const double rest = far_tol - law.wave_c * wave;
    if (!(rest > 0.0)) return static_cast<float>(kNever);
    const double target = rest * (static_cast<double>(m) * m) / law.c;
    const double r = std::exp(-std::log(target) / m);
    const double gap = r > 1.0 ? (r - 1.0 / r) / 2.0 * h : 0.0;
    if (!(gap < kNever)) return static_cast<float>(kNever);
    float limit = static_cast<float>(gap);
    if (static_cast<double>(limit) < gap) {
        limit = std::nextafterf(limit, std::numeric_limits<float>::infinity());
    }
    while (static_cast<double>(limit) < kNever &&
           !enough(m, static_cast<double>(limit), h, wave, far_tol, law)) {
        limit = std::nextafterf(limit, std::numeric_limits<float>::infinity());
    }
    return limit;
}

// AD-127c: limit[m] for m = law.least ... kMaxPoints - 1 of one side class; entry m - law.least. The running
// minimum: a pair needs the least m that is enough.
void limits_of(double a, double c, double k, double far_tol, const FarLaw& law, float* limit) {
    const double h = (a + c) / 2.0;
    const double x = k * h / law.wave_d;
    double wave = 1.0;  // x^m / m!, formed factor by factor
    float least = std::numeric_limits<float>::infinity();
    for (int m = 1; m < law.most; ++m) {
        wave = wave * x / m;
        if (m < law.least) continue;
        least = std::min(least, limit_of(m, h, wave, far_tol, law));
        limit[m - law.least] = least;
    }
}

}  // namespace

// AD-127c: the limits of every pair of sides, padded to a multiple of 8.
Limits::Limits(std::span<const double> sides, double k, double far_tol, const FarLaw& law) {
    const std::size_t count = sides.size();
    const auto entries = static_cast<std::size_t>(law.most - law.least);  // m = least ... most - 1
    std::vector<float> all(count * count * entries);
    int needed = 0;
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < count; ++j) {
            float* limit = all.data() + (i * count + j) * entries;
            limits_of(sides[i], sides[j], k, far_tol, law, limit);
            // a far pair is beyond one diameter, which is at least the longer of the two sides
            const double nearest = std::max(sides[i], sides[j]);
            int above = 0;
            for (std::size_t e = 0; e < entries; ++e) {
                above += static_cast<double>(limit[e]) > nearest ? 1 : 0;
            }
            needed = std::max(needed, above);
        }
    }
    steps_ = (needed + 7) / 8 * 8;
    limit_ = Buffer<float>(count * count * static_cast<std::size_t>(steps_));
    for (std::size_t c = 0; c < count * count; ++c) {
        for (int e = 0; e < steps_; ++e) {
            // beyond the last m of the law the limit is 0: no pair gets more than `most`
            limit_[c * static_cast<std::size_t>(steps_) + static_cast<std::size_t>(e)] =
                static_cast<std::size_t>(e) < entries
                    ? all[c * entries + static_cast<std::size_t>(e)]
                    : 0.0f;
        }
    }
}

}  // namespace pymom
