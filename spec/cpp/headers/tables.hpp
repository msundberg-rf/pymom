// Kernel tables, points and weights, limits. Memory layout Sec. 3. Once per frequency.
#pragma once

#include <span>

#include "base.hpp"

namespace pymom {

// Kernels K^Phi and G^A of one pair of levels as polynomials in x = -1 ... 1 on each piece. Python
// makes the arrays (pymom/_native.py): both kernels on the same pieces, powers of x ascending.
struct LevelPair {
    int pieces = 0;
    const double* start = nullptr;  // [pieces], metres, start[0] = 0
    const double* end = nullptr;    // [pieces]
    double rho_max = 0.0;
    double dz = 0.0;                // distance of the two levels
    // form of the far table: true: the polynomial is rho * K (one level), false: K itself
    bool over_rho = true;
    int far_powers = 0;
    const double* far = nullptr;    // [pieces][far_powers][4]: re K, im K, re G, im G
    // repeated integrals of rho K, mom-assembly.md Sec. 5.5 step 9: H_2, H_3, H_4, H_5
    int close_powers = 0;
    // [pieces][close_powers][4 integrals][4]: re G, im G, re K, im K: **G first**. First piece: the
    // value itself; from the second on it is divided by rho^2, rho^3, rho^4, rho^5
    const double* close = nullptr;
};

class Tables {
  public:
    explicit Tables(int levels)
        : levels_(levels), of_(static_cast<std::size_t>(levels) * (levels + 1) / 2) {}
    // a, b in any order: K and G are the same with the two levels exchanged (Python checks it)
    LevelPair& of(int a, int b) { return of_[place(a, b)]; }
    const LevelPair& of(int a, int b) const { return of_[place(a, b)]; }
    int levels() const { return levels_; }

  private:
    static std::size_t place(int a, int b) {
        const auto high = static_cast<std::size_t>(a > b ? a : b);
        return high * (high + 1) / 2 + static_cast<std::size_t>(a > b ? b : a);
    }
    int levels_;
    std::vector<LevelPair> of_;
};

// Points and weights of the few distances (AD-127c), made by pymom.mom._axis_rules.
// For the side class c = side of p * S + side of q and m points: 5 rows of padded(m) numbers: the
// points, then the weights (1,1), (u,1), (1,u'), (u,u'). Filling: the first point, weight 0. Every
// class holds one m more than the law gives at a distance of one diameter, at most kMaxPoints, because
// Limits rounds up. The module refuses rules whose S is not that of the mesh.
struct Rules {
    const double* data = nullptr;          // starts on a cache line (checked by the module)
    const std::int32_t* start = nullptr;   // [kMaxPoints + 1][S * S], in numbers; -1: never needed
    int sides = 0;                         // S
    const double* of(int m, int side_class) const {
        return data + start[static_cast<std::size_t>(m) * sides * sides + side_class];
    }
};

// Constants of the law, from pymom.mom.
struct FarLaw {
    double c = 0.0;       // FAR_C
    double wave_c = 0.0;  // FAR_WAVE_C
    double wave_d = 0.0;  // FAR_WAVE_D
    int least = 0;        // N_MIN_FAR, 2 (the array of limits starts there)
    int most = 0;         // N_MAX_FAR, kMaxPoints
};

// Smallest distance from which m points are enough, by the law of mom-assembly.md Sec. 5.6 "Few
// distances" step a. A pair at distance `gap` needs 2 + (number of m with limit > gap) points. 1e30: m
// is never enough; for m = kMaxPoints and above the limit is 0, so that no pair gets more.
class Limits {
  public:
    // sides in metres; wave number k = 2 pi / wavelength; far_tol. Rounded up to single precision:
    // a pair exactly at a limit gets one point more, never one less. So a distance is compared in
    // double, or rounded down to single, never to the nearest.
    Limits(std::span<const double> sides, double k, double far_tol, const FarLaw& law);
    int steps() const { return steps_; }  // multiple of 8; the largest number of points any far
                                          // pair of these sides can need, minus 2, rounded up
    const float* of(int side_class) const {  // [steps], limit for m = 2, 3, ...
        return limit_.data() + static_cast<std::size_t>(side_class) * steps_;
    }

  private:
    int steps_ = 0;
    Buffer<float> limit_;  // [S * S][steps]
};

}  // namespace pymom
