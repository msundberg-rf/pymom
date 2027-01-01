// Sommerfeld integrals S_0 of one spectral kernel for a list of distances (WP-10d-1). Mathematics:
// spec/algorithms/tlgf.md Sec. 4, spectral-kernels.md Sec. 4, port-excitation.md Sec. 4.2 (kernel);
// sommerfeld-driver.md, integration-path.md, tail-extrapolation.md (integral). Memory layout Sec. 7a.
// Same steps, same nodes, same order of the sums as pymom.sommerfeld.s0: sums are sequential.
// Every constant with a decision number comes from Python. Checks of the arguments are made there.
#pragma once

#include <complex>

#include "base.hpp"

namespace pymom {

using Complex = std::complex<double>;

inline constexpr int kMaxLayers = 32;   // more: Python takes its own way
inline constexpr int kPanelPoints = 16; // N_GAUSS (D10)

// J_0 of complex argument: scipy.special.jv; J_0, J_1 of real argument: j0, j1 (D15, D129). J_1 only for
// the first zero of J_0 above a (sommerfeld-driver.md "In C++").
// Addresses from scipy.special.cython_special when the module is loaded, as BLAS in linalg.hpp.
// The last argument is Cython's own and is always 0.
struct BesselFunctions {
    Complex (*jv)(double order, Complex z, int) = nullptr;
    double (*j0)(double x, int) = nullptr;
    double (*j1)(double x, int) = nullptr;
};
extern BesselFunctions bessel;

enum class End : int { open = 0, pec = 1, metal = 2 };  // metal: bottom only

struct LayerStack {
    int layers = 0;                   // 1 ... kMaxLayers, from the bottom
    const double* height = nullptr;   // [layers + 1], metres; -inf, +inf at an open end
    const Complex* eps_t = nullptr;   // [layers], relative
    const Complex* eps_z = nullptr;
    const Complex* mu_t = nullptr;
    const Complex* mu_z = nullptr;
    End bottom = End::open;
    End top = End::open;
    Complex z_s;                      // of a metal bottom at this frequency
    double omega = 0.0;
    double eps_0 = 0.0, mu_0 = 0.0;   // D69
    double k0 = 0.0;                  // all three from pymom.sommerfeld._scales and _default_a, or
    double k_s = 0.0;                 // the user's a: k_s = k0 n_max, a the break point
    double a = 0.0;
};

enum class Kernel : int { g_a = 0, k_phi = 1, p_phi = 2 };

struct Integrand {
    Kernel kernel = Kernel::g_a;
    double z = 0.0, z_source = 0.0;   // g_a, k_phi: the two heights; p_phi: z_source is z'
    double z_g = 0.0, z_p = 0.0;      // p_phi: the span
    bool subtract = false;            // f - c_s / k_rho at every node (D46)
    Complex c_s;
    double zeta = 0.0;
};

struct PathSettings {                 // integration-path.md Sec. 5
    double c_h = 0.0, tau = 0.0, tau_s = 0.0, stagnation = 0.0, c_e = 0.0;
    std::int64_t least = 0, most = 0; // M0_MIN, m_max
    double least_node = 0.0;          // KRHO_MIN (D11)
};

struct TailSettings {                 // tail-extrapolation.md Sec. 5
    double alpha = 0.0;               // 1/2, or 5/2 with c_s (D47)
    double tau = 0.0, c_z = 0.0, last_panel = 0.0, c_cut = 0.0, residual = 0.0, c_e = 0.0;
    double bessel_rounding = 0.0, c_r = 0.0, tau_s = 0.0;
    int k_max = 0, j_max = 0;
    int order = 0;                    // MM_ORDER, of the weighted averages (D18)
    std::int64_t max_panels = 0;
};

struct DriverSettings {               // sommerfeld-driver.md Sec. 5
    PathSettings path;
    TailSettings tail;
    bool retry = false;
    double c_retry = 0.0, g_p = 0.0, path_floor = 0.0, separation = 0.0, g_t = 0.0;
    const double* point = nullptr;    // [kPanelPoints], Gauss-Legendre on -1 ... 1, from Python
    const double* weight = nullptr;
};

// Why a distance has no value. Python repeats such a distance with its own code, which gives the
// value or the message of today; so no text is made here.
enum class Failure : int {
    none = 0, residual = 1, branch = 2, not_finite = 3,
    panels = 4,      // a tail panel that does not advance, or more than max_panels (D90)
    algebraic = 5, tail = 6,
    small_node = 7,  // |k_rho| below least_node
    path = 8,        // more than `most` panels on the path
};

struct IntegralValue {
    Complex value;                    // S_0, or the regular part
    double error = 0.0;               // E_S
    double scale = 0.0;               // N
    Failure failure = Failure::none;
};

// The spectral kernel at one k_rho; layer_of as Stack.layer_of (D4, D65). For the tests too.
// The impedances of a mode are made once per k_rho; both modes share k_z and s of a layer with
// nu^e == nu^h, signs of zero included. V_i^h - V_i^e is formed first, then divided by k_rho^2.
Complex spectral(const LayerStack& stack, const Integrand& integrand, Complex k_rho);

// out[n] for rho[n]. Each integral is made by one thread and depends on nothing but its own distance:
// the result is the same for every number of threads and every division of the list. At most one
// thread for kLeastPerThread distances. Never throws; no memory: every failure is not_finite.
inline constexpr int kLeastPerThread = 4;
void integrate(const LayerStack& stack, const Integrand& integrand, const DriverSettings& settings,
               const double* rho, int count, int threads, IntegralValue* out);

}  // namespace pymom
