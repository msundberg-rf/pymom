// Sommerfeld integrals S_0 of the kernels G~^A_vv, K~^Phi, P~^Phi: pymom.tl, pymom.sommerfeld.s0 and
// the kernels of pymom.kernels and pymom.ports step by step (the step numbers are those of the files
// named in integral.hpp). Compiled with the options of memory-layout.md S4.
#include "integral.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <new>
#include <numbers>
#include <utility>
#include <vector>

namespace pymom {

BesselFunctions bessel;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kRounding = 0x1p-52;  // EPS_MACH of pymom.sommerfeld, a constant of the machine
constexpr Complex kNan{std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::quiet_NaN()};

bool finite(Complex x) { return std::isfinite(x.real()) && std::isfinite(x.imag()); }

// ---- the layers at one k_rho (tlgf.md Sec. 4, AA-062a) -----------------------------------------

// s = 1 - exp(-j 2 k_z h), step 3
Complex one_minus_exp(Complex kz, double h) {
    const double u = 2.0 * kz.imag() * h, v = -2.0 * kz.real() * h;
    const double half = std::sin(v / 2.0);
    return {2.0 * half * half - std::expm1(u) * std::cos(v), -std::exp(u) * std::sin(v)};
}

// L of step 3: the impedance at the distance h from the load
Complex seen(Complex load, Complex zc, Complex s) {
    const Complex c = 2.0 - s;
    return zc * (load * c + zc * s) / (zc * c + load * s);
}

// T of step 7: the voltage at the load over the voltage at the distance h from it
Complex carried(Complex load, Complex zc, Complex kz, double h, Complex s) {
    const Complex c = 2.0 - s;
    const double size = std::exp(kz.imag() * h), angle = -kz.real() * h;
    const Complex decay{size * std::cos(angle), size * std::sin(angle)};
    return 2.0 * load * decay / (load * c + zc * s);
}

// k_z on the branch Im k_z <= 0 (kz-branch.md Sec. 4); w = k_t^2 - nu k_rho^2
Complex vertical(Complex w) {
    const Complex r = std::sqrt(w);
    return r.imag() > 0.0 ? -r : r;
}

bool same_number(Complex a, Complex b) {  // the signs of zero included
    return a.real() == b.real() && a.imag() == b.imag() &&
           std::signbit(a.real()) == std::signbit(b.real()) &&
           std::signbit(a.imag()) == std::signbit(b.imag());
}

int layer_of(const LayerStack& stack, double z) {  // index from 0; D4, D65
    const int layers = stack.layers;
    if (stack.top == End::pec && z == stack.height[layers]) return layers - 1;
    int n = 0;
    while (n + 1 < layers && stack.height[n + 1] <= z) ++n;
    return n;
}

struct Medium {  // what does not depend on k_rho
    Complex kt2, nu_e, nu_h;
    bool shared = false;  // nu_e and nu_h are the same number: one k_z and one s for both modes
    bool open = false;    // a half-space
    double thickness = 0.0;
};

// V_i(z|z') of one pair of heights, z <= z' (step 8)
struct Place {
    double z = 0.0, source = 0.0;
    int m = 0, n = 0;   // their layers, from 0
    bool zero = false;  // on a pec plane (Q176)
};

struct Mode {  // one mode at one k_rho, layer n at place n
    Complex kz[kMaxLayers], zc[kMaxLayers], s[kMaxLayers];
    Complex down[kMaxLayers], up[kMaxLayers];  // the loads Z<-_n and Z->_n
};

// The kernel for a list of k_rho, one after the other. One object per thread, no heap memory.
class Response {
  public:
    Response(const LayerStack& stack, const Integrand& integrand)
        : stack_(stack), integrand_(integrand) {
        const double k0 = stack.omega * std::sqrt(stack.mu_0 * stack.eps_0);  // as pymom.tl
        for (int n = 0; n < stack.layers; ++n) {
            Medium& one = medium_[n];
            one.kt2 = k0 * k0 * stack.mu_t[n] * stack.eps_t[n];
            one.nu_e = stack.eps_t[n] / stack.eps_z[n];
            one.nu_h = stack.mu_t[n] / stack.mu_z[n];
            one.shared = same_number(one.nu_e, one.nu_h);
            one.open = std::isinf(stack.height[n]) || std::isinf(stack.height[n + 1]);
            one.thickness = stack.height[n + 1] - stack.height[n];
        }
        if (integrand.kernel == Kernel::p_phi) {
            cut();
        } else {
            place_[0] = place(integrand.z, integrand.z_source);
        }
    }

    // Check 2 of integration-path.md step 6: Im w <= 0 in the half-spaces, both modes.
    bool on_branch(Complex k_rho) const {
        const Complex k2 = k_rho * k_rho;
        for (int n = 0; n < stack_.layers; ++n) {
            const Medium& one = medium_[n];
            if (one.open && ((one.kt2 - one.nu_e * k2).imag() > 0.0 ||
                             (one.kt2 - one.nu_h * k2).imag() > 0.0)) {
                return false;
            }
        }
        return true;
    }

    Complex operator()(Complex k_rho) {
        const Complex k2 = k_rho * k_rho;
        if (integrand_.kernel == Kernel::p_phi) return port(k2);
        const bool k_phi = integrand_.kernel == Kernel::k_phi;
        if (k_phi) constants<true>(e_, k2, nullptr);
        constants<false>(h_, k2, k_phi ? &e_ : nullptr);
        loads(h_);
        const Complex v_h = voltage(h_, place_[0]);
        if (!k_phi) return v_h / Complex(0.0, stack_.omega * stack_.mu_0);  // (42)
        loads(e_);
        const Complex difference = v_h - voltage(e_, place_[0]);
        return Complex(0.0, -(stack_.omega * stack_.eps_0)) * difference / k2;  // (50)
    }

  private:
    Place place(double z, double source) const {
        Place one{z, source, layer_of(stack_, z), layer_of(stack_, source), false};
        for (const auto& [end, height] : {std::pair{stack_.bottom, stack_.height[0]},
                                          std::pair{stack_.top, stack_.height[stack_.layers]}}) {
            if (end == End::pec && (z == height || source == height)) one.zero = true;
        }
        if (one.z > one.source) {
            std::swap(one.z, one.source);
            std::swap(one.m, one.n);
        }
        return one;
    }

    // The heights at which the span of the port kernel is cut (port-excitation.md Sec. 4.2).
    void cut() {
        double height[kMaxLayers + 2];
        const double low = integrand_.z_g, high = integrand_.z_p, source = integrand_.z_source;
        height[cuts_++] = low;
        for (int n = 1; n < stack_.layers; ++n) {
            if (low < stack_.height[n] && stack_.height[n] < high) height[cuts_++] = stack_.height[n];
        }
        double* const last = height + cuts_;
        if (low < source && source < high && std::find(height, last, source) == last) {
            height[cuts_++] = source;
        }
        height[cuts_++] = high;
        std::sort(height, height + cuts_);
        for (int i = 0; i < cuts_; ++i) place_[i] = place(height[i], source);
        for (int i = 0; i + 1 < cuts_; ++i) piece_[i] = layer_of(stack_, height[i]);
    }

    // Step 1: k_z, Z and s of every layer; `other` has them for mode e at the same k_rho.
    template <bool kModeE>
    void constants(Mode& to, Complex k2, const Mode* other) const {
        for (int n = 0; n < stack_.layers; ++n) {
            const Medium& one = medium_[n];
            if (other != nullptr && one.shared) {
                to.kz[n] = other->kz[n];
                to.s[n] = other->s[n];
            } else {
                to.kz[n] = vertical(one.kt2 - (kModeE ? one.nu_e : one.nu_h) * k2);
                if (!one.open) to.s[n] = one_minus_exp(to.kz[n], one.thickness);
            }
            to.zc[n] = kModeE ? to.kz[n] / (stack_.omega * stack_.eps_0 * stack_.eps_t[n])
                              : stack_.omega * stack_.mu_0 * stack_.mu_t[n] / to.kz[n];
        }
    }

    Complex through(const Mode& mode, Complex load, int n) const {
        return medium_[n].open ? mode.zc[n] : seen(load, mode.zc[n], mode.s[n]);
    }

    // Steps 2 to 4
    void loads(Mode& mode) const {
        const int last = stack_.layers - 1;
        mode.down[0] = stack_.bottom == End::open    ? mode.zc[0]
                       : stack_.bottom == End::metal ? stack_.z_s
                                                     : Complex(0.0, 0.0);
        for (int n = 0; n < last; ++n) mode.down[n + 1] = through(mode, mode.down[n], n);
        mode.up[last] = stack_.top == End::open ? mode.zc[last] : Complex(0.0, 0.0);
        for (int n = last; n > 0; --n) mode.up[n - 1] = through(mode, mode.up[n], n);
    }

    // Steps 5 to 7
    Complex voltage(const Mode& mode, const Place& at) const {
        if (at.zero) return {0.0, 0.0};
        const int m = at.m, n = at.n;
        const Complex kz = mode.kz[n], zc = mode.zc[n];
        const double below = at.source - stack_.height[n], above = stack_.height[n + 1] - at.source;
        Complex s_below, z_d = zc, z_u = zc;
        if (!std::isinf(below)) {
            s_below = one_minus_exp(kz, below);
            z_d = seen(mode.down[n], zc, s_below);
        }
        if (!std::isinf(above)) z_u = seen(mode.up[n], zc, one_minus_exp(kz, above));
        Complex v = z_d * z_u / (z_d + z_u);
        if (at.z == at.source) return v;
        if (m < n) v *= carried(mode.down[n], zc, kz, below, s_below);
        for (int k = n - 1; k > m; --k) {
            v *= carried(mode.down[k], mode.zc[k], mode.kz[k], medium_[k].thickness, mode.s[k]);
        }
        const double from_z = (m == n ? at.source : stack_.height[m + 1]) - at.z;
        const double under = at.z - stack_.height[m];
        const Complex load = std::isinf(under)
                                 ? mode.zc[m]
                                 : seen(mode.down[m], mode.zc[m], one_minus_exp(mode.kz[m], under));
        return v * carried(load, mode.zc[m], mode.kz[m], from_z, one_minus_exp(mode.kz[m], from_z));
    }

    // P~^Phi (port-excitation.md Sec. 4.2): mode e only; nan where (k_z^e)^2 = 0 (Q200)
    Complex port(Complex k2) {
        constants<true>(e_, k2, nullptr);
        for (int i = 0; i + 1 < cuts_; ++i) {
            const Complex kz = e_.kz[piece_[i]];
            if (kz * kz == Complex(0.0, 0.0)) return kNan;
        }
        loads(e_);
        Complex total{0.0, 0.0}, bottom = voltage(e_, place_[0]);
        for (int i = 0; i + 1 < cuts_; ++i) {
            const int n = piece_[i];
            const Complex top = voltage(e_, place_[i + 1]);
            total += medium_[n].nu_e * (top - bottom) / (e_.kz[n] * e_.kz[n]);
            bottom = top;
        }
        return Complex(0.0, -(stack_.omega * stack_.eps_0)) * total;
    }

    const LayerStack& stack_;
    const Integrand& integrand_;
    Medium medium_[kMaxLayers];
    Place place_[kMaxLayers + 2];  // g_a, k_phi: the first; p_phi: one per cut
    int piece_[kMaxLayers + 2] = {};  // the layer of the piece from cut i to cut i + 1
    int cuts_ = 0;
    Mode e_, h_;
};

// ---- the integral of one distance --------------------------------------------------------------

struct Part {  // a sum over nodes, and the same sum of the absolute values
    Complex sum;
    double size = 0.0;
    double last = 0.0;  // the absolute values of the last panel
};

struct Tail {
    Complex value;
    double error = 0.0, scale = 0.0;
};

class Integral {
  public:
    Integral(const LayerStack& stack, const Integrand& integrand, const DriverSettings& settings)
        : stack_(stack), integrand_(integrand), settings_(settings), response_(stack, integrand) {
        break_.reserve(kUsual);
        averages_.reserve(kUsual);
    }

    IntegralValue operator()(double rho);  // may throw std::bad_alloc

  private:
    static constexpr std::size_t kUsual = 64;  // partial integrals without a new request

    Failure path(double rho, Complex& value, double& size, double& error, bool& stagnated);
    Failure path_sum(double rho, double h, std::int64_t panels, Part& to);
    Failure tail(double rho, double c_cut, Tail& to);
    Failure algebraic(Tail& to);
    template <class Visit>
    bool panels(double lo, double hi, Visit&& visit) const;
    Failure partial(double rho, double lo, double hi, Part& to);
    double first_zero(double rho) const;

    // Step 2a of the driver: f, or f - C_s / k_rho, on the real axis and on the path.
    Complex on_axis(double xi) {
        const Complex f = response_(Complex(xi, 0.0));
        return integrand_.subtract ? f - integrand_.c_s / xi : f;
    }
    Complex on_path(Complex k_rho) {
        const Complex f = response_(k_rho);
        return integrand_.subtract ? f - integrand_.c_s / k_rho : f;
    }

    const LayerStack& stack_;
    const Integrand& integrand_;
    const DriverSettings& settings_;
    Response response_;
    std::vector<double> break_;      // X(n) = xi_n of the tail
    std::vector<Complex> averages_;  // R(n) of the weighted averages
};

// Steps 4 to 7 of integration-path.md for one number of panels.
Failure Integral::path_sum(double rho, double h, std::int64_t panels, Part& to) {
    const double a = stack_.a, count = static_cast<double>(panels);
    to = Part{};
    for (std::int64_t m = 1; m <= panels; ++m) {
        for (int i = 0; i < kPanelPoints; ++i) {
            const double t =
                (kPi / count) * (static_cast<double>(m - 1) + (1.0 + settings_.point[i]) / 2.0);
            const double half = std::sin(t / 2.0), sine = std::sin(t), cosine = std::cos(t);
            const Complex k_rho{a * (half * half), h * sine};
            const Complex slope{(a / 2.0) * sine, h * cosine};
            if (std::abs(k_rho) < settings_.path.least_node) return Failure::small_node;
            if (!response_.on_branch(k_rho)) return Failure::branch;
            const Complex f = on_path(k_rho) * bessel.jv(0.0, k_rho * rho, 0) * k_rho * slope;
            const double weight = (kPi / (2.0 * count)) * settings_.weight[i];
            to.sum += weight * f;
            to.size += weight * std::abs(f);
        }
    }
    return finite(to.sum) && std::isfinite(to.size) ? Failure::none : Failure::not_finite;
}

// Steps 3, 8 and 9 of integration-path.md.
Failure Integral::path(double rho, Complex& value, double& size, double& error, bool& stagnated) {
    const PathSettings& given = settings_.path;
    const double h = stack_.k0 * rho <= given.c_h ? stack_.k0 : given.c_h / rho;
    const double first = std::ceil(stack_.a * rho / kPi);
    if (!(first <= static_cast<double>(given.most))) return Failure::path;
    std::int64_t panels = std::max(given.least, static_cast<std::int64_t>(first));
    if (panels > given.most) return Failure::path;
    Part now, next;
    Failure failure = path_sum(rho, h, panels, now);
    if (failure != Failure::none) return failure;
    double before = kInfinity, before_that = kInfinity;  // the last two differences
    for (int step = 1;; ++step) {
        if (panels > given.most / 2) return Failure::path;
        panels *= 2;
        failure = path_sum(rho, h, panels, next);
        if (failure != Failure::none) return failure;
        const double delta = std::abs(next.sum - now.sum);
        now = next;
        const double floor = given.c_e * kRounding * now.size;
        stagnated = false;
        if (delta <= given.tau * now.size) {
            error = delta + floor;
            break;
        }
        if (step >= 3 && delta <= given.tau_s * now.size && delta > before_that / given.stagnation) {
            error = std::max(delta, before) + floor;
            stagnated = true;
            break;
        }
        before_that = before;
        before = delta;
    }
    value = now.sum;
    size = now.size;
    return Failure::none;
}

// The panels of [lo, hi], step 3 of tail-extrapolation.md (D16, D22, D88, D90): visit(x0, x1) in
// their order; false if one does not advance or they are too many.
template <class Visit>
bool Integral::panels(double lo, double hi, Visit&& visit) const {
    const TailSettings& given = settings_.tail;
    const double k_s = stack_.k_s, zeta = integrand_.zeta;
    const auto bound = [&](double x) {
        const double length = x - k_s;
        return zeta > 0.0 ? std::min(length, given.c_z / zeta) : length;
    };
    double x = lo;
    for (std::int64_t count = 1;; ++count) {  // the panel that is made now
        const double length = bound(x);
        if (x + length >= hi) {
            if (count > given.max_panels) return false;
            visit(x, hi);
            return true;
        }
        if (hi - (x + length) < given.last_panel * bound(x + length)) {
            if (count + 1 > given.max_panels) return false;
            const double middle = (x + hi) / 2.0;
            visit(x, middle);
            visit(middle, hi);
            return true;
        }
        if (!(length > 0.0) || x + length == x || count > given.max_panels) return false;
        visit(x, x + length);
        x = x + length;
    }
}

// The integral over [lo, hi] on the real axis, step 3.
Failure Integral::partial(double rho, double lo, double hi, Part& to) {
    if (!std::isfinite(hi) || !(lo <= hi)) return Failure::not_finite;
    if (!panels(lo, hi, [](double, double) {})) return Failure::panels;  // before any node, as Python
    to = Part{};
    panels(lo, hi, [&](double x0, double x1) {
        const double half = (x1 - x0) / 2.0, middle = (x1 + x0) / 2.0;
        double size = 0.0;
        for (int i = 0; i < kPanelPoints; ++i) {
            const double node = half * settings_.point[i] + middle;
            const Complex v =
                half * settings_.weight[i] * (on_axis(node) * bessel.j0(node * rho, 0) * node);
            to.sum += v;
            size += std::abs(v);
        }
        to.size += size;
        to.last = size;
    });
    return finite(to.sum) && std::isfinite(to.size) ? Failure::none : Failure::not_finite;
}

// Step 4a: rho = 0 at one level.
Failure Integral::algebraic(Tail& to) {
    const TailSettings& given = settings_.tail;
    const double rounding = given.c_r * kRounding * std::abs(integrand_.c_s);
    double x = stack_.a;
    const auto end_term = [&] { return x * x * (on_axis(x) * x); };  // P_j = X_j^2 g(X_j)
    Complex p = end_term();
    if (!finite(p)) return Failure::not_finite;
    Complex sum, value_1, value_2;  // I_j; val_{j-1}, val_{j-2}
    double scale = 0.0, scale_1 = 0.0, delta_1 = kInfinity;
    for (int j = 1; j <= given.j_max; ++j) {
        const double lo = x;
        x = 2.0 * lo;
        Part part;
        const Failure failure = partial(0.0, lo, x, part);
        if (failure != Failure::none) return failure;
        sum += part.sum;
        const Complex p_before = p;
        p = end_term();
        if (!finite(p)) return Failure::not_finite;
        const Complex value = sum + (p - (2.0 / 9.0) * (p_before - p)) / x;
        scale_1 = scale;
        scale = std::max(scale, std::abs(value));
        if (j >= 3) {
            const double delta = std::max(std::abs(value - value_1), std::abs(value - value_2));
            if (delta <= given.tau * scale + rounding * x) {
                to = {value, delta + rounding * x, scale};
                return Failure::none;
            }
            if (j >= 4 && delta >= delta_1 && delta_1 <= given.tau_s * scale) {
                to = {value_1, 2.0 * std::max(delta_1, delta) + rounding * x, scale_1};
                return Failure::none;
            }
            delta_1 = delta;
        }
        value_2 = value_1;
        value_1 = value;
    }
    return Failure::algebraic;
}

// xi_{-1} = j_{0,m} / rho, the first zero above a (step 5, D17; sommerfeld-driver.md "In C++").
double Integral::first_zero(double rho) const {
    for (double m = std::max(1.0, std::floor(stack_.a * rho / kPi) - 1.0);; m += 1.0) {
        const double b = (m - 0.25) * kPi;
        double x = b + 1.0 / (8.0 * b);
        for (int step = 0; step < 4; ++step) x += bessel.j0(x, 0) / bessel.j1(x, 0);
        if (!(x / rho <= stack_.a)) return x / rho;
    }
}

// Steps 2 to 8 of tail-extrapolation.md.
Failure Integral::tail(double rho, double c_cut, Tail& to) {
    const TailSettings& given = settings_.tail;
    const double zeta = integrand_.zeta;
    if (rho == 0.0 && zeta == 0.0) return algebraic(to);
    Part part;
    if (rho == 0.0 || zeta * kPi > c_cut * rho) {  // step 4: direct
        const Failure failure = partial(rho, stack_.a, stack_.a + c_cut / zeta, part);
        if (failure != Failure::none) return failure;
        if (!(part.last <= given.residual * part.size)) return Failure::residual;
        to = {part.sum, part.last + given.c_e * kRounding * part.size, part.size};
        return Failure::none;
    }
    const double q = kPi / rho, start = first_zero(rho);
    Failure failure = partial(rho, stack_.a, start, part);
    if (failure != Failure::none) return failure;
    break_.clear();
    averages_.clear();
    Complex sum = part.sum, value_1, value_2;  // S_k; val_{k-1}, val_{k-2}
    double largest = 0.0;
    const double static_scale = integrand_.subtract ? std::abs(integrand_.c_s) / rho : 0.0;
    for (int k = 0; k <= given.k_max; ++k) {
        const auto n = static_cast<std::size_t>(k);
        break_.push_back(start + (static_cast<double>(k) + 1.0) * q);
        failure = partial(rho, k == 0 ? start : break_[n - 1], break_[n], part);
        if (failure != Failure::none) return failure;
        sum += part.sum;
        largest = std::max(largest, std::abs(sum));
        const double scale = largest + static_scale;
        // (77) and one step of the weighted averages (AC-062)
        const double omega = k == 0 ? 0.0
                                    : -std::exp(-(q * zeta)) *
                                          std::pow(break_[n - 1] / break_[n], given.alpha);
        averages_.push_back(sum);
        for (std::size_t j = 1; j <= n; ++j) {
            const double x = break_[n - j], d = break_[n - j + 1] - x;
            const double eta = omega / (1.0 + given.order * static_cast<double>(j - 1) * d / x);
            averages_[n - j] = (averages_[n - j + 1] - eta * averages_[n - j]) / (1.0 - eta);
        }
        const Complex value = averages_[0];
        if (k >= 2) {
            const double delta = std::max(std::abs(value - value_1), std::abs(value - value_2));
            if (delta <= given.tau * scale) {
                to = {value,
                      delta + kRounding * (given.c_e + given.bessel_rounding * break_[n] * rho) * scale,
                      scale};
                return Failure::none;
            }
        }
        value_2 = value_1;
        value_1 = value;
    }
    return Failure::tail;
}

// Steps 3 to 7 of sommerfeld-driver.md Sec. 4.1.
IntegralValue Integral::operator()(double rho) {
    IntegralValue out;
    const auto failed = [&](Failure why) {
        out = IntegralValue{};
        out.failure = why;
        return out;
    };
    Complex path_value;
    double path_size = 0.0, path_error = 0.0;
    bool stagnated = false;
    Failure failure = path(rho, path_value, path_size, path_error, stagnated);
    if (failure != Failure::none) return failed(failure);
    Tail part;
    bool retried = false;
    failure = tail(rho, settings_.tail.c_cut, part);
    const double zeta = integrand_.zeta;
    if (failure == Failure::residual && settings_.retry && rho > 0.0 &&
        zeta * kPi <= settings_.c_retry * rho) {
        failure = tail(rho, kInfinity, part);
        retried = true;
    }
    if (failure != Failure::none) return failed(failure);
    const bool high_floor = stagnated || path_error > settings_.path_floor * path_size ||
                            stack_.k_s * zeta >= settings_.separation;
    const double g_p = high_floor ? settings_.g_p : 1.0, g_t = retried ? settings_.g_t : 1.0;
    out.value = (path_value + part.value) / (2.0 * kPi);
    out.error = (g_p * path_error + g_t * part.error) / (2.0 * kPi);
    out.scale = (path_size + part.scale) / (2.0 * kPi);
    if (!finite(out.value) || !std::isfinite(out.error) || !std::isfinite(out.scale)) {
        return failed(Failure::not_finite);
    }
    return out;
}

}  // namespace

Complex spectral(const LayerStack& stack, const Integrand& integrand, Complex k_rho) {
    return Response(stack, integrand)(k_rho);
}

void integrate(const LayerStack& stack, const Integrand& integrand, const DriverSettings& settings,
               const double* rho, int count, int threads, IntegralValue* out) {
    for (int n = 0; n < count; ++n) {  // stays if no thread gets its memory
        out[n] = IntegralValue{};
        out[n].failure = Failure::not_finite;
    }
    std::atomic<int> next{0};
    const auto work = [&](int) {
        try {
            Integral integral(stack, integrand, settings);
            for (int n = next.fetch_add(1); n < count; n = next.fetch_add(1)) {
                try {
                    out[n] = integral(rho[n]);
                } catch (const std::bad_alloc&) {  // of this distance only
                }
            }
        } catch (const std::bad_alloc&) {  // the others do the work
        }
    };
    const int most = std::max(1, count / kLeastPerThread);
    try {
        run_team(std::clamp(threads, 1, most), work);
    } catch (const std::bad_alloc&) {  // no memory for the list of the threads
        work(0);
    }
}

}  // namespace pymom
