// Close cell pairs: classes of equal pairs (AD-127b "Translation classes") and the border rule
// (AD-127b, the repeated integrals of AD-145c). Every step as in pymom.mom from _border_segments to
// _segment_nodes; docs/derivations/border-rule.md gives the equations (3), (4).
#include "close.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace pymom {
namespace {

namespace stdx = std::experimental;

double load(const double* address) {  // a number from Python, which may start at any address
    double value;
    std::memcpy(&value, address, sizeof value);
    return value;
}

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::size_t hash_of(const ClassKey& key) {
    std::uint64_t words[4];
    std::memcpy(words, &key, sizeof words);
    std::uint64_t value = 0;
    for (const std::uint64_t word : words) value = mix(value + word);
    return static_cast<std::size_t>(value);
}

// ---- geometry of one pair ---------------------------------------------------------------------

struct Cell {
    double x0, y0, x1, y1;
};

struct Side {  // a side of a cell, counter-clockwise from the lower left
    double point[2], u[2], nu[2], length;
};

void sides_of(const Cell& cell, Side (&sides)[4]) {
    const double along_x = cell.x1 - cell.x0, along_y = cell.y1 - cell.y0;
    sides[0] = {{cell.x0, cell.y0}, {1.0, 0.0}, {0.0, 1.0}, along_x};
    sides[1] = {{cell.x1, cell.y0}, {0.0, 1.0}, {-1.0, 0.0}, along_y};
    sides[2] = {{cell.x1, cell.y1}, {-1.0, 0.0}, {0.0, -1.0}, along_x};
    sides[3] = {{cell.x0, cell.y1}, {0.0, -1.0}, {1.0, 0.0}, along_y};
}

struct Segment {
    bool parallel;
    double d, t_0, t_1;
    double u[2], nu[2], point[2];
    double back, factor;                             // of a border
    double side_u[2], side_nu[2], side_nu_q[2];      // of a border
    double cross;                                    // of a border
    double length, b_0, b_1, same;                   // of a parallel piece
};

double dot(const double (&a)[2], const double (&b)[2]) { return a[0] * b[0] + a[1] * b[1]; }

// AD-127b steps a, b: the segments of the pair, at most kMaxSegments, in the order of pymom.
int segments_of(const Cell& p, const Cell& q, double segment_tol, Segment (&out)[kMaxSegments]) {
    Side of_p[4], of_q[4];
    sides_of(p, of_p);
    sides_of(q, of_q);
    double longest = 0.0;
    for (int i = 0; i < 4; ++i) longest = std::max({longest, of_p[i].length, of_q[i].length});
    const double negligible = segment_tol * longest;
    int count = 0;
    const auto border = [&](const Side& shifted, double d, double t_0, const double (&point)[2],
                            double back, double f, int plus_i, int plus_j, int minus_i,
                            int minus_j) {
        // of the two pairs of sides the perpendicular one: (I - J) odd
        const bool plus = ((plus_i - plus_j) & 1) != 0;
        const double s = plus ? 1.0 : -1.0;
        const Side& side_p = of_p[(plus ? plus_i : minus_i) & 3];
        const Side& side_q = of_q[(plus ? plus_j : minus_j) & 3];
        Segment& one = out[count++];
        one = Segment{};
        one.parallel = false;
        one.d = d;
        one.t_0 = t_0;
        one.t_1 = t_0 + shifted.length;
        for (int k = 0; k < 2; ++k) {
            one.u[k] = shifted.u[k];
            one.nu[k] = shifted.nu[k];
            one.point[k] = point[k];
            one.side_u[k] = side_p.u[k];
            one.side_nu[k] = side_p.nu[k];
            one.side_nu_q[k] = side_q.nu[k];
        }
        one.back = back;
        one.factor = s * f;
        one.cross = side_p.u[0] * side_q.u[1] - side_p.u[1] * side_q.u[0];
    };
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const Side& side_i = of_p[i];
            const Side& side_j = of_q[j];
            const double offset[2] = {side_j.point[0] - side_i.point[0],
                                      side_j.point[1] - side_i.point[1]};
            const double d = dot(offset, side_i.nu), along = dot(offset, side_i.u);
            const bool apart = std::abs(d) > negligible;
            if (apart) {  // w_j - e_i
                border(side_i, d, along - side_i.length, side_j.point, 1.0, d, i, j, i, j - 1);
            }
            const double d_j = dot(offset, side_j.nu);
            if (std::abs(d_j) > negligible) {  // f_j - v_i
                border(side_j, d_j, dot(offset, side_j.u), side_i.point, 0.0, -d_j, i - 1, j, i, j);
            }
            if (((i - j) & 1) == 0) {  // e_i parallel to f_j
                const double same = dot(side_i.u, side_j.u);
                double b_0 = along, b_1 = along + same * side_j.length;
                if (b_1 < b_0) std::swap(b_0, b_1);
                double cuts[4] = {b_0 - side_i.length, b_0, b_1 - side_i.length, b_1};
                std::sort(cuts, cuts + 4);
                for (int k = 0; k < 3; ++k) {
                    if (!(apart && cuts[k + 1] - cuts[k] > negligible)) continue;
                    Segment& one = out[count++];
                    one = Segment{};
                    one.parallel = true;
                    one.d = d;
                    one.t_0 = cuts[k];
                    one.t_1 = cuts[k + 1];
                    for (int axis = 0; axis < 2; ++axis) {
                        one.u[axis] = side_i.u[axis];
                        one.nu[axis] = side_i.nu[axis];
                        one.point[axis] = side_i.point[axis];
                    }
                    one.length = side_i.length;
                    one.b_0 = b_0;
                    one.b_1 = b_1;
                    one.same = same;
                }
            }
        }
    }
    return count;
}

// The basis 1, x - x_c, y - y_c about the centre of the own cell at the point (x, y).
template <class T>
void basis(const T& x, const T& y, const Cell& cell, T (&phi)[3]) {
    phi[0] = T(1.0);
    phi[1] = x - T((cell.x0 + cell.x1) / 2.0);
    phi[2] = y - T((cell.y0 + cell.y1) / 2.0);
}

template <class T>
T larger(const T& a, const T& b) {
    using std::max;
    using stdx::max;
    return max(a, b);
}

template <class T>
T smaller(const T& a, const T& b) {
    using std::min;
    using stdx::min;
    return min(a, b);
}

// AD-127b step c: the factors C_n of Hat H_n, n = 2 ... 5, at the points t, index [n - 2][a][b]; the Gauss
// rule of two points for a parallel piece.
template <class T>
void terms_of(const Segment& s, const T& t, const Cell& p, const Cell& q, const double* two_points,
              const double* two_weights, T (&c)[4][3][3]) {
    const T zero(0.0);
    const T big_d[2] = {T(s.d) * T(s.nu[0]) + t * T(s.u[0]), T(s.d) * T(s.nu[1]) + t * T(s.u[1])};
    const T a[3] = {zero, big_d[0], big_d[1]};
    if (!s.parallel) {
        const T back(s.back), forward(1.0 - s.back);
        T phi_a[3], phi_b[3];
        basis(T(s.point[0]) - back * big_d[0], T(s.point[1]) - back * big_d[1], p, phi_a);
        basis(T(s.point[0]) + forward * big_d[0], T(s.point[1]) + forward * big_d[1], q, phi_b);
        const T xi = (big_d[0] * T(s.side_nu_q[0]) + big_d[1] * T(s.side_nu_q[1])) / T(s.cross);
        const T v_a[3] = {zero, xi * T(s.side_u[0]), xi * T(s.side_u[1])};
        const T v_b[3] = {v_a[0] + a[0], v_a[1] + a[1], v_a[2] + a[2]};
        const T common = T(s.factor) * xi *
                         (big_d[0] * T(s.side_nu[0]) + big_d[1] * T(s.side_nu[1]));
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                c[0][i][j] = zero;
                c[1][i][j] = common * (phi_a[i] * phi_b[j]);
                c[2][i][j] = common * ((a[i] - v_a[i]) * phi_b[j] - phi_a[i] * (a[j] + v_b[j]));
                c[3][i][j] = common * (T(2.0) * v_a[i] * v_b[j] - a[i] * v_b[j] + v_a[i] * a[j] -
                                       a[i] * a[j]);
            }
        }
        return;
    }
    const T x_0 = larger(zero, T(s.b_0) - t);
    const T x_1 = smaller(T(s.length), T(s.b_1) - t);
    T h_2[3][3], h_3[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) h_2[i][j] = h_3[i][j] = zero;
    }
    for (int k = 0; k < 2; ++k) {
        const T along = x_0 + (x_1 - x_0) * T(load(two_points + k));
        const T weight(load(two_weights + k));
        const T rho_x = T(s.point[0]) + along * T(s.u[0]);
        const T rho_y = T(s.point[1]) + along * T(s.u[1]);
        T phi_a[3], phi_b[3];
        basis(rho_x, rho_y, p, phi_a);
        basis(rho_x + big_d[0], rho_y + big_d[1], q, phi_b);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                h_2[i][j] = h_2[i][j] + weight * (phi_a[i] * phi_b[j]);
                h_3[i][j] = h_3[i][j] + weight * (a[i] * phi_b[j] - phi_a[i] * a[j]);
            }
        }
    }
    const T common = T(-s.same * (s.d * s.d)) * (x_1 - x_0);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            c[0][i][j] = common * h_2[i][j];
            c[1][i][j] = common * h_3[i][j];
            c[2][i][j] = common * (zero - a[i] * a[j]);
            c[3][i][j] = zero;
        }
    }
}

// AD-127b step d: the size A of a segment with tau_1 - tau_0 = span.
double size_of(const Segment& s, double span, const Cell& p, const Cell& q, const double* two_points,
               const double* two_weights) {
    const double side_p = std::max(p.x1 - p.x0, p.y1 - p.y0);
    const double side_q = std::max(q.x1 - q.x0, q.y1 - q.y0);
    const double unit_p[3] = {1.0, side_p, side_p}, unit_q[3] = {1.0, side_q, side_q};
    const double area_p = (p.x1 - p.x0) * (p.y1 - p.y0), area_q = (q.x1 - q.x0) * (q.y1 - q.y0);
    const double self_term = std::min(area_p, area_q) * std::sqrt(std::max(area_p, area_q));
    const double factorial[4] = {2.0, 6.0, 24.0, 120.0};
    // the two ends and the middle (in t); the fourth lane repeats the end
    const double at[kLanes] = {s.t_0, (s.t_0 + s.t_1) / 2.0, s.t_1, s.t_1};
    const Vec t(at, stdx::element_aligned);
    Vec c[4][3][3];
    terms_of(s, t, p, q, two_points, two_weights, c);
    double largest = 0.0;
    for (int n = 0; n < 4; ++n) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double unit = factorial[n] * (unit_p[i] * unit_q[j]) * self_term;
                const Vec relative = stdx::abs(c[n][i][j]) / Vec(unit);
                largest = std::max(largest, stdx::hmax(relative));
            }
        }
    }
    return span * largest;
}

// ---- the table --------------------------------------------------------------------------------

constexpr int kPairs = 7;  // the (a, b) of the basis that the weights use
constexpr int kA[kPairs] = {0, 1, 0, 1, 2, 0, 2};
constexpr int kB[kPairs] = {0, 0, 1, 1, 0, 2, 2};

// AD-145c: three repeated integrals of one piece at x, the integrals first ... first + 2 (0: H_2), each re G,
// im G, re K, im K: Horner.
void horner(const LevelPair& kernels, int piece, int first, const Vec& x, Vec (&out)[3][4]) {
    const double* table = kernels.close +
                          static_cast<std::size_t>(piece) * kernels.close_powers * 16 + 4 * first;
    const int top = kernels.close_powers - 1;
    for (int k = 0; k < 3; ++k) {
        for (int value = 0; value < 4; ++value) out[k][value] = load(table + 16 * top + 4 * k + value);
    }
    for (int power = top - 1; power >= 0; --power) {
        for (int k = 0; k < 3; ++k) {
            for (int value = 0; value < 4; ++value) {
                out[k][value] = out[k][value] * x + Vec(load(table + 16 * power + 4 * k + value));
            }
        }
    }
}

}  // namespace

// AD-145c: Hat H_n(rho), n = first + 2 ... first + 4, of both kernels at four distances. The first
// piece holds Hat H_n itself, so its distances are not divided by powers of rho (they may be 0);
// from the second piece on the table holds H_n, divided here by rho^n.
void repeated_at(const LevelPair& kernels, const Vec& rho, int first, Vec (&out)[3][4]) {
    int piece[kLanes];
    int lowest = kernels.pieces, highest = 0;
    for (int lane = 0; lane < kLanes; ++lane) {
        const double at = rho[lane];
        int found = 0;
        while (found + 1 < kernels.pieces && load(kernels.start + found + 1) <= at) ++found;
        piece[lane] = found;
        lowest = std::min(lowest, found);
        highest = std::max(highest, found);
    }
    for (int one = lowest; one <= highest; ++one) {
        const double start = load(kernels.start + one), end = load(kernels.end + one);
        const Vec x = (2.0 * rho - Vec(start) - Vec(end)) / Vec(end - start);
        Vec values[3][4];
        horner(kernels, one, first, x, values);
        if (one > 0) {
            Vec divisor(1.0);
            const Vec inverse = 1.0 / rho;
            for (int n = 0; n < first + 2; ++n) divisor *= inverse;
            for (int k = 0; k < 3; ++k) {
                for (int value = 0; value < 4; ++value) values[k][value] *= divisor;
                divisor *= inverse;
            }
        }
        if (one == lowest) {
            for (int k = 0; k < 3; ++k) {
                for (int value = 0; value < 4; ++value) out[k][value] = values[k][value];
            }
            continue;
        }
        double here[kLanes];
        for (int lane = 0; lane < kLanes; ++lane) here[lane] = piece[lane];
        const auto there = Vec(here, stdx::element_aligned) == Vec(static_cast<double>(one));
        for (int k = 0; k < 3; ++k) {
            for (int value = 0; value < 4; ++value) {
                stdx::where(there, out[k][value]) = values[k][value];
            }
        }
    }
}

// ---- classes ----------------------------------------------------------------------------------

// AD-127b "Translation classes": no class.
void Classes::clear() {
    keys_.clear();
    slots_.assign(64, -1);
}

// AD-127b "Translation classes".
void Classes::add(const ClassKey& key) {
    const auto place = [](const std::vector<std::int32_t>& slots, const std::vector<ClassKey>& keys,
                          const ClassKey& wanted) {
        const std::size_t mask = slots.size() - 1;
        std::size_t slot = hash_of(wanted) & mask;
        while (slots[slot] >= 0 && !(keys[static_cast<std::size_t>(slots[slot])] == wanted)) {
            slot = (slot + 1) & mask;
        }
        return slot;
    };
    std::size_t slot = place(slots_, keys_, key);
    if (slots_[slot] >= 0) return;
    if (2 * (keys_.size() + 1) > slots_.size()) {
        std::vector<std::int32_t> wider(2 * slots_.size(), -1);
        for (std::size_t n = 0; n < keys_.size(); ++n) {
            wider[place(wider, keys_, keys_[n])] = static_cast<std::int32_t>(n);
        }
        slots_.swap(wider);
        slot = place(slots_, keys_, key);
    }
    keys_.push_back(key);
    slots_[slot] = static_cast<std::int32_t>(keys_.size()) - 1;
}

// AD-127b "Translation classes": the number of a key, -1 if it has none.
int Classes::find(const ClassKey& key) const {
    const std::size_t mask = slots_.size() - 1;
    std::size_t slot = hash_of(key) & mask;
    while (slots_[slot] >= 0) {
        if (keys_[static_cast<std::size_t>(slots_[slot])] == key) return slots_[slot];
        slot = (slot + 1) & mask;
    }
    return -1;
}

// AD-127b: room for the 16 integrals of every class.
void Classes::make_values() { values_ = Buffer<double>(keys_.size() * kIntegrals); }

// ---- one class --------------------------------------------------------------------------------

// AD-127b: the border rule, one segment after the other, one panel at a time, 4 nodes in a
// register. Lateral coordinates only; the levels enter through the table.
void close_integrals(const ClassKey& key, const Mesh& mesh, const LevelPair& kernels,
                     const GaussRules& gauss, const BorderSettings& settings, CloseWork& work,
                     double* values) {
    const std::span<const double> sides = mesh.sides();
    const int count = static_cast<int>(sides.size());
    const double grid = mesh.grid();
    const auto steps = [&](int side) {  // a side in grid integers
        return static_cast<std::int64_t>(std::llround(sides[static_cast<std::size_t>(side)] * grid));
    };
    const std::int64_t a = steps(key.side_x / count), c = steps(key.side_x % count);
    const std::int64_t b = steps(key.side_y / count), d = steps(key.side_y % count);
    // as pymom.mom._relative_corners: every coordinate a difference of grid integers over the grid
    const Cell p = {0.0, 0.0, static_cast<double>(a) / grid, static_cast<double>(b) / grid};
    const Cell q = {static_cast<double>(key.dx) / grid, static_cast<double>(key.dy) / grid,
                    static_cast<double>(key.dx + c) / grid,
                    static_cast<double>(key.dy + d) / grid};
    const double* two_points = gauss.point + 2 * GaussRules::kRow;
    const double* two_weights = gauss.weight + 2 * GaussRules::kRow;

    Segment segments[kMaxSegments];
    const int segment_count = segments_of(p, q, settings.segment_tol, segments);

    Vec g_re[kPairs], g_im[kPairs], k_re(0.0), k_im(0.0);
    for (int ab = 0; ab < kPairs; ++ab) g_re[ab] = g_im[ab] = Vec(0.0);
    const Vec rho_max(kernels.rho_max);

    int filled = 0;  // sets of 4 nodes in the work space
    const auto evaluate = [&](int first) {
        for (int set = 0; set < filled; ++set) {
            const CloseWork::Nodes& nodes = work.nodes[set];
            // a distance above rho_max by rounding is taken as rho_max (step f)
            const Vec rho = stdx::min(Vec(nodes.rho, stdx::element_aligned), rho_max);
            Vec h[3][4];
            repeated_at(kernels, rho, first, h);
            for (int k = 0; k < 3; ++k) {
                for (int ab = 0; ab < kPairs; ++ab) {
                    const Vec factor(nodes.factor[k][ab], stdx::element_aligned);
                    g_re[ab] += factor * h[k][0];
                    g_im[ab] += factor * h[k][1];
                }
                const Vec factor(nodes.factor[k][0], stdx::element_aligned);
                k_re += factor * h[k][2];
                k_im += factor * h[k][3];
            }
        }
        filled = 0;
    };

    for (int n = 0; n < segment_count; ++n) {
        const Segment& s = segments[n];
        const double distance = std::abs(s.d);
        const double tau_0 = std::asinh(s.t_0 / distance), tau_1 = std::asinh(s.t_1 / distance);
        const double size = size_of(s, tau_1 - tau_0, p, q, two_points, two_weights);
        if (size < settings.drop * settings.pair_tol) continue;  // step e
        const double span = tau_1 - tau_0;
        const int panels = static_cast<int>(std::ceil(span / settings.u_max));
        const double length = span / panels;
        const double y = std::numbers::pi / length;
        const double r = y + std::sqrt(1.0 + y * y);
        const double wanted = std::ceil(std::log(std::max(size / settings.pair_tol, 1.0)) /
                                        (2.0 * std::log(r)));
        const int points = static_cast<int>(std::min(
                               std::max(wanted, static_cast<double>(settings.least)),
                               static_cast<double>(settings.most))) +
                           settings.extra;
        // a border reads H_3, H_4, H_5, a parallel piece H_2, H_3, H_4
        const int first = s.parallel ? 0 : 1;
        const double* node = gauss.point + static_cast<std::size_t>(points) * GaussRules::kRow;
        const double* weight = gauss.weight + static_cast<std::size_t>(points) * GaussRules::kRow;
        for (int panel = 0; panel < panels; ++panel) {
            const int sets = padded(points) / kLanes;
            if (filled + sets > CloseWork::kRoom) evaluate(first);
            for (int set = 0; set < sets; ++set) {
                CloseWork::Nodes& out = work.nodes[filled];
                double t[kLanes], w[kLanes];
                for (int lane = 0; lane < kLanes; ++lane) {
                    const int at = set * kLanes + lane;
                    // filling: the last node with weight 0
                    const int one = std::min(at, points - 1);
                    const double tau = tau_0 + (panel + load(node + one)) * length;
                    w[lane] = at < points ? length * load(weight + one) : 0.0;
                    t[lane] = distance * std::sinh(tau);
                    out.rho[lane] = distance * std::cosh(tau);
                }
                Vec cn[4][3][3];
                terms_of(s, Vec(t, stdx::element_aligned), p, q, two_points, two_weights, cn);
                const Vec dtau(w, stdx::element_aligned);
                for (int k = 0; k < 3; ++k) {
                    for (int ab = 0; ab < kPairs; ++ab) {
                        const Vec factor = cn[first + k][kA[ab]][kB[ab]] * dtau;
                        factor.copy_to(out.factor[k][ab], stdx::element_aligned);
                    }
                }
                ++filled;
            }
        }
        evaluate(first);
    }

    // I = sum_ab alpha_a beta_b M_ab with the weights "1" = 1 and "+x" = 1/2 + (x - x_c)/a
    double m_g[kPairs][2];
    for (int ab = 0; ab < kPairs; ++ab) {
        m_g[ab][0] = stdx::reduce(g_re[ab]);
        m_g[ab][1] = stdx::reduce(g_im[ab]);
    }
    const double a_p = p.x1 - p.x0, b_p = p.y1 - p.y0;
    const double c_q = q.x1 - q.x0, d_q = q.y1 - q.y0;
    values[0] = stdx::reduce(k_re);
    values[8] = stdx::reduce(k_im);
    for (int part = 0; part < 2; ++part) {
        const int at = part * (kIntegrals / 2);
        const double m00 = m_g[0][part], m10 = m_g[1][part], m01 = m_g[2][part];
        const double m11 = m_g[3][part], m20 = m_g[4][part], m02 = m_g[5][part];
        const double m22 = m_g[6][part];
        values[at + 1] = m00;
        values[at + 2] = 0.5 * m00 + 1.0 / a_p * m10;
        values[at + 3] = 0.5 * m00 + 1.0 / c_q * m01;
        values[at + 4] = 0.25 * m00 + 0.5 / c_q * m01 + 0.5 / a_p * m10 + 1.0 / (a_p * c_q) * m11;
        values[at + 5] = 0.5 * m00 + 1.0 / b_p * m20;
        values[at + 6] = 0.5 * m00 + 1.0 / d_q * m02;
        values[at + 7] = 0.25 * m00 + 0.5 / d_q * m02 + 0.5 / b_p * m20 + 1.0 / (b_p * d_q) * m22;
    }
}

}  // namespace pymom
