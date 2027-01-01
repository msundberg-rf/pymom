// Corrections with the exact matrix (GCR) from the compressed factors (WP-10b, D166;
// spec/algorithms/compressed-solve.md Sec. 4), and the 1-norm of C for the condition estimate.
#include "refine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pymom {
namespace {

// The 2-norm without overflow or underflow of the squares.
double norm(const C64* v, std::int64_t n) {
    double largest = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const double a = std::max(std::abs(v[i].real()), std::abs(v[i].imag()));
        if (std::isnan(a)) return a;
        if (a > largest) largest = a;
    }
    if (largest == 0.0 || !std::isfinite(largest)) return largest;
    double sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) sum += std::norm(v[i] / largest);
    return largest * std::sqrt(sum);
}

C64 dot(const C64* a, const C64* b, std::int64_t n) {  // a^H b
    C64 sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) sum += std::conj(a[i]) * b[i];
    return sum;
}

bool finite(const C64* v, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(v[i].real()) || !std::isfinite(v[i].imag())) return false;
    }
    return true;
}

}  // namespace

// D166: corrections until Z no longer changes.
RefineReport refine(const TileMatrix& matrix, const ScaledMatrix& scaled,
                    const CompressedFactors& factors, const RefineSettings& settings,
                    Columns<const C64> b, Columns<C64> x, const C64* direct, C64* z,
                    Status& status) {
    RefineReport report;
    try {
        const std::int64_t n = scaled.unknowns(), k = b.columns;
        report.residual.assign(static_cast<std::size_t>(k), 0.0);
        if (k == 0) {
            report.reached = true;
            return report;
        }
        const auto size = static_cast<std::size_t>(n * k);
        std::vector<C64> bhat(size), y(size, C64(0.0)), r(size), d(size), q(size);
        scaled.to_solve(b, {bhat.data(), n, k, n});
        r = bhat;
        std::vector<double> size_b(static_cast<std::size_t>(k));
        bool all_zero = true;
        for (std::int64_t c = 0; c < k; ++c) {
            size_b[static_cast<std::size_t>(c)] = norm(bhat.data() + n * c, n);
            all_zero = all_zero && size_b[static_cast<std::size_t>(c)] == 0.0;
        }
        struct Step {
            std::vector<C64> q, d;
        };
        std::vector<std::vector<Step>> history(static_cast<std::size_t>(k));
        const auto failed = [&] { status.set(Error::singular, 3, scaled.mesh_unknown(0)); };

        // One GCR step of every column; true if a column made one.
        const auto step = [&]() -> bool {
            factors.solve({r.data(), n, k, n}, {d.data(), n, k, n}, settings.threads);
            if (!finite(d.data(), size)) {
                failed();
                return false;
            }
            scaled.multiply({d.data(), n, k, n}, {q.data(), n, k, n}, settings.threads);
            if (!finite(q.data(), size)) {
                failed();
                return false;
            }
            bool made = false;
            for (std::int64_t c = 0; c < k; ++c) {
                C64* rc = r.data() + n * c;
                C64* qc = q.data() + n * c;
                C64* dc = d.data() + n * c;
                C64* yc = y.data() + n * c;
                if (norm(rc, n) == 0.0) continue;
                const double before = norm(qc, n);
                for (int pass = 0; pass < 2; ++pass) {
                    for (const Step& old : history[static_cast<std::size_t>(c)]) {
                        const C64 h = dot(old.q.data(), qc, n);
                        for (std::int64_t i = 0; i < n; ++i) {
                            qc[i] -= h * old.q[static_cast<std::size_t>(i)];
                            dc[i] -= h * old.d[static_cast<std::size_t>(i)];
                        }
                    }
                }
                const double after = norm(qc, n);
                if (!(after > 1e-14 * before)) continue;  // the direction vanishes
                for (std::int64_t i = 0; i < n; ++i) {
                    qc[i] /= after;
                    dc[i] /= after;
                }
                const C64 alpha = dot(qc, rc, n);
                for (std::int64_t i = 0; i < n; ++i) {
                    yc[i] += alpha * dc[i];
                    rc[i] -= alpha * qc[i];
                }
                history[static_cast<std::size_t>(c)].push_back(
                    {std::vector<C64>(qc, qc + n), std::vector<C64>(dc, dc + n)});
                made = true;
            }
            return made;
        };

        const bool ports = z != nullptr;
        const auto residual_inside = [&] {
            double largest = 0.0;
            for (std::int64_t c = 0; c < k; ++c) {
                const double size_c = size_b[static_cast<std::size_t>(c)];
                if (size_c > 0.0) largest = std::max(largest, norm(r.data() + n * c, n) / size_c);
            }
            return largest;
        };
        // z = bhat^T y + y^T r (the product formula with C x = b - r), made symmetric
        const auto current_z = [&] {
            std::vector<C64> raw(static_cast<std::size_t>(k * k));
            for (std::int64_t i = 0; i < k; ++i) {
                for (std::int64_t j = 0; j < k; ++j) {
                    C64 sum = 0.0;
                    for (std::int64_t m = 0; m < n; ++m) {
                        sum += bhat[static_cast<std::size_t>(m + n * i)] *
                                   y[static_cast<std::size_t>(m + n * j)] +
                               y[static_cast<std::size_t>(m + n * i)] *
                                   r[static_cast<std::size_t>(m + n * j)];
                    }
                    raw[static_cast<std::size_t>(i + k * j)] = sum;
                }
            }
            std::vector<C64> out(raw.size());
            for (std::int64_t i = 0; i < k; ++i) {
                for (std::int64_t j = 0; j < k; ++j) {
                    out[static_cast<std::size_t>(i + k * j)] =
                        0.5 * (raw[static_cast<std::size_t>(i + k * j)] +
                               raw[static_cast<std::size_t>(j + k * i)]);
                }
            }
            return out;
        };

        step();
        if (status.failed()) return report;
        std::vector<C64> last;
        double previous = 0.0;
        if (ports) {
            last = current_z();
            report.reached = all_zero;
        } else {
            previous = residual_inside();
            report.reached = previous <= settings.goal_residual;
        }
        int bad = 0;
        for (int correction = 1; correction <= settings.most && !report.reached; ++correction) {
            const bool made = step();
            if (status.failed()) return report;
            if (!made) {
                // nothing left to correct only if every residual is 0
                double left = 0.0;
                for (std::int64_t c = 0; c < k; ++c) left = std::max(left, norm(r.data() + n * c, n));
                report.reached = ports && left == 0.0;
                break;
            }
            report.corrections = correction;
            double value = 0.0;
            if (ports) {
                std::vector<C64> now = current_z();
                double change = 0.0, whole = 0.0;
                for (std::int64_t i = 0; i < k * k; ++i) {
                    const auto at = static_cast<std::size_t>(i);
                    change = std::max(change, std::abs(now[at] - last[at]));
                    whole = std::max(whole,
                                     std::abs((direct != nullptr ? direct[i] : C64(0.0)) - now[at]));
                }
                value = whole > 0.0 ? change / whole : 0.0;
                last = std::move(now);
            } else {
                value = residual_inside();
            }
            report.change.push_back(value);
            if (value <= (ports ? settings.goal_z : settings.goal_residual)) {
                report.reached = true;
                break;
            }
            // two corrections one after the other that do not halve it
            if (!ports || correction >= 2) {
                bad = value > 0.5 * previous ? bad + 1 : 0;
                if (bad >= 2) break;
            }
            previous = value;
        }

        scaled.from_solve({y.data(), n, k, n}, x);
        std::vector<C64> solution(size), product_c(size), right(size);
        for (std::int64_t c = 0; c < k; ++c) {
            for (std::int64_t i = 0; i < n; ++i) {
                solution[static_cast<std::size_t>(i + n * c)] = x(i, c);
                right[static_cast<std::size_t>(i + n * c)] = b(i, c);
            }
        }
        if (!finite(solution.data(), size)) {
            failed();
            return report;
        }
        matrix.multiply({solution.data(), n, k, n}, {product_c.data(), n, k, n}, settings.threads);
        for (std::int64_t c = 0; c < k; ++c) {
            std::vector<C64> rest(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i) {
                const auto at = static_cast<std::size_t>(i + n * c);
                rest[static_cast<std::size_t>(i)] = right[at] - product_c[at];
            }
            const double of_b = norm(right.data() + n * c, n);
            const double of_rest = norm(rest.data(), n);
            report.residual[static_cast<std::size_t>(c)] = of_b > 0.0 ? of_rest / of_b : of_rest;
        }
        // the z of the stop rule: formed again from x and C x it loses digits at low frequency,
        // where the charges cancel only in the scaled system
        if (ports) std::copy(last.begin(), last.end(), z);
    } catch (const std::bad_alloc&) {
        status.set(Error::no_memory);
    } catch (...) {
        status.set(Error::internal);
    }
    return report;
}

// D166: the largest sum of |C_ij| over a column.
double one_norm(const TileMatrix& matrix, int threads) {
    const std::int64_t n = matrix.unknowns(), tiles = matrix.tile_rows();
    if (n == 0) return 0.0;
    const int team = static_cast<int>(std::min<std::int64_t>(std::max(threads, 1), tiles));
    std::vector<std::vector<double>> sums(static_cast<std::size_t>(team),
                                          std::vector<double>(static_cast<std::size_t>(n), 0.0));
    std::atomic<std::int64_t> next{0};
    run_team(team, [&](int id) {
        double* sum = sums[static_cast<std::size_t>(id)].data();
        for (std::int64_t row = next.fetch_add(1); row < tiles; row = next.fetch_add(1)) {
            for (std::int64_t column = 0; column <= row; ++column) {
                const double* data = matrix.tile(row, column);
                const std::int64_t rows = std::min<std::int64_t>(kTile, n - row * kTile);
                const std::int64_t columns = std::min<std::int64_t>(kTile, n - column * kTile);
                for (std::int64_t j = 0; j < columns; ++j) {
                    for (std::int64_t i = 0; i < rows; ++i) {
                        const double* at = data + 2 * (i + kTile * j);
                        const double size = std::hypot(at[0], at[1]);
                        sum[column * kTile + j] += size;
                        if (row != column) sum[row * kTile + i] += size;
                    }
                }
            }
        }
    });
    double largest = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (const auto& one : sums) sum += one[static_cast<std::size_t>(i)];
        largest = std::max(largest, sum);
    }
    return largest;
}

}  // namespace pymom
