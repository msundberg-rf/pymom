// Far cell pairs of two blocks by the few distances (AD-127c), and their sum over the sides
// (AD-126). Memory layout Sec. 3 (Pair, Group, BlockIntegrals), F2 to F6.
#include "far.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace pymom {
namespace {

namespace stdx = std::experimental;

double load(const double* address) {  // a number of a table, which may start at any address
    double value;
    std::memcpy(&value, address, sizeof value);
    return value;
}

Vec read(const double* address) { return Vec(address, stdx::element_aligned); }
void write(const Vec& value, double* address) { value.copy_to(address, stdx::element_aligned); }

// AD-145c: the piece that holds x: the last one whose start is <= x (mom-assembly.md Sec. 5.5
// step 7).
int piece_of(const double* start, int pieces, double x) {
    int first = 0, last = pieces;  // start[first] <= x, the answer lies in [first, last)
    while (last - first > 1) {
        const int middle = (first + last) / 2;
        if (load(start + middle) <= x) first = middle;
        else last = middle;
    }
    return first;
}

// Points m needed by a pair of one side class at the distance gap (AD-127c): 2 + the limits above
// it. The distance is rounded down to single precision, which counts as the comparison in double.
int points_of(const float* limit, int steps, double gap) {
    float single = static_cast<float>(gap);
    if (static_cast<double>(single) > gap) {
        single = std::nextafterf(single, -std::numeric_limits<float>::infinity());
    }
    const __m256 at = _mm256_set1_ps(single);
    int count = 0;
    for (int e = 0; e < steps; e += 8) {
        const __m256 above = _mm256_cmp_ps(_mm256_loadu_ps(limit + e), at, _CMP_GT_OQ);
        count += std::popcount(static_cast<unsigned>(_mm256_movemask_ps(above)));
    }
    return 2 + count;
}

// AD-127c: Horner in x = scaled for the four kernel values on one piece: 8 registers side by
// side (F3); places is a multiple of 32, the last of them may lie in the room kGap.
void horner(const double* far, int powers, int piece, const double* scaled, int places,
            double (*out)[Group::kPlaces]) {
    const double* coefficient = far + static_cast<std::size_t>(piece) * powers * 4;
    for (int value = 0; value < 4; ++value) {
        for (int place = 0; place < places; place += 8 * kLanes) {
            Vec x[8], sum[8];
            const Vec top(load(coefficient + 4 * (powers - 1) + value));
            for (int a = 0; a < 8; ++a) {
                x[a] = read(scaled + place + a * kLanes);
                sum[a] = top;
            }
            for (int power = powers - 2; power >= 0; --power) {
                const Vec next(load(coefficient + 4 * power + value));
                for (int a = 0; a < 8; ++a) sum[a] = sum[a] * x[a] + next;
            }
            for (int a = 0; a < 8; ++a) write(sum[a], out[value] + place + a * kLanes);
        }
    }
}

// AD-127c: x = -1 ... 1 on a piece, as pymom.tables forms it
void scale(const LevelPair& kernels, int piece, int places, const double* rho, double* scaled) {
    const double start = load(kernels.start + piece), end = load(kernels.end + piece);
    const Vec sum(start), top(end), width(end - start);
    for (int place = 0; place < places; place += kLanes) {
        write((2.0 * read(rho + place) - sum - top) / width, scaled + place);
    }
}

}  // namespace

// AD-126 (which pairs are close). 3-D distance of two cells, squared.
[[gnu::noinline]] double close_gap2(const Cells& a, int i, const Cells& b, int j, double dz) {
    const double gap_x = std::max(std::max(a.x0[i], b.x0[j]) - std::min(a.x1[i], b.x1[j]), 0.0);
    const double gap_y = std::max(std::max(a.y0[i], b.y0[j]) - std::min(a.y1[i], b.y1[j]), 0.0);
    return gap_x * gap_x + gap_y * gap_y + dz * dz;
}

// AD-127c: the numbers of points and the pieces of the far pairs; BORDER_GAP (D135) and kTie (D150)
// decide which pairs are close.
Counts classify(const Mesh& mesh, const LevelPair& kernels, const Limits& limits, int block_p,
                int block_q, Pair* far, ClosePair* close) {
    const Cells& a = mesh.cells(block_p);
    const Cells& b = mesh.cells(block_q);
    const BlockInfo& info_p = mesh.info(block_p);
    const BlockInfo& info_q = mesh.info(block_q);
    const int sides = static_cast<int>(mesh.sides().size());
    const double grid = mesh.grid();
    const int steps = limits.steps();
    Counts counts;
    for (int p = 0; p < info_p.count; ++p) {
        const std::int64_t* at_p = mesh.corners(info_p.first + p);
        for (int q = block_p == block_q ? p : 0; q < info_q.count; ++q) {
            const double gap2 = close_gap2(a, p, b, q, kernels.dz);
            if (is_close(gap2, std::max(a.diagonal2[p], b.diagonal2[q]))) {
                close[counts.close++] = {static_cast<std::uint8_t>(p), static_cast<std::uint8_t>(q)};
                continue;
            }
            const std::int64_t* at_q = mesh.corners(info_q.first + q);
            Pair& pair = far[counts.far++];
            pair.x0 = static_cast<double>(at_q[0] - at_p[0]) / grid;
            pair.y0 = static_cast<double>(at_q[1] - at_p[1]) / grid;
            pair.rule_x = a.side_x[p] * sides + b.side_x[q];
            pair.rule_y = a.side_y[p] * sides + b.side_y[q];
            const double gap = std::sqrt(gap2);
            pair.points_x = static_cast<std::uint8_t>(points_of(limits.of(pair.rule_x), steps, gap));
            pair.points_y = static_cast<std::uint8_t>(points_of(limits.of(pair.rule_y), steps, gap));
            // the least and the largest lateral distance of the two cells, widened against rounding
            // (as pymom.mom._far_groups)
            double least2 = 0.0, largest2 = 0.0;
            for (int axis = 0; axis < 2; ++axis) {
                const std::int64_t apart = std::max<std::int64_t>(
                    std::max(at_p[axis], at_q[axis]) - std::min(at_p[axis + 2], at_q[axis + 2]), 0);
                const std::int64_t reach =
                    std::max(at_p[axis + 2] - at_q[axis], at_q[axis + 2] - at_p[axis]);
                const double x = static_cast<double>(apart) / grid;
                const double y = static_cast<double>(reach) / grid;
                least2 += x * x;
                largest2 += y * y;
            }
            pair.first_piece = static_cast<std::uint8_t>(
                piece_of(kernels.start, kernels.pieces, std::sqrt(least2) * (1.0 - kTie)));
            pair.last_piece = static_cast<std::uint8_t>(
                piece_of(kernels.start, kernels.pieces, std::sqrt(largest2) * (1.0 + kTie)));
            pair.p = static_cast<std::uint16_t>(p);
            pair.q = static_cast<std::uint16_t>(q);
        }
    }
    return counts;
}

// AD-127c (order of the groups, F2).
void sort_pairs(const Pair* pairs, int count, int pieces, std::int32_t* counters, Pair* spare,
                Pair* sorted) {
    const auto pass = [&](const Pair* from, Pair* to, int keys, auto&& key) {
        std::memset(counters, 0, static_cast<std::size_t>(keys + 1) * sizeof *counters);
        for (int n = 0; n < count; ++n) ++counters[key(from[n]) + 1];
        for (int n = 1; n <= keys; ++n) counters[n] += counters[n - 1];
        for (int n = 0; n < count; ++n) to[counters[key(from[n])]++] = from[n];
    };
    constexpr int kPoints = kMaxPoints + 1;
    pass(pairs, spare, kPoints * kPoints,
         [](const Pair& one) { return one.points_x * kPoints + one.points_y; });
    pass(spare, sorted, pieces * pieces,
         [pieces](const Pair& one) { return one.first_piece * pieces + one.last_piece; });
}

// AD-127c (the points and weights of a group, F4).
void load_group(const Pair* pairs, int used, const Rules& rules, Group& group) {
    const int filled = padded(used);
    for (int lane = 0; lane < filled; lane += kLanes) {
        const Pair* four[kLanes];
        for (int t = 0; t < kLanes; ++t) {
            four[t] = pairs + std::min(lane + t, used - 1);
            group.x0[lane + t] = four[t]->x0;
            group.y0[lane + t] = four[t]->y0;
        }
        for (int axis = 0; axis < 2; ++axis) {
            auto& out = axis == 0 ? group.x : group.y;
            const int points = axis == 0 ? pairs->points_x : pairs->points_y;
            const int rows = padded(points);
            const double* rule[kLanes];
            for (int t = 0; t < kLanes; ++t) {
                rule[t] = rules.of(points, axis == 0 ? four[t]->rule_x : four[t]->rule_y);
            }
            for (int row = 0; row < 5; ++row) {
                for (int i = 0; i < rows; i += kLanes) {
                    const int at = row * rows + i;
                    const __m256d a = _mm256_loadu_pd(rule[0] + at);
                    const __m256d b = _mm256_loadu_pd(rule[1] + at);
                    const __m256d c = _mm256_loadu_pd(rule[2] + at);
                    const __m256d d = _mm256_loadu_pd(rule[3] + at);
                    const __m256d ab_low = _mm256_unpacklo_pd(a, b);
                    const __m256d ab_high = _mm256_unpackhi_pd(a, b);
                    const __m256d cd_low = _mm256_unpacklo_pd(c, d);
                    const __m256d cd_high = _mm256_unpackhi_pd(c, d);
                    _mm256_store_pd(out[i + 0][row] + lane,
                                    _mm256_permute2f128_pd(ab_low, cd_low, 0x20));
                    _mm256_store_pd(out[i + 1][row] + lane,
                                    _mm256_permute2f128_pd(ab_high, cd_high, 0x20));
                    _mm256_store_pd(out[i + 2][row] + lane,
                                    _mm256_permute2f128_pd(ab_low, cd_low, 0x31));
                    _mm256_store_pd(out[i + 3][row] + lane,
                                    _mm256_permute2f128_pd(ab_high, cd_high, 0x31));
                }
            }
        }
    }
}

// AD-127c: the 16 integrals of a group, sum over y first, then over x (O1).
void evaluate_group(const LevelPair& kernels, int points_x, int points_y, int first_piece,
                    int last_piece, int used, Group& group) {
    const int filled = padded(used);
    const int places = points_y * filled;
    const int rounded = (places + 8 * kLanes - 1) / (8 * kLanes) * (8 * kLanes);
    for (int integral = 0; integral < kIntegrals; ++integral) {
        for (int lane = 0; lane < filled; lane += kLanes) {
            write(Vec(0.0), group.result[integral] + lane);
        }
    }
    for (int i = 0; i < points_x; ++i) {
        for (int j = 0; j < points_y; ++j) {
            for (int lane = 0; lane < filled; lane += kLanes) {
                const Vec dx = read(group.x0 + lane) + read(group.x[i][0] + lane);
                const Vec dy = read(group.y0 + lane) + read(group.y[j][0] + lane);
                const Vec rho = stdx::sqrt(dx * dx + dy * dy);
                write(rho, group.rho + j * filled + lane);
            }
        }
        for (int place = places; place < rounded; ++place) group.rho[place] = group.rho[places - 1];
        for (int place = 0; place < places; place += kLanes) {
            write(kernels.over_rho ? Vec(1.0) / read(group.rho + place) : Vec(1.0),
                  group.over_rho + place);
        }
        scale(kernels, first_piece, rounded, group.rho, group.scaled);
        horner(kernels.far, kernels.far_powers, first_piece, group.scaled, rounded, group.value);
        for (int piece = first_piece + 1; piece <= last_piece; ++piece) {
            scale(kernels, piece, rounded, group.rho, group.scaled);
            horner(kernels.far, kernels.far_powers, piece, group.scaled, rounded, group.second);
            const __m256d start = _mm256_set1_pd(load(kernels.start + piece));
            for (int value = 0; value < 4; ++value) {
                for (int place = 0; place < places; place += kLanes) {
                    const __m256d there = _mm256_cmp_pd(_mm256_load_pd(group.rho + place), start,
                                                        _CMP_GE_OQ);
                    _mm256_store_pd(group.value[value] + place,
                                    _mm256_blendv_pd(_mm256_load_pd(group.value[value] + place),
                                                     _mm256_load_pd(group.second[value] + place),
                                                     there));
                }
            }
        }
        for (int lane = 0; lane < filled; lane += kLanes) {
            // sums over j (y): of K with the weight (1, 1), of G with the four weights
            Vec k_re = 0.0, k_im = 0.0;
            Vec g_re[4] = {0.0, 0.0, 0.0, 0.0}, g_im[4] = {0.0, 0.0, 0.0, 0.0};
            for (int j = 0; j < points_y; ++j) {
                const int place = j * filled + lane;
                const Vec over = read(group.over_rho + place);
                const Vec one = read(group.y[j][1] + lane);
                k_re += one * (read(group.value[0] + place) * over);
                k_im += one * (read(group.value[1] + place) * over);
                const Vec re = read(group.value[2] + place) * over;
                const Vec im = read(group.value[3] + place) * over;
                for (int w = 0; w < 4; ++w) {
                    const Vec weight = read(group.y[j][1 + w] + lane);
                    g_re[w] += weight * re;
                    g_im[w] += weight * im;
                }
            }
            // then over i (x): K(1,1) G(1,1) G(u,1) G(1,u') G(u,u') G(v,1) G(1,v') G(v,v')
            const auto add = [&](int integral, const Vec& weight, const Vec& sum) {
                double* out = group.result[integral] + lane;
                write(read(out) + weight * sum, out);
            };
            const Vec x_1 = read(group.x[i][1] + lane);
            add(0, x_1, k_re);
            add(8, x_1, k_im);
            for (int w = 0; w < 4; ++w) {
                const Vec x_w = read(group.x[i][1 + w] + lane);
                add(1 + w, x_w, g_re[0]);
                add(9 + w, x_w, g_im[0]);
            }
            for (int w = 1; w < 4; ++w) {
                add(4 + w, x_1, g_re[w]);
                add(12 + w, x_1, g_im[w]);
            }
        }
    }
}

// AD-127c (F5).
void store_group(const Pair* pairs, int used, const Group& group, BlockIntegrals& integrals) {
    for (int k = 0; k < used; ++k) {
        for (int integral = 0; integral < kIntegrals; ++integral) {
            integrals.of[pairs[k].p][integral][pairs[k].q] = group.result[integral][k];
        }
    }
}

// AD-126: a + v of the unknowns of two blocks from the integrals of their cell pairs (F6):
// C = j (omega mu_0 A - Phi/(omega eps_0)). A side without an unknown is skipped, not multiplied by
// 0, because 0 nan is nan.
void sum_sides(const Mesh& mesh, int block_p, int block_q, const BlockIntegrals& integrals,
               Factors factors, double* small) {
    const Cells& a = mesh.cells(block_p);
    const Cells& b = mesh.cells(block_q);
    const BlockInfo& info_p = mesh.info(block_p);
    const BlockInfo& info_q = mesh.info(block_q);
    const int columns = info_q.unknown_count;
    std::memset(small, 0,
                2 * static_cast<std::size_t>(info_p.unknown_count) *
                    static_cast<std::size_t>(columns) * sizeof(double));
    alignas(kLine) double re[kSides][kBlock], im[kSides][kBlock];
    for (int p = 0; p < info_p.count; ++p) {
        const auto& of = integrals.of[p];
        for (int side_p = 0; side_p < kSides; ++side_p) {
            const int row = a.local[side_p][p];
            if (row < 0) continue;
            const bool along_x = side_p < 2;
            const bool first = side_p % 2 == 0;  // weight u (or v); else 1 - u
            const Vec g_p(factors.omega_mu * a.g[side_p][p]);
            const Vec s_p(factors.over_omega_eps * a.s[side_p][p]);
            // places of G(1,1), G(u,1), G(1,u'), G(u,u') (or v) in the order of the integrals
            const int place[4] = {1, along_x ? 2 : 5, along_x ? 3 : 6, along_x ? 4 : 7};
            for (int q = 0; q < info_q.count; q += kLanes) {
                for (int part = 0; part < 2; ++part) {
                    const int at = part * (kIntegrals / 2);
                    const Vec k = read(of[at + 0] + q);
                    Vec with_one, with_u;  // I(t_p, 1), I(t_p, u')
                    if (first) {
                        with_one = read(of[at + place[1]] + q);
                        with_u = read(of[at + place[3]] + q);
                    } else {
                        with_one = read(of[at + place[0]] + q) - read(of[at + place[1]] + q);
                        with_u = read(of[at + place[2]] + q) - read(of[at + place[3]] + q);
                    }
                    for (int side_q = 0; side_q < kSides; ++side_q) {
                        Vec value = -(s_p * read(b.s[side_q] + q) * k);
                        if ((side_q < 2) == along_x) {
                            const Vec w = side_q % 2 == 0 ? with_u : with_one - with_u;
                            value += g_p * read(b.g[side_q] + q) * w;
                        }
                        // j (re + j im) = -im + j re
                        if (part == 0) write(value, im[side_q] + q);
                        else write(-value, re[side_q] + q);
                    }
                }
            }
            double* line = small + 2 * static_cast<std::size_t>(row) * columns;
            for (int q = 0; q < info_q.count; ++q) {
                for (int side_q = 0; side_q < kSides; ++side_q) {
                    const int column = b.local[side_q][q];
                    if (column < 0) continue;
                    line[2 * column] += re[side_q][q];
                    line[2 * column + 1] += im[side_q][q];
                }
            }
        }
    }
}

}  // namespace pymom
