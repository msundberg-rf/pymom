// AR-062a: T in the order of the solve, and M = s T^T C T s read block by block (WP-10b; memory
// layout M8, M9; spec/algorithms/loop-unknowns.md).
#include "loops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace pymom {
namespace {

// Cuts the columns `order[0 ... count)` in two by location until `block` or fewer are left (M9).
void cut(const double* place, std::int64_t* order, std::int64_t count, std::int64_t block) {
    if (count <= block) return;
    double low[2], high[2];
    for (int axis = 0; axis < 2; ++axis) {
        low[axis] = high[axis] = place[2 * order[0] + axis];
        for (std::int64_t n = 1; n < count; ++n) {
            const double at = place[2 * order[n] + axis];
            low[axis] = std::min(low[axis], at);
            high[axis] = std::max(high[axis], at);
        }
    }
    const int axis = high[1] - low[1] > high[0] - low[0] ? 1 : 0;
    std::sort(order, order + count, [&](std::int64_t a, std::int64_t b) {
        const double u = place[2 * a + axis], v = place[2 * b + axis];
        return u < v || (u == v && a < b);
    });
    const std::int64_t first = block * (((count + block - 1) / block) / 2);
    cut(place, order, first, block);
    cut(place, order + first, count - first, block);
}

// C at the numbers inside (row, column): the lower half of the matrix holds both.
C64 at_inside(const TileMatrix& matrix, std::int64_t row, std::int64_t column) {
    if (row < column) std::swap(row, column);
    const double* data = matrix.tile(row / kTile, column / kTile) +
                         2 * (row % kTile + kTile * (column % kTile));
    return {data[0], data[1]};
}

}  // namespace

// AR-062a: the columns of T ordered by location, rows as numbers inside the matrix, ascending.
Loops::Loops(const LoopInput& input, const Numbering& numbering, int block) : block_(block) {
    const std::int64_t n = input.unknowns;
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    cut(input.place, order.data(), n, block);
    start_.assign(static_cast<std::size_t>(n) + 1, 0);
    const std::int64_t entries = n > 0 ? input.start[n] : 0;
    row_.resize(static_cast<std::size_t>(entries));
    sign_.resize(static_cast<std::size_t>(entries));
    std::vector<std::pair<std::int32_t, std::int8_t>> column;
    std::int64_t at = 0;
    for (std::int64_t j = 0; j < n; ++j) {
        const std::int64_t from = order[static_cast<std::size_t>(j)];
        column.clear();
        for (std::int64_t e = input.start[from]; e < input.start[from + 1]; ++e) {
            column.emplace_back(numbering.inside[static_cast<std::size_t>(input.row[e])],
                                input.sign[e]);
        }
        std::sort(column.begin(), column.end());
        for (const auto& [row, sign] : column) {
            row_[static_cast<std::size_t>(at)] = row;
            sign_[static_cast<std::size_t>(at)] = sign;
            ++at;
        }
        start_[static_cast<std::size_t>(j) + 1] = at;
    }
}

// AR-062a: s_i = 1 / sqrt((T^T C T)_ii).
ScaledMatrix::ScaledMatrix(const TileMatrix& matrix, const Loops& loops, int threads,
                           Status& status)
    : matrix_(&matrix), loops_(&loops), outside_(matrix.numbering().outside) {
    const std::int64_t n = loops.unknowns();
    scale_.assign(static_cast<std::size_t>(n), C64(1.0));
    std::atomic<std::int64_t> next{0};
    constexpr std::int64_t kRun = 64;  // columns handed out together
    const int team = static_cast<int>(
        std::min<std::int64_t>(std::max(threads, 1), std::max<std::int64_t>((n + kRun - 1) / kRun, 1)));
    run_team(team, [&](int) {
        for (std::int64_t first = next.fetch_add(kRun); first < n && !status.failed();
             first = next.fetch_add(kRun)) {
            for (std::int64_t i = first; i < std::min(first + kRun, n); ++i) {
                const auto rows = loops_->rows(i);
                const std::int8_t* signs = loops_->signs(i);
                C64 sum = 0.0;
                for (std::size_t a = 0; a < rows.size(); ++a) {
                    for (std::size_t b = 0; b < rows.size(); ++b) {
                        sum += static_cast<double>(signs[a] * signs[b]) *
                               at_inside(*matrix_, rows[a], rows[b]);
                    }
                }
                if (!(std::isfinite(sum.real()) && std::isfinite(sum.imag())) || sum == C64(0.0)) {
                    status.set(Error::singular, 1, mesh_unknown(i));
                    return;
                }
                scale_[static_cast<std::size_t>(i)] = C64(1.0) / std::sqrt(sum);
            }
        }
    });
}

// AR-062a: block (i, j) of M.
void ScaledMatrix::read(std::int64_t i, std::int64_t j, C64* to, std::int64_t step,
                        Work& work) const {
    const std::int64_t n = unknowns(), b = block();
    const std::int64_t i0 = i * b, ni = std::min(b, n - i0);
    const std::int64_t j0 = j * b, nj = std::min(b, n - j0);
    const auto collect = [&](std::int64_t first, std::int64_t count, std::vector<std::int32_t>& list,
                             std::vector<std::int32_t>& place) {
        list.clear();
        for (std::int64_t k = first; k < first + count; ++k) {
            const auto rows = loops_->rows(k);
            list.insert(list.end(), rows.begin(), rows.end());
        }
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        place.clear();
        for (std::int64_t k = first; k < first + count; ++k) {
            for (const std::int32_t row : loops_->rows(k)) {
                place.push_back(static_cast<std::int32_t>(
                    std::lower_bound(list.begin(), list.end(), row) - list.begin()));
            }
        }
    };
    collect(i0, ni, work.rows, work.place_row);
    collect(j0, nj, work.columns, work.place_column);
    const std::size_t rows = work.rows.size(), columns = work.columns.size();
    work.gathered.resize(rows * columns);
    // C at the rows and columns that occur, tile by tile
    std::size_t column_end = 0, row_end = 0;
    for (std::size_t c = 0; c < columns; c = column_end) {
        const std::int64_t column_tile = work.columns[c] / kTile;
        column_end = c + 1;
        while (column_end < columns && work.columns[column_end] / kTile == column_tile) ++column_end;
        for (std::size_t r = 0; r < rows; r = row_end) {
            const std::int64_t row_tile = work.rows[r] / kTile;
            row_end = r + 1;
            while (row_end < rows && work.rows[row_end] / kTile == row_tile) ++row_end;
            const bool lower = row_tile >= column_tile;
            const double* data = lower ? matrix_->tile(row_tile, column_tile)
                                       : matrix_->tile(column_tile, row_tile);
            for (std::size_t q = c; q < column_end; ++q) {
                const std::int64_t column = work.columns[q] % kTile;
                for (std::size_t p = r; p < row_end; ++p) {
                    const std::int64_t row = work.rows[p] % kTile;
                    const double* at =
                        data + 2 * (lower ? row + kTile * column : column + kTile * row);
                    work.gathered[p + rows * q] = {at[0], at[1]};
                }
            }
        }
    }
    // half = C T_j, then T_i^T half
    work.half.assign(rows * static_cast<std::size_t>(nj), C64(0.0));
    std::size_t entry = 0;
    for (std::int64_t k = 0; k < nj; ++k) {
        const std::size_t count = loops_->rows(j0 + k).size();
        const std::int8_t* signs = loops_->signs(j0 + k);
        C64* out = work.half.data() + rows * static_cast<std::size_t>(k);
        for (std::size_t e = 0; e < count; ++e, ++entry) {
            const C64* from =
                work.gathered.data() + rows * static_cast<std::size_t>(work.place_column[entry]);
            const double sign = signs[e];
            for (std::size_t r = 0; r < rows; ++r) out[r] += sign * from[r];
        }
    }
    for (std::int64_t k = 0; k < nj; ++k) {
        const C64* from = work.half.data() + rows * static_cast<std::size_t>(k);
        const C64 right = scale_[static_cast<std::size_t>(j0 + k)];
        std::size_t at = 0;
        for (std::int64_t h = 0; h < ni; ++h) {
            const std::size_t count = loops_->rows(i0 + h).size();
            const std::int8_t* signs = loops_->signs(i0 + h);
            C64 sum = 0.0;
            for (std::size_t e = 0; e < count; ++e, ++at) {
                sum += static_cast<double>(signs[e]) *
                       from[static_cast<std::size_t>(work.place_row[at])];
            }
            to[h + step * k] = (scale_[static_cast<std::size_t>(i0 + h)] * sum) * right;
        }
    }
}

// AR-062a: y = M x.
void ScaledMatrix::multiply(Columns<const C64> x, Columns<C64> y, int threads) const {
    const std::int64_t n = unknowns();
    const auto size = static_cast<std::size_t>(n * x.columns);
    if (size == 0) return;
    std::vector<C64> u(size, C64(0.0)), v(size);
    for (std::int64_t c = 0; c < x.columns; ++c) {
        C64* out = u.data() + n * c;
        for (std::int64_t j = 0; j < n; ++j) {
            const C64 value = scale_[static_cast<std::size_t>(j)] * x(j, c);
            const auto rows = loops_->rows(j);
            const std::int8_t* signs = loops_->signs(j);
            for (std::size_t e = 0; e < rows.size(); ++e) {
                out[outside_[static_cast<std::size_t>(rows[e])]] +=
                    static_cast<double>(signs[e]) * value;
            }
        }
    }
    matrix_->multiply({u.data(), n, x.columns, n}, {v.data(), n, x.columns, n}, threads);
    for (std::int64_t c = 0; c < x.columns; ++c) {
        const C64* from = v.data() + n * c;
        for (std::int64_t j = 0; j < n; ++j) {
            const auto rows = loops_->rows(j);
            const std::int8_t* signs = loops_->signs(j);
            C64 sum = 0.0;
            for (std::size_t e = 0; e < rows.size(); ++e) {
                sum += static_cast<double>(signs[e]) *
                       from[outside_[static_cast<std::size_t>(rows[e])]];
            }
            y(j, c) = scale_[static_cast<std::size_t>(j)] * sum;
        }
    }
}

// AR-062a: s T^T b.
void ScaledMatrix::to_solve(Columns<const C64> b, Columns<C64> inside) const {
    const std::int64_t n = unknowns();
    for (std::int64_t c = 0; c < b.columns; ++c) {
        for (std::int64_t j = 0; j < n; ++j) {
            const auto rows = loops_->rows(j);
            const std::int8_t* signs = loops_->signs(j);
            C64 sum = 0.0;
            for (std::size_t e = 0; e < rows.size(); ++e) {
                sum += static_cast<double>(signs[e]) *
                       b(outside_[static_cast<std::size_t>(rows[e])], c);
            }
            inside(j, c) = scale_[static_cast<std::size_t>(j)] * sum;
        }
    }
}

// AR-062a: T s x.
void ScaledMatrix::from_solve(Columns<const C64> inside, Columns<C64> x) const {
    const std::int64_t n = unknowns();
    for (std::int64_t c = 0; c < inside.columns; ++c) {
        for (std::int64_t i = 0; i < n; ++i) x(i, c) = 0.0;
        for (std::int64_t j = 0; j < n; ++j) {
            const C64 value = scale_[static_cast<std::size_t>(j)] * inside(j, c);
            const auto rows = loops_->rows(j);
            const std::int8_t* signs = loops_->signs(j);
            for (std::size_t e = 0; e < rows.size(); ++e) {
                x(outside_[static_cast<std::size_t>(rows[e])], c) +=
                    static_cast<double>(signs[e]) * value;
            }
        }
    }
}

}  // namespace pymom
