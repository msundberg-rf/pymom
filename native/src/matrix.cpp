// The matrix C = F + F^T of a + v (AD-126), its lower half in tiles (memory-layout.md Sec. 4).
#include "matrix.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>

namespace pymom {
namespace {

// [rows of the tile][columns] in the order of TileMatrix::tile
std::size_t at(std::int64_t row_in_tile, std::int64_t column_in_tile) {
    return 2 * static_cast<std::size_t>(row_in_tile + kTile * column_in_tile);
}

// The end of the run of an ascending list, from `first`, whose entries lie in one tile row.
std::size_t run_end(std::span<const std::int32_t> numbers, std::size_t first) {
    const std::int64_t tile = numbers[first] / kTile;
    std::size_t last = first + 1;
    while (last < numbers.size() && numbers[last] / kTile == tile) ++last;
    return last;
}

}  // namespace

// AD-126: the tiles of the lower half.
TileMatrix::TileMatrix(std::shared_ptr<const Numbering> numbering)
    : numbering_(std::move(numbering)) {
    unknowns_ = static_cast<std::int64_t>(numbering_->inside.size());
    tile_rows_ = (unknowns_ + kTile - 1) / kTile;
    const std::size_t tiles = tile_rows_ > 0 ? place(tile_rows_, 0) : 0;
    bytes_ = tiles * kTileNumbers * sizeof(double);
    locks_ = std::make_unique<std::mutex[]>(tiles);
    if (bytes_ > 0) {
        void* memory =
            ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (memory == MAP_FAILED) throw std::bad_alloc();
        data_ = static_cast<double*>(memory);
    }
}

TileMatrix::~TileMatrix() {
    if (data_ != nullptr) ::munmap(data_, bytes_);
}

// M6: zeroed by all threads.
void TileMatrix::clear(int threads) {
    const std::size_t tiles = tile_rows_ > 0 ? place(tile_rows_, 0) : 0;
    std::atomic<std::size_t> next{0};
    run_team(static_cast<int>(std::min<std::size_t>(threads, std::max<std::size_t>(tiles, 1))),
             [&](int) {
                 for (std::size_t tile = next.fetch_add(1); tile < tiles;
                      tile = next.fetch_add(1)) {
                     std::memset(data_ + tile * kTileNumbers, 0, kTileNumbers * sizeof(double));
                 }
             });
}

// AD-126: the small tile F and its transpose, only the lower half (M4).
void TileMatrix::add(std::span<const std::int32_t> rows, std::span<const std::int32_t> columns,
                     const double* small) {
    const std::size_t width = columns.size();
    std::size_t row_end = 0, column_end = 0;
    for (std::size_t row = 0; row < rows.size(); row = row_end) {
        row_end = run_end(rows, row);
        const std::int64_t row_tile = rows[row] / kTile;
        for (std::size_t column = 0; column < columns.size(); column = column_end) {
            column_end = run_end(columns, column);
            const std::int64_t column_tile = columns[column] / kTile;
            const std::int64_t high = std::max(row_tile, column_tile);
            const std::int64_t low = std::min(row_tile, column_tile);
            const std::lock_guard<std::mutex> lock(locks_[place(high, low)]);
            double* out = tile(high, low);
            for (std::size_t r = row; r < row_end; ++r) {
                for (std::size_t c = column; c < column_end; ++c) {
                    const double re = small[2 * (r * width + c)];
                    const double im = small[2 * (r * width + c) + 1];
                    const std::int64_t i = rows[r] % kTile, j = columns[c] % kTile;
                    if (row_tile >= column_tile) {  // F itself falls into the lower half
                        out[at(i, j)] += re;
                        out[at(i, j) + 1] += im;
                    }
                    if (row_tile <= column_tile) {  // the transpose
                        out[at(j, i)] += re;
                        out[at(j, i) + 1] += im;
                    }
                }
            }
        }
    }
}

// AD-126: the resistance of the metal (M5).
void TileMatrix::add_list(std::span<const std::int64_t> i, std::span<const std::int64_t> j,
                          std::span<const Complex> value) {
    for (std::size_t n = 0; n < value.size(); ++n) {
        std::int64_t row = numbering_->inside[static_cast<std::size_t>(i[n])];
        std::int64_t column = numbering_->inside[static_cast<std::size_t>(j[n])];
        if (row < column) std::swap(row, column);
        double* out = tile(row / kTile, column / kTile);
        const double re = value[n].real(), im = value[n].imag();
        out[at(row % kTile, column % kTile)] += re;
        out[at(row % kTile, column % kTile) + 1] += im;
        if (row / kTile == column / kTile && row != column) {
            out[at(column % kTile, row % kTile)] += re;
            out[at(column % kTile, row % kTile) + 1] += im;
        }
    }
}

// AD-126: the first (i, j), i <= j in the order of the mesh, whose value is nan or inf.
std::pair<std::int64_t, std::int64_t> TileMatrix::first_not_finite(int threads) const {
    const std::size_t tiles = tile_rows_ > 0 ? place(tile_rows_, 0) : 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> found(
        static_cast<std::size_t>(std::max(threads, 1)), {unknowns_, unknowns_});
    std::atomic<std::int64_t> next{0};
    run_team(static_cast<int>(std::min<std::size_t>(threads, std::max<std::size_t>(tiles, 1))),
             [&](int id) {
                 auto& first = found[static_cast<std::size_t>(id)];
                 for (std::int64_t row = next.fetch_add(1); row < tile_rows_;
                      row = next.fetch_add(1)) {
                     for (std::int64_t column = 0; column <= row; ++column) {
                         const double* data = tile(row, column);
                         const std::int64_t i_end = std::min<std::int64_t>(
                             kTile, unknowns_ - row * kTile);
                         const std::int64_t j_end = std::min<std::int64_t>(
                             kTile, unknowns_ - column * kTile);
                         for (std::int64_t j = 0; j < j_end; ++j) {
                             for (std::int64_t i = 0; i < i_end; ++i) {
                                 if (std::isfinite(data[at(i, j)]) &&
                                     std::isfinite(data[at(i, j) + 1])) {
                                     continue;
                                 }
                                 std::int64_t a = numbering_->outside[row * kTile + i];
                                 std::int64_t b = numbering_->outside[column * kTile + j];
                                 if (b < a) std::swap(a, b);
                                 first = std::min(first, std::make_pair(a, b));
                             }
                         }
                     }
                 }
             });
    std::pair<std::int64_t, std::int64_t> first{unknowns_, unknowns_};
    for (const auto& one : found) first = std::min(first, one);
    if (first.first == unknowns_) return {-1, -1};
    return first;
}

// AD-126: C_ij by the numbers of the mesh.
TileMatrix::Complex TileMatrix::entry(std::int64_t i, std::int64_t j) const {
    std::int64_t row = numbering_->inside[static_cast<std::size_t>(i)];
    std::int64_t column = numbering_->inside[static_cast<std::size_t>(j)];
    if (row < column) std::swap(row, column);
    const double* data = tile(row / kTile, column / kTile) + at(row % kTile, column % kTile);
    return {data[0], data[1]};
}

// AD-126, M7: the tiles row by row, each once; every thread has its own result.
void TileMatrix::multiply(Columns<const Complex> x, Columns<Complex> y, int threads) const {
    const auto n = static_cast<std::size_t>(unknowns_);
    const auto k = static_cast<std::size_t>(x.columns);
    const std::size_t padded_n = static_cast<std::size_t>(tile_rows_) * kTile;
    if (n == 0 || k == 0) return;
    std::vector<Complex> inside(padded_n * k);  // X in the order inside, zeros beyond N
    for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            inside[static_cast<std::size_t>(numbering_->inside[i]) + padded_n * c] =
                x(static_cast<std::int64_t>(i), static_cast<std::int64_t>(c));
        }
    }
    const int team = static_cast<int>(
        std::min<std::int64_t>(std::max(threads, 1), tile_rows_));
    std::vector<std::vector<Complex>> results(static_cast<std::size_t>(team),
                                              std::vector<Complex>(padded_n * k));
    std::atomic<std::int64_t> next{0};
    run_team(team, [&](int id) {
        Complex* out = results[static_cast<std::size_t>(id)].data();
        for (std::int64_t row = next.fetch_add(1); row < tile_rows_; row = next.fetch_add(1)) {
            for (std::int64_t column = 0; column <= row; ++column) {
                const double* data = tile(row, column);
                for (std::size_t c = 0; c < k; ++c) {
                    const Complex* x_column = inside.data() + padded_n * c + column * kTile;
                    Complex* y_row = out + padded_n * c + row * kTile;
                    // y_I += T x_J
                    for (int j = 0; j < kTile; ++j) {
                        const double x_re = x_column[j].real(), x_im = x_column[j].imag();
                        const double* t = data + at(0, j);
                        double* sum = reinterpret_cast<double*>(y_row);
                        for (int i = 0; i < kTile; ++i) {
                            sum[2 * i] += t[2 * i] * x_re - t[2 * i + 1] * x_im;
                            sum[2 * i + 1] += t[2 * i] * x_im + t[2 * i + 1] * x_re;
                        }
                    }
                    if (row == column) continue;
                    // y_J += T^T x_I
                    const Complex* x_row = inside.data() + padded_n * c + row * kTile;
                    Complex* y_column = out + padded_n * c + column * kTile;
                    for (int j = 0; j < kTile; ++j) {
                        const double* t = data + at(0, j);
                        double re = 0.0, im = 0.0;
                        for (int i = 0; i < kTile; ++i) {
                            const double x_re = x_row[i].real(), x_im = x_row[i].imag();
                            re += t[2 * i] * x_re - t[2 * i + 1] * x_im;
                            im += t[2 * i] * x_im + t[2 * i + 1] * x_re;
                        }
                        y_column[j] += Complex(re, im);
                    }
                }
            }
        }
    });
    for (std::size_t c = 0; c < k; ++c) {
        for (std::size_t i = 0; i < n; ++i) {
            const auto from =
                static_cast<std::size_t>(numbering_->inside[i]) + padded_n * c;
            Complex sum = 0.0;
            for (const auto& one : results) sum += one[from];
            y(static_cast<std::int64_t>(i), static_cast<std::int64_t>(c)) = sum;
        }
    }
}

// AD-126: the full N x N matrix in the order of the mesh.
void TileMatrix::copy_full(Complex* full, int threads) const {
    std::atomic<std::int64_t> next{0};
    const std::int64_t n = unknowns_;
    run_team(static_cast<int>(std::min<std::int64_t>(std::max(threads, 1),
                                                     std::max<std::int64_t>(tile_rows_, 1))),
             [&](int) {
                 for (std::int64_t row = next.fetch_add(1); row < tile_rows_;
                      row = next.fetch_add(1)) {
                     for (std::int64_t column = 0; column <= row; ++column) {
                         const double* data = tile(row, column);
                         const std::int64_t i_end =
                             std::min<std::int64_t>(kTile, n - row * kTile);
                         const std::int64_t j_end =
                             std::min<std::int64_t>(kTile, n - column * kTile);
                         for (std::int64_t j = 0; j < j_end; ++j) {
                             for (std::int64_t i = 0; i < i_end; ++i) {
                                 const std::int64_t a = numbering_->outside[row * kTile + i];
                                 const std::int64_t b = numbering_->outside[column * kTile + j];
                                 const Complex value(data[at(i, j)], data[at(i, j) + 1]);
                                 full[a * n + b] = value;
                                 full[b * n + a] = value;
                             }
                         }
                     }
                 }
             });
}

}  // namespace pymom
