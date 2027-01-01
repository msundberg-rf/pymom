// The matrix C, lower half in tiles. Memory layout Sec. 4 (M1 to M7).
#pragma once

#include <complex>
#include <mutex>
#include <utility>

#include "mesh.hpp"

namespace pymom {

class TileMatrix {
  public:
    using Complex = std::complex<double>;

    // Makes the locks, then requests the memory from the system, not touched yet; std::bad_alloc if there is none.
    explicit TileMatrix(std::shared_ptr<const Numbering> numbering);
    ~TileMatrix();
    TileMatrix(const TileMatrix&) = delete;
    TileMatrix& operator=(const TileMatrix&) = delete;

    std::int64_t unknowns() const { return unknowns_; }
    std::int64_t tile_rows() const { return tile_rows_; }
    std::size_t bytes() const { return bytes_; }
    static constexpr std::size_t kTileNumbers = 2 * std::size_t{kTile} * kTile;
    static std::size_t place(std::int64_t row, std::int64_t column) {  // row >= column
        return static_cast<std::size_t>(row) * (static_cast<std::size_t>(row) + 1) / 2 +
               static_cast<std::size_t>(column);
    }
    // [2 * (row in the tile + kTile * column in the tile)]; read by the solve of WP-10b
    double* tile(std::int64_t row, std::int64_t column) const {
        return data_ + place(row, column) * kTileNumbers;
    }
    const Numbering& numbering() const { return *numbering_; }

    void clear(int threads);  // zero, all threads

    // Adds a small tile [rows][columns][2] and its transpose (M4). rows, columns: numbers inside,
    // ascending. From several threads at once: takes the lock of one tile at a time.
    void add(std::span<const std::int32_t> rows, std::span<const std::int32_t> columns,
             const double* small);

    // Adds value to C[i, j] and C[j, i], for i = j once; i, j in the order of the mesh, each pair
    // i <= j once in the list (M5). In a tile on the diagonal both places are written.
    void add_list(std::span<const std::int64_t> i, std::span<const std::int64_t> j,
                  std::span<const Complex> value);

    // The first entry that is nan or inf, row by row in the order of the mesh, or (-1, -1).
    std::pair<std::int64_t, std::int64_t> first_not_finite(int threads) const;
    Complex entry(std::int64_t i, std::int64_t j) const;  // order of the mesh

    // Y = C X (M7); X, Y in the order of the mesh, X.columns >= 0.
    void multiply(Columns<const Complex> x, Columns<Complex> y, int threads) const;
    // The full matrix, row by row or column by column (it is symmetric), order of the mesh.
    void copy_full(Complex* full, int threads) const;

  private:
    std::shared_ptr<const Numbering> numbering_;
    std::int64_t unknowns_ = 0, tile_rows_ = 0;
    std::size_t bytes_ = 0;
    double* data_ = nullptr;                 // mmap, given back as a whole (M6)
    std::unique_ptr<std::mutex[]> locks_;    // one per tile
};

}  // namespace pymom
