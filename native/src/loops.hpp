// The unknowns of the solve: T^T C T with loops, scaled. Memory layout Sec. 4, M8 and M9.
#pragma once

#include <span>

#include "linalg.hpp"
#include "matrix.hpp"

namespace pymom {

// T as Python gives it (pymom.mom._loop_unknowns), columns one after the other: column j has the
// entries start[j] ... start[j + 1] - 1. Rows: unknowns of the mesh. Any number of entries per
// column: 4 around a corner of rectangles, about 6 around one of triangles, many for a hole.
struct LoopInput {
    std::int64_t unknowns = 0;
    const std::int64_t* start = nullptr;  // [unknowns + 1]
    const std::int32_t* row = nullptr;
    const std::int8_t* sign = nullptr;    // +1 or -1
    const double* place = nullptr;        // [unknowns][2], metres: corner, or middle of two cells
};

// T in the order in which the solve works: n columns are cut in two by location again and again, until
// `block` or fewer are left: along the longer direction of their places (x if equal), equal coordinates
// by the lower index, the first part block * floor(ceil(n / block) / 2). Rows: numbers inside the matrix
// (Numbering), ascending in a column. The constructor may throw std::bad_alloc.
class Loops {
  public:
    Loops(const LoopInput& input, const Numbering& numbering, int block);
    std::int64_t unknowns() const { return static_cast<std::int64_t>(start_.size()) - 1; }
    std::span<const std::int32_t> rows(std::int64_t column) const {
        const auto a = static_cast<std::size_t>(start_[static_cast<std::size_t>(column)]);
        const auto b = static_cast<std::size_t>(start_[static_cast<std::size_t>(column) + 1]);
        return {row_.data() + a, b - a};
    }
    const std::int8_t* signs(std::int64_t column) const {
        return sign_.data() + start_[static_cast<std::size_t>(column)];
    }
    int block() const { return block_; }

  private:
    std::vector<std::int64_t> start_;
    std::vector<std::int32_t> row_;
    std::vector<std::int8_t> sign_;
    int block_ = 0;
};

// The matrix the factorisation sees, M = s T^T C T s, read block by block, never stored. s_i =
// 1 / sqrt((T^T C T)_ii), principal root: the diagonal of M is 1. An entry (T^T C T)_ii of 0, nan or
// inf ends the constructor's caller through `status` (Error::singular, a = 1, p = the column's first
// row as unknown of the mesh). The constructor, `multiply`, `to_solve` and `from_solve` request all memory
// before their threads start and may throw std::bad_alloc, on the calling thread only. `loops` must
// outlive the object, `matrix` too, or until `release_matrix`: after that `read` and `multiply` must not
// be called; the rest goes on, with its own copy of the numbering (4 N bytes).
class ScaledMatrix {
  public:
    ScaledMatrix(const TileMatrix& matrix, const Loops& loops, int threads, Status& status);
    std::int64_t unknowns() const { return loops_->unknowns(); }
    int block() const { return loops_->block(); }
    // First row of a column of the solve, as unknown of the mesh (for messages).
    std::int64_t mesh_unknown(std::int64_t column) const {
        return outside_[static_cast<std::size_t>(loops_->rows(column)[0])];
    }
    // Not while `read` or `multiply` runs in another thread; the caller holds them apart.
    void release_matrix() { matrix_ = nullptr; }
    bool has_matrix() const { return matrix_ != nullptr; }

    struct Work {  // of one thread; grows at the first use, no_memory is then the caller's to report
        std::vector<std::int32_t> rows, columns, place_row, place_column;
        std::vector<C64> gathered, half;
    };
    // Block (i, j), i >= j, to `to`, column by column with step `step`: collect the rows and columns of
    // C that occur, gather them once, then two sparse sums (M8). The last block is short.
    void read(std::int64_t i, std::int64_t j, C64* to, std::int64_t step, Work& work) const;

    // y = M x; columns of both in the order of the solve.
    void multiply(Columns<const C64> x, Columns<C64> y, int threads) const;
    // b (order of the mesh) -> s T^T b, and x of the solve -> T s x (order of the mesh)
    void to_solve(Columns<const C64> b, Columns<C64> inside) const;
    void from_solve(Columns<const C64> inside, Columns<C64> x) const;

  private:
    const TileMatrix* matrix_;             // null after release_matrix
    const Loops* loops_;
    std::vector<std::int32_t> outside_;    // [number inside] -> unknown of the mesh
    std::vector<C64> scale_;
};

}  // namespace pymom
