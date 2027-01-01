// Compressed solve: M = L D L^T, blocks of L as U V^T. spec/algorithms/compressed-solve.md; memory
// layout Sec. 7 (R1 to R9).
#pragma once

#include "loops.hpp"

namespace pymom {

// Every value comes from Python; the first three set accuracy.
struct CompressedSettings {
    double tolerance = 0.0;       // of a block of p x q: error at most tolerance * sqrt(min(p, q))
                                  // (Frobenius norm), the same limit for all blocks (D165)
    int check_vectors = 0;        // random vectors beyond the rank, only for the check (R2)
    std::uint64_t seed = 0;       // start of the random numbers
    int threads = 1;
};

inline constexpr int kFirstVectors = 56;  // random vectors made with the diagonal block (Column)
inline constexpr int kMostVectors = 168;  // rank + check vectors at most (and at most half of the
                                          // smaller side of the block); above: a full block

struct FactorReport {
    std::int64_t blocks = 0, full_blocks = 0;  // below the diagonal
    std::int64_t enlarged = 0;                 // how often more random vectors were needed
    std::int64_t numbers = 0;                  // stored in U and V, complex
    double seconds = 0.0;
};

class CompressedFactors {
  public:
    // One block row I of L (R3, R4): the parts of the blocks (I, 0), (I, 1) ... one after the other.
    // Step between columns: block() also in the shorter last block.
    struct Row {
        std::vector<C32> u;               // [block, rank of all]
        std::vector<C32> v;               // [block, rank of all]; a full block: not used, V is the unit matrix
        std::vector<std::int64_t> start;  // [blocks so far + 1], in columns; start[0] = 0
        std::vector<std::uint8_t> full;   // [blocks so far]
    };
    std::int64_t unknowns() const { return unknowns_; }
    int block() const { return block_; }
    std::int64_t block_rows() const { return static_cast<std::int64_t>(rows_.size()); }
    const Row& row(std::int64_t i) const { return rows_[static_cast<std::size_t>(i)]; }
    const C64* inverse(std::int64_t i) const { return inverse_[static_cast<std::size_t>(i)].data(); }
    const FactorReport& report() const { return report_; }
    std::size_t bytes() const;  // of the room requested; each row is shrunk after its last block

    // x = about M^-1 b, columns in the order of the solve; one task per column (R8). In single
    // precision inside; each column of b is scaled by its largest entry first and back at the end.
    // Requests all memory before the threads start; may throw std::bad_alloc, on the calling thread only.
    void solve(Columns<const C64> b, Columns<C64> x, int threads) const;

  private:
    friend std::unique_ptr<CompressedFactors> factorise(const ScaledMatrix&, const CompressedSettings&,
                                                        Status&);
    std::int64_t unknowns_ = 0;
    int block_ = 0;
    std::vector<Row> rows_;
    std::vector<std::vector<C64>> inverse_;  // D^-1 per block row, column by column
    FactorReport report_;
};

// Tasks and their order: R5. One queue under one lock with one condition variable; a thread waits only
// there, or for the later random vectors of a column that another thread is making (Column). Both
// waits end when status.failed(). A thread that ends with an error, or by an exception it catches,
// wakes all: status.set, then take the lock, then notify_all (else a thread that has just looked at the
// flag sleeps for ever). All memory of a column, also for the later random vectors, is requested by
// task (J, J), so that making them cannot throw. If a thread cannot be started the others do its
// tasks. Returns null and sets `status`
// after an error: no_memory; singular (a = 2: a diagonal block without inverse, or nan or inf in it;
// p = ScaledMatrix::mesh_unknown of its first column). Never throws.
std::unique_ptr<CompressedFactors> factorise(const ScaledMatrix& matrix,
                                             const CompressedSettings& settings, Status& status);

}  // namespace pymom
