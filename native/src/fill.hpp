// The whole fill: a + v of every pair of unknowns. Memory layout Sec. 3, 4, 5.
#pragma once

#include "close.hpp"
#include "matrix.hpp"

namespace pymom {

struct FillInput {
    const Mesh* mesh = nullptr;
    const Tables* tables = nullptr;
    Rules rules;
    GaussRules gauss;
    BorderSettings border;
    double wave_number = 0.0;  // 2 pi / shortest wavelength of all tables
    double far_tol = 0.0;
    FarLaw law;
    Factors factors;
    int threads = 1;
};

struct FillReport {
    std::int64_t near_integrals = 0;  // counted as MatrixResult.near_pairs, .far_pairs
    std::int64_t far_integrals = 0;
    double largest_cell_d = 0.0;      // MatrixResult.max_cell_d
    std::int64_t classes = 0;
    double seconds_close = 0.0, seconds_clear = 0.0, seconds_blocks = 0.0;
};

// Work space of one thread, made before the threads start (G6, T4).
struct Workspace {
    Buffer<Group> group{1};
    Buffer<BlockIntegrals> integrals{1};
    Buffer<Pair> pairs{3 * std::size_t{kBlock} * kBlock};
    Buffer<ClosePair> close{std::size_t{kBlock} * kBlock};
    Buffer<std::int32_t> counters;  // when the number of pieces is known
    Buffer<double> small{2 * std::size_t{kSides * kBlock} * (kSides * kBlock)};
    Buffer<CloseWork> close_work{1};
    Classes classes;  // the classes this thread has found
    FillReport report;
};

// Each step is a team of its own, one after the other. Order: (1) the threads collect the classes of close pairs of their block rows and merge them under
// one lock; (2) each class is computed once; (3) the matrix is cleared; (4) tasks (P; Q0 ... Q0 + 7),
// ordered by (Q0 - P)/8, then P, from one counter: classify, sort, BlockIntegrals set to 0,
// groups, close values (Classes::find = -1 ends the call with Error::internal), factor 1/2
// of a cell with itself, sum_sides, matrix.add. Integrals that an unknown uses are checked for nan
// and inf before the sum. Returns null and sets `status` after an error; never throws.
std::unique_ptr<TileMatrix> fill(const FillInput& input, FillReport& report, Status& status);

}  // namespace pymom
