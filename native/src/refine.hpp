// Corrections with the exact matrix: C X = B from approximate factors. Memory layout R8.
#pragma once

#include "compressed.hpp"

namespace pymom {

struct RefineSettings {
    double goal_z = 0.0;         // stop: largest change of z by the last correction over the largest
                                 // |direct - z|, the impedance of the ports
    double goal_residual = 0.0;  // stop for a solve without ports (z null): the residual of the
                                 // scaled system, ||s T^T (b - C x)|| / ||s T^T b||, largest over the columns
    int most = 0;                // corrections at most
    int threads = 1;
};

// GCR: per column k, step n: d = F^-1 r, q = M d; q, d made orthogonal to all earlier q (twice), then
// x += (q^H r) d, r -= (q^H r) q with |q| = 1. All in double but F^-1. A column makes no step if r is 0
// or if |q| after the orthogonalisation is at most 1e-14 of |q| before (rounding). All other columns take
// part in every correction. Columns whose right-hand side is 0 get x = 0.
// Z after n corrections: X^T B + B^T X - X^T C X, symmetric (k x k), error the square of that of X.
struct RefineReport {
    int corrections = 0;                 // the largest number of any column
    bool reached = false;                // false: goal not met after `most`, or the change of Z (or the
                                         // residual) did not halve in two corrections one after the other
    std::vector<double> residual;        // [k]: ||b - C x|| / ||b||, both in the order of the mesh, formed
                                         // anew at the end; for b = 0: ||C x||
    std::vector<double> change;          // [corrections]: change of z (or the residual of the scaled system)
                                         // over its size at each step; 0 if that size is 0
};

// b, x: order of the mesh. z: [k][k], X^T B + B^T X - X^T C X, or null (then goal_residual counts).
// direct: [k][k] Z_dir of the ports, or null (then 0). Never throws; sets `status`:
// no_memory, or singular (a = 3) for nan or inf in x.
RefineReport refine(const TileMatrix& matrix, const ScaledMatrix& scaled,
                    const CompressedFactors& factors, const RefineSettings& settings,
                    Columns<const C64> b, Columns<C64> x, const C64* direct, C64* z,
                    Status& status);

// The largest sum of |C_ij| over a column: for the condition estimate, which Python makes with
// scipy.sparse.linalg.onenormest and CompressedFactors::solve.
// Requests its memory before the threads start; may throw std::bad_alloc, on the calling thread only.
double one_norm(const TileMatrix& matrix, int threads);

}  // namespace pymom
