// Far cell pairs of two blocks. Memory layout Sec. 3 (Pair, Group, BlockIntegrals), F2 to F6.
#pragma once

#include "mesh.hpp"
#include "tables.hpp"

namespace pymom {

struct Pair {
    double x0, y0;                          // lower left corner of q from that of p, metres
    std::int32_t rule_x, rule_y;            // side class: side of p * S + side of q
    std::uint8_t points_x, points_y;        // 2 ... kMaxPoints
    std::uint8_t first_piece, last_piece;   // pieces of the table that hold its distances
    std::uint16_t p, q;                     // places in their blocks
};
static_assert(sizeof(Pair) == 32 && std::is_trivially_copyable_v<Pair>);

struct ClosePair {
    std::uint8_t p, q;
};

// Work arrays of one group. Array index [point][pair]; the points in use lie without gaps:
// element (i, j) of the kernel values at [(i_y * padded(used) + pair)] for one i_x at a time.
struct alignas(kLine) Group {
    static constexpr int kPlaces = kMaxPoints * kGroup + kGap;
    double x0[kGroup], y0[kGroup];
    double x[kMaxPoints][5][kGroup];  // the 5 rows of Rules, turned to [point][row][pair]
    double y[kMaxPoints][5][kGroup];
    double value[4][kPlaces];         // re K, im K, re G, im G at the distances of one i_x
    double second[4][kPlaces];        // the same from the next piece, for pairs in several pieces
    double over_rho[kPlaces];         // 1/rho, or 1 for two levels
    double scaled[kPlaces];           // x = -1 ... 1 on the piece
    double rho[kPlaces];
    double result[kIntegrals][kGroup];
};
static_assert(sizeof(Group) == 222464);

struct alignas(kLine) BlockIntegrals {
    // [p][integral][q] (F5). Places without a pair (q < p in a block with itself, filling) are 0:
    // `fill` sets the whole block to 0 before it is used
    double of[kBlock][kIntegrals][kBlock];
};
static_assert(sizeof(BlockIntegrals) == 512 * 1024);

// Integrals: K(1,1) G(1,1) G(u,1) G(1,u') G(u,u') G(v,1) G(1,v') G(v,v'), real parts, then the
// imaginary parts. u, v on p (the row), u', v' on q (the column).

// A pair is close if its 3-D distance is at most one diameter (the larger diagonal), a tie included.
// The one diameter is BORDER_GAP of pymom.mom (D135), kTie is _TIE there (D150); fixed here because
// Limits relies on the first. A test compares both. Every place that asks "close?" calls is_close
// with values of close_gap2: two formulas could differ in the last digit.
inline constexpr double kTie = 1.0e-12;
inline bool is_close(double gap2, double diagonal2) {  // squared distance, larger squared diagonal
    return gap2 <= diagonal2 * ((1.0 + kTie) * (1.0 + kTie));
}
// Squared 3-D distance of cell i of a and cell j of b, whose levels are dz apart. Not inline: one
// compiled function for all callers.
double close_gap2(const Cells& a, int i, const Cells& b, int j, double dz);

// Every pair (p, q) of the blocks (q >= p for a block with itself): close ones to `close`, the others to `far`, both in the order p,
// then q. Returns their numbers. Room: kBlock * kBlock each.
struct Counts {
    int far = 0, close = 0;
};
Counts classify(const Mesh& mesh, const LevelPair& kernels, const Limits& limits, int block_p,
                int block_q, Pair* far, ClosePair* close);

// Counting sort in two passes, points_x, points_y first, then the pieces; stable (F2). `counters`
// has room for max((kMaxPoints + 1)^2, pieces^2) + 1. Result in `sorted`.
void sort_pairs(const Pair* pairs, int count, int pieces, std::int32_t* counters, Pair* spare,
                Pair* sorted);

// `used` pairs of equal points and pieces, 1 ... kGroup, copied into the group 4 at a time (F4). The
// places from `used` to padded(used) repeat the last pair.
void load_group(const Pair* pairs, int used, const Rules& rules, Group& group);

// The 16 integrals of the pairs of a group, without any factor: sum over y first, then over x (O1).
// Powers of x: 8 registers side by side; kGap is the room for the last ones.
void evaluate_group(const LevelPair& kernels, int points_x, int points_y, int first_piece,
                    int last_piece, int used, Group& group);

void store_group(const Pair* pairs, int used, const Group& group, BlockIntegrals& integrals);

// The four sides of p and q (F6), and here only the constants: C = j (omega mu_0 A - Phi/(omega
// eps_0)). small: complex as pairs of doubles, row by row [unknowns of p's block][unknowns of q's
// block][2]; set to 0 first. A cell with itself has been given the factor 1/2 before (M4).
struct Factors {
    double omega_mu = 0.0;       // omega mu_0
    double over_omega_eps = 0.0; // 1/(omega eps_0)
};
void sum_sides(const Mesh& mesh, int block_p, int block_q, const BlockIntegrals& integrals,
               Factors factors, double* small);

}  // namespace pymom
