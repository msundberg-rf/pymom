// Cell-pair integrals of the port excitation (WP-10d-2): feed cells with every cell of the mesh, weight 1.
// Mathematics: port-excitation.md Sec. 4.3, 4.4; mom-assembly.md Sec. 5.6 "Few distances", "Border
// rule". Uses the loops of far.hpp and close.hpp unchanged; memory layout Sec. 3 (I1).
#pragma once

#include "fill.hpp"

namespace pymom {

// `fill.tables`: for each pair of levels (level of the feeds, level of a cell) the port kernel of the
// ports' span in the place of K; G is 0. Pairs of levels without a feed are empty (pieces = 0)
// and are never looked up. `fill.factors` is not read.
struct PortInput {
    FillInput fill;
    const std::int64_t* feed = nullptr;  // [feeds], cells of the mesh, ascending, each once
    int feeds = 0;
    std::int64_t cells = 0;              // cells of the whole mesh: second axis of `values`, `close`
};

// `fill.mesh` holds the cells with a half function and every feed cell (without one: -1 on its four sides).
// values[feed][cell of the whole mesh][2]: I_P = the integral of P^Phi over both cells, real, imaginary
// part; close[feed][cell] = 1 for a pair by the border rule, else 0. Cells not in `fill.mesh`: 0 in both.
// `classify` gives for a block with itself only q >= p: a pair counts if either place is the feed. Close pairs by class (translation key), as in `fill`. Tasks: one feed
// cell with kTaskColumns blocks; at most as many threads as tasks. Every value is checked for nan and inf: Error::close_not_finite,
// Error::far_not_finite with a = 0. In `report` only the classes and the times are set. Returns false and sets `status` after an error; never throws.
bool port_integrals(const PortInput& input, double* values, std::uint8_t* close, FillReport& report,
                    Status& status);

}  // namespace pymom
