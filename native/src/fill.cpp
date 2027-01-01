// The whole fill: a + v of every pair of unknowns (AD-126) with the border rule (AD-127b), the few
// distances (AD-127c) and the repeated integrals (AD-145c). Memory layout Sec. 3 to 5.
#include "fill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

namespace pymom {
namespace {

namespace stdx = std::experimental;

double since(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

ClassKey key_of(const Mesh& mesh, int block_p, int p, int block_q, int q) {
    const Cells& a = mesh.cells(block_p);
    const Cells& b = mesh.cells(block_q);
    const std::int64_t* at_p = mesh.corners(mesh.info(block_p).first + p);
    const std::int64_t* at_q = mesh.corners(mesh.info(block_q).first + q);
    const int sides = static_cast<int>(mesh.sides().size());
    return {a.side_x[p] * sides + b.side_x[q], a.side_y[p] * sides + b.side_y[q],
            mesh.info(block_p).level,          mesh.info(block_q).level,
            at_q[0] - at_p[0],                 at_q[1] - at_p[1]};
}

// the half functions along x (axis 0) or y (axis 1) on a cell
int functions_on(const Cells& cells, int place, int axis) {
    return (cells.local[2 * axis][place] >= 0) + (cells.local[2 * axis + 1][place] >= 0);
}

// AD-126: the number of distinct integrals the matrix needs of a cell pair (pymom.mom._FillPlan.needed).
std::int64_t needed(const Cells& a, int p, const Cells& b, int q, bool same_cell) {
    const std::int64_t x_p = functions_on(a, p, 0), y_p = functions_on(a, p, 1);
    if (same_cell) return 1 + x_p * (x_p + 1) / 2 + y_p * (y_p + 1) / 2;
    return 1 + x_p * functions_on(b, q, 0) + y_p * functions_on(b, q, 1);
}

// AD-126: the first of the integrals of a pair that an unknown uses and that is not finite (as
// pymom.mom._check_integrals): K of every pair, G with a weight along u where both cells carry a
// half function along x, with v along y, with the weights (1, 1) along either. value(n) is the
// integral n of BlockIntegrals.
template <class Value>
int not_finite(const Cells& a, int p, const Cells& b, int q, Value&& value) {
    const bool shared_x = functions_on(a, p, 0) > 0 && functions_on(b, q, 0) > 0;
    const bool shared_y = functions_on(a, p, 1) > 0 && functions_on(b, q, 1) > 0;
    const bool used[kIntegrals / 2] = {true,     shared_x || shared_y, shared_x, shared_x,
                                       shared_x, shared_y,             shared_y, shared_y};
    for (int integral = 0; integral < kIntegrals / 2; ++integral) {
        if (used[integral] && !(std::isfinite(value(integral)) &&
                                std::isfinite(value(integral + kIntegrals / 2)))) {
            return integral;
        }
    }
    return -1;
}

struct Task {
    int p, q_first;
};

struct Shared {
    const FillInput& input;
    const Limits& limits;
    const Classes& classes;
    Status& status;
};

// AD-127b, AD-127c: the far and the close pairs of one pair of blocks into ws.integrals. False after an error.
bool integrals_of(const Shared& shared, int block_p, int block_q, const LevelPair& kernels,
                  Workspace& ws) {
    const Mesh& mesh = *shared.input.mesh;
    Status& status = shared.status;
    const Cells& a = mesh.cells(block_p);
    const Cells& b = mesh.cells(block_q);
    const BlockInfo& info_p = mesh.info(block_p);
    const BlockInfo& info_q = mesh.info(block_q);
    Pair* far = ws.pairs.data();
    Pair* spare = far + std::size_t{kBlock} * kBlock;
    Pair* sorted = spare + std::size_t{kBlock} * kBlock;
    const Counts counts = classify(mesh, kernels, shared.limits, block_p, block_q, far,
                                   ws.close.data());
    sort_pairs(far, counts.far, kernels.pieces, ws.counters.data(), spare, sorted);
    BlockIntegrals& integrals = ws.integrals[0];
    std::memset(&integrals, 0, sizeof integrals);

    const auto cell_p = [&](int p) { return mesh.cell_of_mesh(info_p.first + p); };
    const auto cell_q = [&](int q) { return mesh.cell_of_mesh(info_q.first + q); };

    for (int first = 0; first < counts.far;) {
        const Pair& head = sorted[first];
        int used = 1;
        while (used < kGroup && first + used < counts.far &&
               sorted[first + used].points_x == head.points_x &&
               sorted[first + used].points_y == head.points_y &&
               sorted[first + used].first_piece == head.first_piece &&
               sorted[first + used].last_piece == head.last_piece) {
            ++used;
        }
        const Pair* pairs = sorted + first;
        first += used;
        const Rules& rules = shared.input.rules;
        for (int k = 0; k < used; ++k) {  // the rules hold every number of points a pair needs
            if (rules.start[head.points_x * rules.sides * rules.sides + pairs[k].rule_x] < 0 ||
                rules.start[head.points_y * rules.sides * rules.sides + pairs[k].rule_y] < 0) {
                status.set(Error::internal);
                return false;
            }
        }
        Group& group = ws.group[0];
        load_group(pairs, used, rules, group);
        evaluate_group(kernels, head.points_x, head.points_y, head.first_piece, head.last_piece,
                       used, group);
        // AD-126: an integral that an unknown uses and that is nan or inf ends the call
        Vec zero_if_finite(0.0);
        for (int integral = 0; integral < kIntegrals; ++integral) {
            for (int lane = 0; lane < padded(used); lane += kLanes) {
                zero_if_finite +=
                    Vec(group.result[integral] + lane, stdx::element_aligned) * Vec(0.0);
            }
        }
        if (stdx::any_of(zero_if_finite != Vec(0.0))) {
            for (int k = 0; k < used; ++k) {
                const int integral = not_finite(a, pairs[k].p, b, pairs[k].q, [&](int n) {
                    return group.result[n][k];
                });
                if (integral >= 0) {
                    status.set(Error::far_not_finite, integral, cell_p(pairs[k].p),
                               cell_q(pairs[k].q), group.result[integral][k],
                               group.result[integral + kIntegrals / 2][k]);
                    return false;
                }
            }
        }
        store_group(pairs, used, group, integrals);
    }

    // the close pairs: the values of their class
    const double grid = mesh.grid();
    const bool same_block = block_p == block_q;
    const double d = std::min(mesh.level_distance()[info_p.level],
                              mesh.level_distance()[info_q.level]);
    for (int n = 0; n < counts.close; ++n) {
        const int p = ws.close[n].p, q = ws.close[n].q;
        const int number = shared.classes.find(key_of(mesh, block_p, p, block_q, q));
        if (number < 0) {
            status.set(Error::internal);
            return false;
        }
        const double* values = shared.classes.values(number);
        const int integral = not_finite(a, p, b, q, [&](int m) { return values[m]; });
        if (integral >= 0) {
            status.set(Error::close_not_finite, integral, cell_p(p), cell_q(q), values[integral],
                       values[integral + kIntegrals / 2]);
            return false;
        }
        for (int m = 0; m < kIntegrals; ++m) integrals.of[p][m][q] = values[m];

        // near: the position of the pair (mom-assembly.md Sec. 5.6 step 4), as _classify
        const std::int64_t* at_p = mesh.corners(info_p.first + p);
        const std::int64_t* at_q = mesh.corners(info_q.first + q);
        const bool touch = std::max(at_p[0], at_q[0]) <= std::min(at_p[2], at_q[2]) &&
                           std::max(at_p[1], at_q[1]) <= std::min(at_p[3], at_q[3]);
        if (!touch) continue;
        const double width_p = static_cast<double>(at_p[2] - at_p[0]) / grid;
        const double height_p = static_cast<double>(at_p[3] - at_p[1]) / grid;
        const double width_q = static_cast<double>(at_q[2] - at_q[0]) / grid;
        const double height_q = static_cast<double>(at_q[3] - at_q[1]) / grid;
        const double diameter =
            std::max(std::hypot(width_p, height_p), std::hypot(width_q, height_q));
        if (!(kernels.dz < diameter)) continue;
        ws.report.near_integrals += needed(a, p, b, q, same_block && p == q);
        const double size = std::max({width_p, height_p, width_q, height_q});
        ws.report.largest_cell_d =
            std::max(ws.report.largest_cell_d, std::isfinite(d) ? size / d : 0.0);
    }
    for (int p = 0; p < info_p.count; ++p) {
        for (int q = same_block ? p : 0; q < info_q.count; ++q) {
            ws.report.far_integrals += needed(a, p, b, q, same_block && p == q);
        }
    }

    if (same_block) {  // a cell with itself counts half before C = F + F^T (M4)
        for (int p = 0; p < info_p.count; ++p) {
            for (int m = 0; m < kIntegrals; ++m) integrals.of[p][m][p] *= 0.5;
        }
    }
    return true;
}

}  // namespace

// AD-126, AD-127b, AD-127c, AD-145c: the whole fill, in the steps (1) to (4).
std::unique_ptr<TileMatrix> fill(const FillInput& input, FillReport& report, Status& status) try {
    report = FillReport{};
    const Mesh& mesh = *input.mesh;
    const Tables& tables = *input.tables;
    const int blocks = mesh.blocks();
    const Limits limits(mesh.sides(), input.wave_number, input.far_tol, input.law);

    std::vector<Task> tasks;
    for (int step = 0; step * kTaskColumns < blocks; ++step) {
        for (int p = 0; p + step * kTaskColumns < blocks; ++p) {
            tasks.push_back({p, p + step * kTaskColumns});
        }
    }
    int pieces = 1;
    for (int level_a = 0; level_a < tables.levels(); ++level_a) {
        for (int level_b = 0; level_b <= level_a; ++level_b) {
            pieces = std::max(pieces, tables.of(level_a, level_b).pieces);
        }
    }
    // more threads than tasks: the others have nothing to do
    const int team = static_cast<int>(
        std::min<std::size_t>(std::max(input.threads, 1), std::max<std::size_t>(tasks.size(), 1)));
    std::vector<Workspace> work(static_cast<std::size_t>(team));
    const std::size_t counters = static_cast<std::size_t>(
        std::max((kMaxPoints + 1) * (kMaxPoints + 1), pieces * pieces) + 1);
    for (Workspace& ws : work) {
        ws.counters = Buffer<std::int32_t>(counters);
        ws.classes.clear();
    }

    // (1) the classes of the close pairs, block row by block row, merged under one lock
    auto start = std::chrono::steady_clock::now();
    Classes classes;
    classes.clear();
    {
        std::atomic<int> next{0};
        std::mutex merge;
        run_team(team, [&](int id) {
            try {
                Workspace& ws = work[static_cast<std::size_t>(id)];
                for (int p = next.fetch_add(1); p < blocks && !status.failed();
                     p = next.fetch_add(1)) {
                    const Cells& a = mesh.cells(p);
                    for (int q = p; q < blocks; ++q) {
                        const Cells& b = mesh.cells(q);
                        const double dz = tables.of(mesh.info(p).level, mesh.info(q).level).dz;
                        for (int i = 0; i < mesh.info(p).count; ++i) {
                            for (int j = p == q ? i : 0; j < mesh.info(q).count; ++j) {
                                if (is_close(close_gap2(a, i, b, j, dz),
                                             std::max(a.diagonal2[i], b.diagonal2[j]))) {
                                    ws.classes.add(key_of(mesh, p, i, q, j));
                                }
                            }
                        }
                    }
                }
                const std::lock_guard<std::mutex> lock(merge);
                for (int n = 0; n < ws.classes.size(); ++n) classes.add(ws.classes.key(n));
            } catch (const std::bad_alloc&) {
                status.set(Error::no_memory);
            }
        });
    }
    if (status.failed()) return nullptr;

    // (2) every class once
    classes.make_values();
    report.classes = classes.size();
    {
        std::atomic<int> next{0};
        run_team(team, [&](int id) {
            Workspace& ws = work[static_cast<std::size_t>(id)];
            for (int first = next.fetch_add(kClassesPerTask);
                 first < classes.size() && !status.failed();
                 first = next.fetch_add(kClassesPerTask)) {
                for (int n = first; n < std::min(first + kClassesPerTask, classes.size()); ++n) {
                    const ClassKey& key = classes.key(n);
                    close_integrals(key, mesh, tables.of(key.level_p, key.level_q), input.gauss,
                                    input.border, ws.close_work[0], classes.values(n));
                }
            }
        });
    }
    report.seconds_close = since(start);

    // (3) the matrix, cleared
    start = std::chrono::steady_clock::now();
    auto matrix = std::make_unique<TileMatrix>(mesh.numbering());
    matrix->clear(input.threads);
    report.seconds_clear = since(start);

    // (4) the blocks
    start = std::chrono::steady_clock::now();
    const Shared shared{input, limits, classes, status};
    {
        std::atomic<std::size_t> next{0};
        run_team(team, [&](int id) {
            try {
                Workspace& ws = work[static_cast<std::size_t>(id)];
                for (std::size_t n = next.fetch_add(1); n < tasks.size() && !status.failed();
                     n = next.fetch_add(1)) {
                    const Task task = tasks[n];
                    const int last = std::min(task.q_first + kTaskColumns, blocks);
                    for (int q = task.q_first; q < last && !status.failed(); ++q) {
                        const LevelPair& kernels =
                            tables.of(mesh.info(task.p).level, mesh.info(q).level);
                        if (!integrals_of(shared, task.p, q, kernels, ws)) break;
                        sum_sides(mesh, task.p, q, ws.integrals[0], input.factors,
                                  ws.small.data());
                        matrix->add(mesh.unknowns_of(task.p), mesh.unknowns_of(q),
                                    ws.small.data());
                    }
                }
            } catch (const std::bad_alloc&) {
                status.set(Error::no_memory);
            }
        });
    }
    report.seconds_blocks = since(start);
    if (status.failed()) return nullptr;
    for (const Workspace& ws : work) {
        report.near_integrals += ws.report.near_integrals;
        report.far_integrals += ws.report.far_integrals;
        report.largest_cell_d = std::max(report.largest_cell_d, ws.report.largest_cell_d);
    }
    report.far_integrals -= report.near_integrals;  // all pairs less the near ones
    return matrix;
} catch (const std::bad_alloc&) {
    status.set(Error::no_memory);
    return nullptr;
}

}  // namespace pymom
