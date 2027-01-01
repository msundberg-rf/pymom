// The cell-pair integrals of the port excitation (AD-152, AD-153) with the border rule (AD-127b) and
// the few distances (AD-127c). Memory layout Sec. 3 (F2 to F4, F8), 5, 8 (I1).
#include "port.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <utility>

namespace pymom {
namespace {

double since(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

// A feed cell: its row in the results, its block and its place there.
struct Feed {
    int row, block, place;
};

// One feed cell with the blocks q_first ... q_first + kTaskColumns - 1.
struct Task {
    Feed feed;
    int q_first;
};

// AD-152: the feed cells in the blocks of the mesh; false if one is not there.
bool find_feeds(const PortInput& input, std::vector<Feed>& feeds) {
    const Mesh& mesh = *input.fill.mesh;
    const std::int64_t* end = input.feed + input.feeds;
    for (int block = 0; block < mesh.blocks(); ++block) {
        for (int place = 0; place < mesh.info(block).count; ++place) {
            const std::int64_t cell = mesh.cell_of_mesh(mesh.info(block).first + place);
            const std::int64_t* found = std::lower_bound(input.feed, end, cell);
            if (found != end && *found == cell) {
                feeds.push_back({static_cast<int>(found - input.feed), block, place});
            }
        }
    }
    return feeds.size() == static_cast<std::size_t>(input.feeds);
}

// The class of a close pair (AD-127b), p in block_p and q in block_q, as `fill` forms it.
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

// The places (p, q) of the pair of a feed cell with cell c of block q in the order of `classify`:
// the feed cell first, but in its own block the lower place.
std::pair<int, int> ordered(const Feed& feed, int block_q, int c) {
    if (feed.block == block_q && c < feed.place) return {c, feed.place};
    return {feed.place, c};
}

// AD-127b: the classes of the close pairs of one task.
void collect(const PortInput& input, const Task& task, Classes& classes) {
    const Mesh& mesh = *input.fill.mesh;
    const int block_p = task.feed.block;
    const Cells& a = mesh.cells(block_p);
    const int last = std::min(task.q_first + kTaskColumns, mesh.blocks());
    for (int block_q = task.q_first; block_q < last; ++block_q) {
        const Cells& b = mesh.cells(block_q);
        const double dz =
            input.fill.tables->of(mesh.info(block_p).level, mesh.info(block_q).level).dz;
        for (int c = 0; c < mesh.info(block_q).count; ++c) {
            const auto [p, q] = ordered(task.feed, block_q, c);
            if (is_close(close_gap2(a, p, b, q, dz), std::max(a.diagonal2[p], b.diagonal2[q]))) {
                classes.add(key_of(mesh, block_p, p, block_q, q));
            }
        }
    }
}

// Where the results of one feed cell go: place = cell of the whole mesh.
struct Row {
    double* values;
    std::uint8_t* close;
    void put(std::int64_t cell, double re, double im, bool by_border) const {
        values[2 * cell] = re;
        values[2 * cell + 1] = im;
        close[cell] = by_border;
    }
};

// AD-152, AD-127b, AD-127c: the integrals of one feed cell with the cells of one block. K stands for
// the port kernel, so the integral with the weights 1 is number 0 of BlockIntegrals. False after
// an error.
bool integrals_of(const PortInput& input, const Limits& limits, const Classes& classes,
                  const Feed& feed, int block_q, const Row& row, Workspace& ws, Status& status) {
    constexpr int kImaginary = kIntegrals / 2;
    const Mesh& mesh = *input.fill.mesh;
    const Rules& rules = input.fill.rules;
    const int block_p = feed.block;
    const LevelPair& kernels =
        input.fill.tables->of(mesh.info(block_p).level, mesh.info(block_q).level);
    const auto cell_p = [&](int p) { return mesh.cell_of_mesh(mesh.info(block_p).first + p); };
    const auto cell_q = [&](int q) { return mesh.cell_of_mesh(mesh.info(block_q).first + q); };
    // in the block of the feed cell either place of a pair can be it
    const auto of_feed = [&](int p, int q) {
        return p == feed.place || (block_p == block_q && q == feed.place);
    };
    const auto other = [&](int p, int q) { return p == feed.place ? cell_q(q) : cell_p(p); };

    Pair* far = ws.pairs.data();
    Pair* spare = far + std::size_t{kBlock} * kBlock;
    Pair* sorted = spare + std::size_t{kBlock} * kBlock;
    const Counts counts =
        classify(mesh, kernels, limits, block_p, block_q, far, ws.close.data());
    int count = 0;
    for (int n = 0; n < counts.far; ++n) {
        if (of_feed(far[n].p, far[n].q)) far[count++] = far[n];
    }
    sort_pairs(far, count, kernels.pieces, ws.counters.data(), spare, sorted);

    for (int first = 0; first < count;) {
        const Pair& head = sorted[first];
        int used = 1;
        while (used < kGroup && first + used < count &&
               sorted[first + used].points_x == head.points_x &&
               sorted[first + used].points_y == head.points_y &&
               sorted[first + used].first_piece == head.first_piece &&
               sorted[first + used].last_piece == head.last_piece) {
            ++used;
        }
        const Pair* pairs = sorted + first;
        first += used;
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
        for (int k = 0; k < used; ++k) {
            const double re = group.result[0][k], im = group.result[kImaginary][k];
            if (!(std::isfinite(re) && std::isfinite(im))) {
                status.set(Error::far_not_finite, 0, cell_p(pairs[k].p), cell_q(pairs[k].q), re,
                           im);
                return false;
            }
            row.put(other(pairs[k].p, pairs[k].q), re, im, false);
        }
    }

    // the close pairs: the values of their class
    for (int n = 0; n < counts.close; ++n) {
        const int p = ws.close[n].p, q = ws.close[n].q;
        if (!of_feed(p, q)) continue;
        const int number = classes.find(key_of(mesh, block_p, p, block_q, q));
        if (number < 0) {
            status.set(Error::internal);
            return false;
        }
        const double re = classes.values(number)[0], im = classes.values(number)[kImaginary];
        if (!(std::isfinite(re) && std::isfinite(im))) {
            status.set(Error::close_not_finite, 0, cell_p(p), cell_q(q), re, im);
            return false;
        }
        row.put(other(p, q), re, im, true);
    }
    return true;
}

}  // namespace

// AD-152, AD-153: every feed cell with every cell: (1) the classes of the close pairs, (2) each
// class once, (3) the blocks. Each value is written by one task and does not depend on the threads.
bool port_integrals(const PortInput& input, double* values, std::uint8_t* close, FillReport& report,
                    Status& status) try {
    report = FillReport{};
    const Mesh& mesh = *input.fill.mesh;
    const Tables& tables = *input.fill.tables;
    const auto size = static_cast<std::size_t>(input.feeds) * static_cast<std::size_t>(input.cells);
    std::fill_n(values, 2 * size, 0.0);
    std::fill_n(close, size, std::uint8_t{0});
    std::vector<Feed> feeds;
    if (!find_feeds(input, feeds)) {
        status.set(Error::internal);
        return false;
    }
    const Limits limits(mesh.sides(), input.fill.wave_number, input.fill.far_tol, input.fill.law);

    std::vector<Task> tasks;
    for (int q = 0; q < mesh.blocks(); q += kTaskColumns) {
        for (const Feed& feed : feeds) tasks.push_back({feed, q});
    }
    int pieces = 1;
    for (int level_a = 0; level_a < tables.levels(); ++level_a) {
        for (int level_b = 0; level_b <= level_a; ++level_b) {
            pieces = std::max(pieces, tables.of(level_a, level_b).pieces);
        }
    }
    // more threads than tasks: the others have nothing to do
    const int team = static_cast<int>(std::min<std::size_t>(
        std::max(input.fill.threads, 1), std::max<std::size_t>(tasks.size(), 1)));
    std::vector<Workspace> work(static_cast<std::size_t>(team));
    const std::size_t counters = static_cast<std::size_t>(
        std::max((kMaxPoints + 1) * (kMaxPoints + 1), pieces * pieces) + 1);
    for (Workspace& ws : work) {
        ws.counters = Buffer<std::int32_t>(counters);
        ws.classes.clear();
    }

    // (1) the classes of the close pairs, merged under one lock
    auto start = std::chrono::steady_clock::now();
    Classes classes;
    classes.clear();
    {
        std::atomic<std::size_t> next{0};
        std::mutex merge;
        run_team(team, [&](int id) {
            try {
                Workspace& ws = work[static_cast<std::size_t>(id)];
                for (std::size_t n = next.fetch_add(1); n < tasks.size() && !status.failed();
                     n = next.fetch_add(1)) {
                    collect(input, tasks[n], ws.classes);
                }
                const std::lock_guard<std::mutex> lock(merge);
                for (int n = 0; n < ws.classes.size(); ++n) classes.add(ws.classes.key(n));
            } catch (const std::bad_alloc&) {
                status.set(Error::no_memory);
            }
        });
    }
    if (status.failed()) return false;

    // (2) every class once
    classes.make_values();
    report.classes = classes.size();
    {
        std::atomic<int> next{0};
        run_team(team, [&](int id) {
            Workspace& ws = work[static_cast<std::size_t>(id)];
            for (int first = next.fetch_add(kClassesPerTask); first < classes.size();
                 first = next.fetch_add(kClassesPerTask)) {
                for (int n = first; n < std::min(first + kClassesPerTask, classes.size()); ++n) {
                    const ClassKey& key = classes.key(n);
                    close_integrals(key, mesh, tables.of(key.level_p, key.level_q),
                                    input.fill.gauss, input.fill.border, ws.close_work[0],
                                    classes.values(n));
                }
            }
        });
    }
    report.seconds_close = since(start);

    // (3) the blocks
    start = std::chrono::steady_clock::now();
    {
        std::atomic<std::size_t> next{0};
        run_team(team, [&](int id) {
            Workspace& ws = work[static_cast<std::size_t>(id)];
            for (std::size_t n = next.fetch_add(1); n < tasks.size() && !status.failed();
                 n = next.fetch_add(1)) {
                const Task& task = tasks[n];
                const auto at = static_cast<std::size_t>(task.feed.row) *
                                static_cast<std::size_t>(input.cells);
                const Row row{values + 2 * at, close + at};
                const int last = std::min(task.q_first + kTaskColumns, mesh.blocks());
                for (int q = task.q_first; q < last; ++q) {
                    if (!integrals_of(input, limits, classes, task.feed, q, row, ws, status)) break;
                }
            }
        });
    }
    report.seconds_blocks = since(start);
    return !status.failed();
} catch (const std::bad_alloc&) {
    status.set(Error::no_memory);
    return false;
}

}  // namespace pymom
