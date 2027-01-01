// The module pymom_native: pymom/_native.py is its only user. It converts the arrays, calls the C++
// and returns arrays; the checks of the input are in Python (memory-layout.md Sec. 8). Serves the
// fill AD-126, AD-127b, AD-127c, AD-145c, the compressed solve (AR-062a, D165, D166, WP-10b), the
// driver values of the tables (AD-145a, AA-028a, WP-10d-1) and the integrals of the port excitation
// (AD-152, AD-153, WP-10d-2).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "fill.hpp"
#include "integral.hpp"
#include "port.hpp"
#include "refine.hpp"

namespace pymom {
// close.cpp: Hat H_n, n = first + 2 ... first + 4, at four distances (for test_table)
void repeated_at(const LevelPair& kernels, const Vec& rho, int first, Vec (&out)[3][4]);
}  // namespace pymom

namespace py = pybind11;

namespace {

using namespace pymom;
using Complex = std::complex<double>;

template <class T>
using Array = py::array_t<T, py::array::c_style>;
using Doubles = Array<double>;

void check(bool good, const std::string& what) {
    if (!good) throw py::value_error(what);
}

template <class T>
void check_shape(const Array<T>& array, std::initializer_list<py::ssize_t> shape,
                 const char* name) {
    bool good = array.ndim() == static_cast<py::ssize_t>(shape.size());
    py::ssize_t axis = 0;
    for (const py::ssize_t length : shape) {
        if (good && length >= 0) good = array.shape(axis) == length;
        ++axis;
    }
    check(good, std::string(name) + " has the wrong shape");
}

template <class T>
T load(const T* address) {  // an array of NumPy may start at any address
    T value;
    std::memcpy(&value, address, sizeof value);
    return value;
}

std::unique_ptr<Mesh> make_mesh(const Array<std::int64_t>& corners,
                                const Array<std::int32_t>& level,
                                const Array<std::int64_t>& index,
                                const Array<std::int32_t>& sides, std::int64_t unknowns,
                                double grid, const Doubles& heights,
                                const Doubles& level_distance) {
    check_shape(corners, {-1, 4}, "corners");
    const py::ssize_t cells = corners.shape(0);
    check_shape(level, {cells}, "level");
    check_shape(index, {cells}, "index");
    check_shape(sides, {cells, 4}, "sides");
    check_shape(heights, {-1}, "heights");
    check_shape(level_distance, {heights.shape(0)}, "level_distance");
    check(unknowns >= 0 && unknowns < (std::int64_t{1} << 30), "unknowns is out of range");
    check(grid > 0.0 && std::isfinite(grid), "grid must be > 0");
    for (py::ssize_t c = 0; c < cells; ++c) {
        const std::int32_t one = load(level.data() + c);
        check(one >= 0 && one < heights.shape(0), "level is out of range");
        for (int k = 0; k < 4; ++k) {
            const std::int32_t unknown = load(sides.data() + 4 * c + k);
            check(unknown >= -1 && unknown < unknowns, "sides is out of range");
        }
        for (int axis = 0; axis < 2; ++axis) {
            check(load(corners.data() + 4 * c + axis) < load(corners.data() + 4 * c + axis + 2),
                  "corners must be x0, y0, x1, y1 with x0 < x1 and y0 < y1");
        }
    }
    std::vector<double> z(static_cast<std::size_t>(heights.shape(0))), d(z.size());
    for (std::size_t n = 0; n < z.size(); ++n) {
        z[n] = load(heights.data() + n);
        d[n] = load(level_distance.data() + n);
    }
    MeshInput input;
    input.cells = cells;
    input.unknowns = unknowns;
    input.corners = corners.data();
    input.level = level.data();
    input.index = index.data();
    input.sides = sides.data();
    input.grid = grid;
    input.heights = z;
    input.level_distance = d;
    return std::make_unique<Mesh>(input);
}

template <class T>
Array<T> take(const py::handle& object, const char* name) {
    check(py::isinstance<Array<T>>(object), std::string(name) + ": wrong type of array");
    return py::reinterpret_borrow<Array<T>>(object);
}

// The list of tables: per pair of levels a <= b (in the order of Tables::of) a tuple (start, end,
// rho_max, dz, over_rho, far, close), or with `may_be_empty` None, which leaves pieces = 0. The
// pointers stay good as long as the list lives.
Tables tables_of(const py::list& list, int levels, bool may_be_empty = false) {
    check(static_cast<py::ssize_t>(list.size()) == levels * (levels + 1) / 2,
          "tables must have one entry per pair of levels");
    Tables tables(levels);
    std::size_t n = 0;
    for (int high = 0; high < levels; ++high) {
        for (int low = 0; low <= high; ++low, ++n) {
            if (may_be_empty && list[n].is_none()) continue;
            const auto entry = list[n].cast<py::tuple>();
            check(entry.size() == 7, "a table has 7 entries");
            const auto start = take<double>(entry[0], "start");
            const auto end = take<double>(entry[1], "end");
            const auto far = take<double>(entry[5], "far");
            const auto close = take<double>(entry[6], "close");
            check_shape(start, {-1}, "start");
            const py::ssize_t pieces = start.shape(0);
            check(pieces >= 1 && pieces <= 255, "a table has 1 to 255 pieces");
            check_shape(end, {pieces}, "end");
            check_shape(far, {pieces, -1, 4}, "far");
            check_shape(close, {pieces, -1, 4, 4}, "close");
            check(far.shape(1) >= 1 && close.shape(1) >= 1, "a table has at least one power");
            LevelPair& pair = tables.of(low, high);
            pair.pieces = static_cast<int>(pieces);
            pair.start = start.data();
            pair.end = end.data();
            pair.rho_max = entry[2].cast<double>();
            pair.dz = entry[3].cast<double>();
            pair.over_rho = entry[4].cast<bool>();
            pair.far_powers = static_cast<int>(far.shape(1));
            pair.far = far.data();
            pair.close_powers = static_cast<int>(close.shape(1));
            pair.close = close.data();
        }
    }
    return tables;
}

Rules rules_of(const Doubles& data, const Array<std::int32_t>& start, const Mesh& mesh) {
    const auto sides = static_cast<py::ssize_t>(mesh.sides().size());
    check_shape(data, {-1}, "rules");
    check_shape(start, {kMaxPoints + 1, sides * sides}, "start of the rules (one per side class)");
    check(reinterpret_cast<std::uintptr_t>(data.data()) % kLine == 0,
          "the rules must start on a multiple of 64 bytes");
    for (py::ssize_t m = 0; m <= kMaxPoints; ++m) {
        for (py::ssize_t c = 0; c < sides * sides; ++c) {
            const std::int32_t at = load(start.data() + m * sides * sides + c);
            check(at == -1 || (at >= 0 && at + 5 * padded(static_cast<int>(m)) <= data.shape(0)),
                  "start of the rules points outside the rules");
        }
    }
    return {data.data(), start.data(), static_cast<int>(sides)};
}

GaussRules gauss_of(const Doubles& point, const Doubles& weight) {
    check_shape(point, {kMaxNodes + 1, GaussRules::kRow}, "gauss points");
    check_shape(weight, {kMaxNodes + 1, GaussRules::kRow}, "gauss weights");
    return {point.data(), weight.data()};
}

BorderSettings border_of(const py::tuple& t) {
    check(t.size() == 7, "border settings: 7 numbers");
    BorderSettings out;
    out.pair_tol = t[0].cast<double>();
    out.drop = t[1].cast<double>();
    out.segment_tol = t[2].cast<double>();
    out.u_max = t[3].cast<double>();
    out.least = t[4].cast<int>();
    out.most = t[5].cast<int>();
    out.extra = t[6].cast<int>();
    check(out.pair_tol > 0.0 && out.u_max > 0.0 && out.least >= 1 && out.extra >= 0 &&
              out.least <= out.most && out.most + out.extra <= kMaxNodes,
          "border settings out of range");
    return out;
}

FarLaw law_of(const py::tuple& t) {
    check(t.size() == 5, "the law: 5 numbers");
    FarLaw law;
    law.c = t[0].cast<double>();
    law.wave_c = t[1].cast<double>();
    law.wave_d = t[2].cast<double>();
    law.least = t[3].cast<int>();
    law.most = t[4].cast<int>();
    check(law.c > 0.0 && law.wave_d > 0.0 && law.least == 2 && law.most >= law.least &&
              law.most <= kMaxPoints,
          "the law is out of range");
    return law;
}

struct PlaceOf {
    int block;
    int place;
};

std::vector<PlaceOf> places_of(const Mesh& mesh) {  // [cell of the mesh] -> block and place
    std::vector<PlaceOf> places;
    for (int block = 0; block < mesh.blocks(); ++block) {
        for (int c = 0; c < mesh.info(block).count; ++c) {
            const auto cell =
                static_cast<std::size_t>(mesh.cell_of_mesh(mesh.info(block).first + c));
            if (cell >= places.size()) places.resize(cell + 1, {-1, -1});
            places[cell] = {block, c};
        }
    }
    return places;
}

// What `fill` and `port_integrals` take alike; the pointers stay good as long as the arrays live.
FillInput input_of(const Mesh& mesh, const Tables& tables, const Doubles& rules,
                   const Array<std::int32_t>& start, const Doubles& point, const Doubles& weight,
                   const py::tuple& border, const py::tuple& law, double wave_number,
                   double far_tol, int threads) {
    check(threads >= 1, "threads must be >= 1");
    FillInput input;
    input.mesh = &mesh;
    input.tables = &tables;
    input.rules = rules_of(rules, start, mesh);
    input.gauss = gauss_of(point, weight);
    input.border = border_of(border);
    input.law = law_of(law);
    input.wave_number = wave_number;
    input.far_tol = far_tol;
    input.threads = threads;
    return input;
}

py::tuple fill_error(const Status& status) {
    return py::make_tuple(static_cast<int>(status.error()), status.a(), status.p(), status.q(),
                          Complex(status.re(), status.im()));
}

// AD-126, AD-127b, AD-127c, AD-145c: converts the arguments and calls fill.
py::tuple fill_call(const Mesh& mesh, const py::list& tables, const Doubles& rules,
                    const Array<std::int32_t>& start, const Doubles& point, const Doubles& weight,
                    const py::tuple& border, const py::tuple& law, double wave_number,
                    double far_tol, const py::tuple& factors, int threads) {
    const Tables of = tables_of(tables, static_cast<int>(mesh.heights().size()));
    check(factors.size() == 2, "factors: 2 numbers");
    FillInput input = input_of(mesh, of, rules, start, point, weight, border, law, wave_number,
                               far_tol, threads);
    input.factors = {factors[0].cast<double>(), factors[1].cast<double>()};
    FillReport report;
    Status status;
    std::unique_ptr<TileMatrix> matrix;
    {
        py::gil_scoped_release release;
        matrix = pymom::fill(input, report, status);
    }
    if (status.failed()) return py::make_tuple(py::none(), fill_error(status));
    py::dict out;
    out["near_integrals"] = report.near_integrals;
    out["far_integrals"] = report.far_integrals;
    out["largest_cell_d"] = report.largest_cell_d;
    out["classes"] = report.classes;
    out["seconds_close"] = report.seconds_close;
    out["seconds_clear"] = report.seconds_clear;
    out["seconds_blocks"] = report.seconds_blocks;
    return py::make_tuple(py::cast(std::move(matrix)), out);
}

// AD-152, AD-153: converts the arguments and calls port_integrals. feed: cells of the mesh, ascending;
// cells: those of the whole mesh. (values, close, report), or (None, None, error).
py::tuple port_call(const Mesh& mesh, const py::list& tables, const Doubles& rules,
                    const Array<std::int32_t>& start, const Doubles& point, const Doubles& weight,
                    const py::tuple& border, const py::tuple& law, double wave_number,
                    double far_tol, const Array<std::int64_t>& feed, std::int64_t cells,
                    int threads) {
    const Tables of = tables_of(tables, static_cast<int>(mesh.heights().size()), true);
    PortInput input;
    input.fill = input_of(mesh, of, rules, start, point, weight, border, law, wave_number, far_tol,
                          threads);
    check_shape(feed, {-1}, "feed");
    const std::vector<PlaceOf> places = places_of(mesh);
    check(cells >= static_cast<std::int64_t>(places.size()), "cells is below a cell of the mesh");
    std::vector<std::int64_t> feeds(static_cast<std::size_t>(feed.shape(0)));
    for (std::size_t n = 0; n < feeds.size(); ++n) {
        feeds[n] = load(feed.data() + n);
        check(feeds[n] >= 0 && feeds[n] < static_cast<std::int64_t>(places.size()) &&
                  places[static_cast<std::size_t>(feeds[n])].block >= 0,
              "a feed cell is not in the mesh");
        check(n == 0 || feeds[n - 1] < feeds[n], "feed must ascend");
        const int level = mesh.info(places[static_cast<std::size_t>(feeds[n])].block).level;
        for (int block = 0; block < mesh.blocks(); ++block) {
            check(of.of(level, mesh.info(block).level).pieces > 0,
                  "no table for the level of a feed cell and that of a cell");
        }
    }
    input.feed = feeds.data();
    input.feeds = static_cast<int>(feeds.size());
    input.cells = cells;
    const std::vector<py::ssize_t> shape = {feed.shape(0), static_cast<py::ssize_t>(cells)};
    py::array_t<Complex> values(shape);
    py::array_t<std::uint8_t> close(shape);
    // a complex number is a pair of doubles
    double* numbers = reinterpret_cast<double*>(values.mutable_data());
    std::uint8_t* flags = close.mutable_data();
    FillReport report;
    Status status;
    {
        py::gil_scoped_release release;
        port_integrals(input, numbers, flags, report, status);
    }
    if (status.failed()) return py::make_tuple(py::none(), py::none(), fill_error(status));
    py::dict out;
    out["classes"] = report.classes;
    out["seconds_close"] = report.seconds_close;
    out["seconds_blocks"] = report.seconds_blocks;
    return py::make_tuple(values, close, out);
}

// ---- for the tests ----------------------------------------------------------------------------

// Every far pair of every pair of blocks, in the order of classify.
template <class Each>
void each_far(const Mesh& mesh, const Tables& tables, const Limits& limits, Each&& each) {
    std::vector<Pair> far(std::size_t{kBlock} * kBlock);
    std::vector<ClosePair> close(std::size_t{kBlock} * kBlock);
    for (int p = 0; p < mesh.blocks(); ++p) {
        for (int q = p; q < mesh.blocks(); ++q) {
            const LevelPair& kernels = tables.of(mesh.info(p).level, mesh.info(q).level);
            const Counts counts =
                classify(mesh, kernels, limits, p, q, far.data(), close.data());
            for (int n = 0; n < counts.far; ++n) each(p, q, kernels, far[n]);
        }
    }
}

py::array_t<std::int64_t> test_points(const Mesh& mesh, const py::list& tables,
                                      const py::tuple& law, double wave_number, double far_tol) {
    const Tables of = tables_of(tables, static_cast<int>(mesh.heights().size()));
    const Limits limits(mesh.sides(), wave_number, far_tol, law_of(law));
    std::vector<std::int64_t> rows;
    each_far(mesh, of, limits, [&](int p, int q, const LevelPair&, const Pair& pair) {
        rows.insert(rows.end(), {mesh.cell_of_mesh(mesh.info(p).first + pair.p),
                                 mesh.cell_of_mesh(mesh.info(q).first + pair.q), pair.points_x,
                                 pair.points_y});
    });
    py::array_t<std::int64_t> out({static_cast<py::ssize_t>(rows.size() / 4), py::ssize_t{4}});
    std::copy(rows.begin(), rows.end(), out.mutable_data());
    return out;
}

// Every far pair: (cell p, cell q, m_x, m_y, first piece, last piece) and its 16 integrals.
py::tuple test_far(const Mesh& mesh, const py::list& tables, const Doubles& rules,
                   const Array<std::int32_t>& start, const py::tuple& law, double wave_number,
                   double far_tol) {
    const Tables of = tables_of(tables, static_cast<int>(mesh.heights().size()));
    const Rules numbers = rules_of(rules, start, mesh);
    const Limits limits(mesh.sides(), wave_number, far_tol, law_of(law));
    Buffer<Group> group(1);
    std::vector<std::int64_t> rows;
    std::vector<double> values;
    each_far(mesh, of, limits, [&](int p, int q, const LevelPair& kernels, const Pair& pair) {
        const int sides = numbers.sides * numbers.sides;
        check(numbers.start[pair.points_x * sides + pair.rule_x] >= 0 &&
                  numbers.start[pair.points_y * sides + pair.rule_y] >= 0,
              "the rules do not hold the points of a pair");
        load_group(&pair, 1, numbers, group[0]);
        evaluate_group(kernels, pair.points_x, pair.points_y, pair.first_piece, pair.last_piece, 1,
                       group[0]);
        rows.insert(rows.end(), {mesh.cell_of_mesh(mesh.info(p).first + pair.p),
                                 mesh.cell_of_mesh(mesh.info(q).first + pair.q), pair.points_x,
                                 pair.points_y, pair.first_piece, pair.last_piece});
        for (int n = 0; n < kIntegrals; ++n) values.push_back(group[0].result[n][0]);
    });
    const auto count = static_cast<py::ssize_t>(rows.size() / 6);
    py::array_t<std::int64_t> info({count, py::ssize_t{6}});
    std::copy(rows.begin(), rows.end(), info.mutable_data());
    py::array_t<double> out({count, py::ssize_t{kIntegrals}});
    std::copy(values.begin(), values.end(), out.mutable_data());
    return py::make_tuple(info, out);
}

// The 16 integrals of the classes of given cell pairs (p, q), by the cells' indices in the mesh.
py::array_t<double> test_classes(const Mesh& mesh, const py::list& tables, const Doubles& point,
                                 const Doubles& weight, const py::tuple& border,
                                 const Array<std::int64_t>& pairs) {
    check_shape(pairs, {-1, 2}, "pairs");
    const Tables of = tables_of(tables, static_cast<int>(mesh.heights().size()));
    const GaussRules gauss = gauss_of(point, weight);
    const BorderSettings settings = border_of(border);
    const std::vector<PlaceOf> places = places_of(mesh);
    const int sides = static_cast<int>(mesh.sides().size());
    Buffer<CloseWork> work(1);
    py::array_t<double> out({pairs.shape(0), py::ssize_t{kIntegrals}});
    for (py::ssize_t n = 0; n < pairs.shape(0); ++n) {
        PlaceOf cell[2];
        for (int k = 0; k < 2; ++k) {
            const std::int64_t index = load(pairs.data() + 2 * n + k);
            check(index >= 0 && index < static_cast<std::int64_t>(places.size()) &&
                      places[static_cast<std::size_t>(index)].block >= 0,
                  "no such cell");
            cell[k] = places[static_cast<std::size_t>(index)];
        }
        const Cells& a = mesh.cells(cell[0].block);
        const Cells& b = mesh.cells(cell[1].block);
        const std::int64_t* at_p = mesh.corners(mesh.info(cell[0].block).first + cell[0].place);
        const std::int64_t* at_q = mesh.corners(mesh.info(cell[1].block).first + cell[1].place);
        const ClassKey key = {a.side_x[cell[0].place] * sides + b.side_x[cell[1].place],
                              a.side_y[cell[0].place] * sides + b.side_y[cell[1].place],
                              mesh.info(cell[0].block).level,
                              mesh.info(cell[1].block).level,
                              at_q[0] - at_p[0],
                              at_q[1] - at_p[1]};
        double values[kIntegrals];
        close_integrals(key, mesh, of.of(key.level_p, key.level_q), gauss, settings, work[0],
                        values);
        std::copy(values, values + kIntegrals, out.mutable_data() + n * kIntegrals);
    }
    return out;
}

// Kernels and repeated integrals of the pair of levels (a, b) at distances: far (n, 4) K, G (re, im)
// by the far code, and (n, 4, 4) Hat H_2 ... H_5 (re G, im G, re K, im K) by the close code.
// `blend`: the far code gets all pieces for every distance instead of the one that holds it.
py::tuple test_table(const py::list& tables, int levels, int level_a, int level_b,
                     const Doubles& rho, bool blend) {
    check(levels >= 1 && level_a >= 0 && level_a < levels && level_b >= 0 && level_b < levels,
          "no such level");
    check_shape(rho, {-1}, "rho");
    const Tables of = tables_of(tables, levels);
    const LevelPair& kernels = of.of(level_a, level_b);
    const py::ssize_t count = rho.shape(0);
    py::array_t<double> far({count, py::ssize_t{4}});
    py::array_t<double> repeated({count, py::ssize_t{4}, py::ssize_t{4}});
    Buffer<Group> group(1);
    for (py::ssize_t n = 0; n < count; ++n) {
        const double at = load(rho.data() + n);
        Group& g = group[0];
        for (int lane = 0; lane < kLanes; ++lane) {
            g.x0[lane] = at;
            g.y0[lane] = 0.0;
            for (int row = 0; row < 5; ++row) {
                g.x[0][row][lane] = g.y[0][row][lane] = row == 0 ? 0.0 : 1.0;
            }
        }
        int piece = 0;
        while (piece + 1 < kernels.pieces && load(kernels.start + piece + 1) <= at) ++piece;
        evaluate_group(kernels, 1, 1, blend ? 0 : piece, blend ? kernels.pieces - 1 : piece, 1, g);
        double* out = far.mutable_data() + 4 * n;
        out[0] = g.result[0][0];
        out[1] = g.result[8][0];
        out[2] = g.result[1][0];
        out[3] = g.result[9][0];
        for (int first = 0; first < 2; ++first) {
            Vec h[3][4];
            repeated_at(kernels, Vec(at), first, h);
            for (int k = 0; k < 3; ++k) {
                for (int value = 0; value < 4; ++value) {
                    repeated.mutable_data()[16 * n + 4 * (first + k) + value] = h[k][value][0];
                }
            }
        }
    }
    return py::make_tuple(far, repeated);
}

py::dict test_layout() {
    Buffer<Group> group(1);
    const Group& g = group[0];
    const auto at = [](const void* address) { return reinterpret_cast<std::uintptr_t>(address); };
    py::dict arrays;
    const auto add = [&](const char* name, const void* address, std::size_t bytes) {
        arrays[name] = py::make_tuple(at(address), bytes);
    };
    add("x0", g.x0, sizeof g.x0);
    add("y0", g.y0, sizeof g.y0);
    add("x", g.x, sizeof g.x);
    add("y", g.y, sizeof g.y);
    add("value", g.value, sizeof g.value);
    add("second", g.second, sizeof g.second);
    add("over_rho", g.over_rho, sizeof g.over_rho);
    add("scaled", g.scaled, sizeof g.scaled);
    add("rho", g.rho, sizeof g.rho);
    add("result", g.result, sizeof g.result);
    py::dict sizes;
    sizes["Pair"] = sizeof(Pair);
    sizes["Group"] = sizeof(Group);
    sizes["BlockIntegrals"] = sizeof(BlockIntegrals);
    sizes["Cells"] = sizeof(Cells);
    sizes["ClassKey"] = sizeof(ClassKey);
    py::dict out;
    out["sizes"] = sizes;
    out["group"] = arrays;
    out["places"] = Group::kPlaces;
    out["lanes"] = kGroup;
    out["register"] = kLanes;
    out["line"] = kLine;
    return out;
}

// ---- the compressed solve (WP-10b) ------------------------------------------------------------

using Fortran = py::array_t<Complex, py::array::f_style | py::array::forcecast>;

// The addresses of BLAS and LAPACK from SciPy. A capsule's name holds the argument list: the
// integers there must be "int *". Returns "" or why the solve cannot be used.
struct Routine {
    const char* module;
    const char* name;
    int arguments;
    std::vector<int> integers;
    void (**target)();
};

std::string load_linear_algebra() {
    using Function = void (*)();
    const auto slot = [](auto& pointer) { return reinterpret_cast<Function*>(&pointer); };
    LinearAlgebra& to = linear_algebra;
    const std::vector<Routine> routines = {
        {"cython_blas", "cgemm", 13, {2, 3, 4, 7, 9, 12}, slot(to.cgemm)},
        {"cython_blas", "zgemm", 13, {2, 3, 4, 7, 9, 12}, slot(to.zgemm)},
        {"cython_lapack", "cgeqrf", 8, {0, 1, 3, 6, 7}, slot(to.cgeqrf)},
        {"cython_lapack", "cungqr", 9, {0, 1, 2, 4, 7, 8}, slot(to.cungqr)},
        {"cython_lapack", "zheevd", 13, {2, 4, 7, 9, 10, 11, 12}, slot(to.zheevd)},
        {"cython_lapack", "zgetrf", 6, {0, 1, 3, 4, 5}, slot(to.zgetrf)},
        {"cython_lapack", "zgetri", 7, {0, 2, 3, 5, 6}, slot(to.zgetri)},
    };
    std::vector<std::pair<Function*, Function>> found;
    try {
        for (const Routine& routine : routines) {
            const std::string where = std::string("scipy.linalg.") + routine.module;
            const py::dict capsules =
                py::module_::import(where.c_str()).attr("__pyx_capi__").cast<py::dict>();
            if (!capsules.contains(routine.name)) {
                return where + " has no routine " + routine.name;
            }
            const py::object capsule = capsules[routine.name];
            const char* signature = PyCapsule_GetName(capsule.ptr());
            if (signature == nullptr) {
                PyErr_Clear();
                return where + "." + routine.name + " is not a capsule";
            }
            const std::string text = signature;
            const std::size_t open = text.find('('), close = text.rfind(')');
            if (open == std::string::npos || close == std::string::npos || close < open) {
                return where + "." + routine.name + " has an unknown argument list: " + text;
            }
            std::vector<std::string> arguments;
            std::size_t from = open + 1;
            while (from <= close) {
                std::size_t end = text.find(',', from);
                if (end == std::string::npos || end > close) end = close;
                std::string one = text.substr(from, end - from);
                const std::size_t first = one.find_first_not_of(' ');
                const std::size_t last = one.find_last_not_of(' ');
                arguments.push_back(first == std::string::npos ? ""
                                                               : one.substr(first, last - first + 1));
                from = end + 1;
            }
            if (static_cast<int>(arguments.size()) != routine.arguments) {
                return where + "." + routine.name + " has another number of arguments: " + text;
            }
            for (const int n : routine.integers) {
                if (arguments[static_cast<std::size_t>(n)] != "int *") {
                    return where + "." + routine.name + " takes " +
                           arguments[static_cast<std::size_t>(n)] + " where int * is needed";
                }
            }
            void* address = PyCapsule_GetPointer(capsule.ptr(), signature);
            if (address == nullptr) {
                PyErr_Clear();
                return where + "." + routine.name + " has no address";
            }
            found.emplace_back(routine.target, reinterpret_cast<Function>(address));
        }
    } catch (const py::error_already_set& error) {
        return error.what();
    }
    for (const auto& [target, address] : found) *target = address;
    return "";
}

std::string solve_reason;  // "" or why the solve cannot be used; set when the module is loaded

void check_solve_available() {
    if (!solve_reason.empty()) {
        throw std::runtime_error("the compressed solve cannot be used: " + solve_reason);
    }
}

constexpr const char* kReleased = "the matrix of these factors was released (Factors.release_matrix)";

struct PyLoops {
    py::object matrix;  // the matrix whose numbering the rows use; none after release_matrix
    std::unique_ptr<Loops> loops;
};

struct PyFactors {
    py::object matrix, loops;  // kept alive for `scaled`; matrix: none after release_matrix
    std::unique_ptr<ScaledMatrix> scaled;
    std::unique_ptr<CompressedFactors> factors;
    int threads = 1;
    // What reads the matrix through `scaled` without the lock of Python holds this shared,
    // release_matrix alone. Never wait for it with the lock of Python held.
    mutable std::shared_mutex reads_matrix;
};

std::unique_ptr<PyLoops> make_loops(py::object matrix, const Array<std::int64_t>& start,
                                    const Array<std::int32_t>& row, const Array<std::int8_t>& sign,
                                    const Doubles& place, int block) {
    const TileMatrix& matrix_of = matrix.cast<const TileMatrix&>();
    const auto n = static_cast<py::ssize_t>(matrix_of.unknowns());
    check(block >= 1, "block must be >= 1");
    check_shape(start, {n + 1}, "start");
    check_shape(row, {-1}, "row");
    check_shape(sign, {row.shape(0)}, "sign");
    check_shape(place, {n, 2}, "place");
    std::vector<std::int64_t> starts(static_cast<std::size_t>(n) + 1);
    for (py::ssize_t j = 0; j <= n; ++j) starts[static_cast<std::size_t>(j)] = load(start.data() + j);
    check(starts[0] == 0 && starts[static_cast<std::size_t>(n)] == row.shape(0),
          "start must go from 0 to the number of entries");
    for (py::ssize_t j = 0; j < n; ++j) {
        check(starts[static_cast<std::size_t>(j)] < starts[static_cast<std::size_t>(j) + 1],
              "every column of T needs an entry");
    }
    std::vector<std::int32_t> rows(static_cast<std::size_t>(row.shape(0)));
    std::vector<std::int8_t> signs(rows.size());
    for (std::size_t e = 0; e < rows.size(); ++e) {
        rows[e] = load(row.data() + e);
        signs[e] = load(sign.data() + e);
        check(rows[e] >= 0 && rows[e] < n, "row is out of range");
        check(signs[e] == 1 || signs[e] == -1, "sign must be +1 or -1");
    }
    std::vector<double> places(static_cast<std::size_t>(2 * n));
    for (std::size_t i = 0; i < places.size(); ++i) {
        places[i] = load(place.data() + i);
        check(std::isfinite(places[i]), "place must be finite");
    }
    LoopInput input;
    input.unknowns = n;
    input.start = starts.data();
    input.row = rows.data();
    input.sign = signs.data();
    input.place = places.data();
    auto out = std::make_unique<PyLoops>();
    out->loops = std::make_unique<Loops>(input, matrix_of.numbering(), block);
    out->matrix = std::move(matrix);
    return out;
}

// The matrix of the loop unknowns for the loops of `matrix`; throws after an error that is not
// "singular".
std::unique_ptr<ScaledMatrix> scaled_of(const py::object& matrix, const PyLoops& loops, int threads,
                                        Status& status) {
    check_solve_available();
    check(!loops.matrix.is_none(), kReleased);
    check(loops.matrix.is(matrix), "the loops were made for another matrix");
    const TileMatrix& matrix_of = matrix.cast<const TileMatrix&>();
    std::unique_ptr<ScaledMatrix> scaled;
    {
        py::gil_scoped_release release;
        scaled = std::make_unique<ScaledMatrix>(matrix_of, *loops.loops, threads, status);
    }
    return scaled;
}

py::object error_of(const Status& status) {
    if (status.error() == Error::no_memory) throw std::bad_alloc();
    if (status.error() != Error::singular) {
        throw std::runtime_error("internal error of the compressed solve");
    }
    py::dict error;
    error["a"] = status.a();
    error["p"] = status.p();
    return error;
}

py::tuple factorise_call(py::object matrix, py::object loops, const py::tuple& settings) {
    check(settings.size() == 4, "settings: tolerance, check vectors, seed, threads");
    CompressedSettings out;
    out.tolerance = settings[0].cast<double>();
    out.check_vectors = settings[1].cast<int>();
    out.seed = settings[2].cast<std::uint64_t>();
    out.threads = settings[3].cast<int>();
    check(out.tolerance >= 0.0 && std::isfinite(out.tolerance), "tolerance must be >= 0");
    check(out.check_vectors >= 1 && out.check_vectors <= kFirstVectors - 16,
          "check vectors must be 1 ... 40");
    check(out.threads >= 1, "threads must be >= 1");
    const PyLoops& loops_of = loops.cast<const PyLoops&>();
    Status status;
    auto factors = std::make_unique<PyFactors>();
    factors->scaled = scaled_of(matrix, loops_of, out.threads, status);
    if (!status.failed()) {
        py::gil_scoped_release release;
        factors->factors = pymom::factorise(*factors->scaled, out, status);
    }
    if (status.failed()) return py::make_tuple(py::none(), error_of(status));
    factors->matrix = std::move(matrix);
    factors->loops = std::move(loops);
    factors->threads = out.threads;
    const FactorReport& report = factors->factors->report();
    py::dict numbers;
    numbers["blocks"] = report.blocks;
    numbers["full_blocks"] = report.full_blocks;
    numbers["enlarged"] = report.enlarged;
    numbers["numbers"] = report.numbers;
    numbers["seconds"] = report.seconds;
    numbers["block"] = factors->factors->block();
    return py::make_tuple(py::cast(std::move(factors)), numbers);
}

// A vector or a matrix of `unknowns` rows as columns; its shape is kept in `shape`.
std::int64_t columns_of(const Fortran& b, std::int64_t unknowns, const char* name) {
    check(b.ndim() == 1 || b.ndim() == 2, std::string(name) + " must have one or two dimensions");
    check(b.shape(0) == unknowns, std::string(name) + " must have one row per unknown");
    return b.ndim() == 2 ? b.shape(1) : 1;
}

Fortran like(const Fortran& b) {
    std::vector<py::ssize_t> shape(b.shape(), b.shape() + b.ndim());
    return Fortran(shape);
}

enum class Apply { to_solve, from_solve, times };

Fortran apply(const ScaledMatrix& scaled, const Fortran& x, Apply what, int threads) {
    const std::int64_t n = scaled.unknowns(), k = columns_of(x, n, "x");
    Fortran y = like(x);
    const Columns<const Complex> in{x.data(), n, k, n};
    const Columns<Complex> out{y.mutable_data(), n, k, n};
    py::gil_scoped_release release;
    if (what == Apply::to_solve) scaled.to_solve(in, out);
    if (what == Apply::from_solve) scaled.from_solve(in, out);
    if (what == Apply::times) scaled.multiply(in, out, threads);
    return y;
}

// T s F^-1 s T^T b, order of the mesh.
Fortran factors_solve(const PyFactors& self, const Fortran& b) {
    const std::int64_t n = self.scaled->unknowns(), k = columns_of(b, n, "B");
    Fortran x = like(b);
    const Columns<const Complex> in{b.data(), n, k, n};
    const Columns<Complex> out{x.mutable_data(), n, k, n};
    std::vector<Complex> first(static_cast<std::size_t>(n * k)), second(first.size());
    py::gil_scoped_release release;
    self.scaled->to_solve(in, {first.data(), n, k, n});
    self.factors->solve({first.data(), n, k, n}, {second.data(), n, k, n}, self.threads);
    self.scaled->from_solve({second.data(), n, k, n}, out);
    return x;
}

// The matrix given up: by the factors and by their loops, so that its memory is free if nobody else
// holds it. Waits for a `refine` in another thread. A second call does nothing.
void release_matrix(PyFactors& self) {
    {
        py::gil_scoped_release release;
        const std::unique_lock lock(self.reads_matrix);
        self.scaled->release_matrix();
    }
    self.matrix = py::none();
    self.loops.cast<PyLoops&>().matrix = py::none();
}

py::tuple refine_call(py::object matrix, const PyFactors& factors, const py::tuple& settings,
                      const Fortran& b, const py::object& z_dir) {
    check(!factors.matrix.is_none(), kReleased);
    check(factors.matrix.is(matrix), "the factors were made for another matrix");
    check(settings.size() == 4, "settings: goal of Z, goal of the residual, most, threads");
    RefineSettings out;
    out.goal_z = settings[0].cast<double>();
    out.goal_residual = settings[1].cast<double>();
    out.most = settings[2].cast<int>();
    out.threads = settings[3].cast<int>();
    check(out.goal_z >= 0.0 && out.goal_residual >= 0.0 && out.most >= 0 && out.threads >= 1,
          "settings out of range");
    const TileMatrix& matrix_of = matrix.cast<const TileMatrix&>();
    const std::int64_t n = factors.scaled->unknowns(), k = columns_of(b, n, "B");
    Fortran x = like(b);
    const bool ports = !z_dir.is_none();
    std::vector<Complex> direct;
    py::object z = py::none();
    Complex* z_data = nullptr;
    if (ports) {
        const Fortran given = z_dir.cast<Fortran>();
        check(given.ndim() == 2 && given.shape(0) == k && given.shape(1) == k,
              "z_dir must be k x k");
        direct.assign(given.data(), given.data() + k * k);
        Fortran made({static_cast<py::ssize_t>(k), static_cast<py::ssize_t>(k)});
        z_data = made.mutable_data();
        std::fill(z_data, z_data + k * k, Complex(0.0));
        z = made;
    }
    Status status;
    RefineReport report;
    const Columns<const Complex> in{b.data(), n, k, n};
    const Columns<Complex> solution{x.mutable_data(), n, k, n};
    bool released = false;  // by another thread since the first check
    {
        py::gil_scoped_release release;
        const std::shared_lock lock(factors.reads_matrix);
        released = !factors.scaled->has_matrix();
        if (!released) {
            report = pymom::refine(matrix_of, *factors.scaled, *factors.factors, out, in, solution,
                                   ports ? direct.data() : nullptr, z_data, status);
        }
    }
    check(!released, kReleased);
    if (status.failed()) return py::make_tuple(py::none(), py::none(), error_of(status));
    py::dict numbers;
    numbers["corrections"] = report.corrections;
    numbers["reached"] = report.reached;
    numbers["residual"] = report.residual;
    numbers["change"] = report.change;
    return py::make_tuple(x, z, numbers);
}

py::dict test_row(const PyFactors& self, std::int64_t i) {
    const CompressedFactors& factors = *self.factors;
    check(i >= 0 && i < factors.block_rows(), "no such block row");
    const CompressedFactors::Row& row = factors.row(i);
    const py::ssize_t block = factors.block();
    const py::ssize_t rank = static_cast<py::ssize_t>(row.start.back());
    const py::ssize_t p = static_cast<py::ssize_t>(
        std::min<std::int64_t>(block, factors.unknowns() - i * block));
    using Single = py::array_t<C32, py::array::f_style>;
    Single u({block, rank}), v({block, rank});
    if (rank > 0) {
        std::copy(row.u.begin(), row.u.begin() + block * rank, u.mutable_data());
        std::copy(row.v.begin(), row.v.begin() + block * rank, v.mutable_data());
    }
    Fortran inverse({p, p});
    std::copy(factors.inverse(i), factors.inverse(i) + p * p, inverse.mutable_data());
    py::dict out;
    out["u"] = u;
    out["v"] = v;
    out["start"] = row.start;
    out["full"] = std::vector<int>(row.full.begin(), row.full.end());
    out["inverse"] = inverse;
    return out;
}

// ---- the Sommerfeld integrals (WP-10d-1) --------------------------------------------------------

// The addresses of the Bessel functions from SciPy. The name of a capsule holds the types of the
// function, compared as a whole. Returns "" or why the integrals cannot be used.
std::string load_bessel() {
    struct Wanted {
        const char* name;
        const char* signature;
        void (**target)();
    };
    using Function = void (*)();
    const auto slot = [](auto& pointer) { return reinterpret_cast<Function*>(&pointer); };
    const char* const real = "double (double, int __pyx_skip_dispatch)";
    const Wanted all[] = {
        {"__pyx_fuse_0jv",
         "__pyx_t_double_complex (double, __pyx_t_double_complex, int __pyx_skip_dispatch)",
         slot(bessel.jv)},
        {"j0", real, slot(bessel.j0)},
        {"j1", real, slot(bessel.j1)},
    };
    const std::string where = "scipy.special.cython_special";
    std::vector<Function> found;
    try {
        const py::dict capsules =
            py::module_::import(where.c_str()).attr("__pyx_capi__").cast<py::dict>();
        for (const Wanted& one : all) {
            if (!capsules.contains(one.name)) return where + " has no function " + one.name;
            const py::object capsule = capsules[one.name];
            const char* signature = PyCapsule_GetName(capsule.ptr());
            if (signature == nullptr) {
                PyErr_Clear();
                return where + "." + one.name + " is not a capsule";
            }
            if (std::string(signature) != one.signature) {
                return where + "." + one.name + " has another signature: " + signature;
            }
            void* address = PyCapsule_GetPointer(capsule.ptr(), signature);
            if (address == nullptr) {
                PyErr_Clear();
                return where + "." + one.name + " has no address";
            }
            found.push_back(reinterpret_cast<Function>(address));
        }
    } catch (const py::error_already_set& error) {
        return error.what();
    }
    for (std::size_t n = 0; n < found.size(); ++n) *all[n].target = found[n];
    return "";
}

std::string integral_reason;  // "" or why the integrals cannot be used; set as solve_reason

// The arguments of `integrate` and `test_spectral`: dictionaries with the names of integral.hpp; a
// missing name is a KeyError. The arrays are copied, so nothing of Python is read without the lock.
struct StackData {
    explicit StackData(const py::dict& from) {
        check(integral_reason.empty(), "the integrals cannot be used: " + integral_reason);
        const auto heights = take<double>(from["height"], "height");
        check_shape(heights, {-1}, "height");
        const py::ssize_t layers = heights.shape(0) - 1;
        check(layers >= 1 && layers <= kMaxLayers, "the stack must have 1 to 32 layers");
        for (py::ssize_t n = 0; n <= layers; ++n) height[n] = load(heights.data() + n);
        for (auto& [name, to] : {std::pair<const char*, Complex*>{"eps_t", eps_t},
                                 {"eps_z", eps_z}, {"mu_t", mu_t}, {"mu_z", mu_z}}) {
            const auto values = take<Complex>(from[name], name);
            check_shape(values, {layers}, name);
            for (py::ssize_t n = 0; n < layers; ++n) to[n] = load(values.data() + n);
        }
        const int bottom = from["bottom"].cast<int>(), top = from["top"].cast<int>();
        check(bottom >= 0 && bottom <= 2 && top >= 0 && top <= 1, "bottom or top is out of range");
        stack.layers = static_cast<int>(layers);
        stack.height = height;
        stack.eps_t = eps_t, stack.eps_z = eps_z, stack.mu_t = mu_t, stack.mu_z = mu_z;
        stack.bottom = static_cast<End>(bottom), stack.top = static_cast<End>(top);
        stack.z_s = from["z_s"].cast<Complex>();
        stack.omega = from["omega"].cast<double>();
        stack.eps_0 = from["eps_0"].cast<double>(), stack.mu_0 = from["mu_0"].cast<double>();
        stack.k0 = from["k0"].cast<double>(), stack.k_s = from["k_s"].cast<double>();
        stack.a = from["a"].cast<double>();
    }
    StackData(const StackData&) = delete;
    StackData& operator=(const StackData&) = delete;

    LayerStack stack;

  private:
    double height[kMaxLayers + 1];
    Complex eps_t[kMaxLayers], eps_z[kMaxLayers], mu_t[kMaxLayers], mu_z[kMaxLayers];
};

Integrand integrand_of(const py::dict& from) {
    const int kernel = from["kernel"].cast<int>();
    check(kernel >= 0 && kernel <= 2, "kernel is out of range");
    Integrand to;
    to.kernel = static_cast<Kernel>(kernel);
    to.z = from["z"].cast<double>(), to.z_source = from["z_source"].cast<double>();
    to.z_g = from["z_g"].cast<double>(), to.z_p = from["z_p"].cast<double>();
    to.subtract = from["subtract"].cast<bool>();
    to.c_s = from["c_s"].cast<Complex>();
    to.zeta = from["zeta"].cast<double>();
    return to;
}

DriverSettings driver_settings_of(const py::dict& from, const Doubles& point,
                                  const Doubles& weight) {
    check_shape(point, {kPanelPoints}, "point");
    check_shape(weight, {kPanelPoints}, "weight");
    const auto path = from["path"].cast<py::dict>(), tail = from["tail"].cast<py::dict>();
    const auto number = [](const py::dict& of, const char* name) { return of[name].cast<double>(); };
    DriverSettings to;
    to.path = {.c_h = number(path, "c_h"),
               .tau = number(path, "tau"),
               .tau_s = number(path, "tau_s"),
               .stagnation = number(path, "stagnation"),
               .c_e = number(path, "c_e"),
               .least = path["least"].cast<std::int64_t>(),
               .most = path["most"].cast<std::int64_t>(),
               .least_node = number(path, "least_node")};
    to.tail = {.alpha = number(tail, "alpha"),
               .tau = number(tail, "tau"),
               .c_z = number(tail, "c_z"),
               .last_panel = number(tail, "last_panel"),
               .c_cut = number(tail, "c_cut"),
               .residual = number(tail, "residual"),
               .c_e = number(tail, "c_e"),
               .bessel_rounding = number(tail, "bessel_rounding"),
               .c_r = number(tail, "c_r"),
               .tau_s = number(tail, "tau_s"),
               .k_max = tail["k_max"].cast<int>(),
               .j_max = tail["j_max"].cast<int>(),
               .order = tail["order"].cast<int>(),
               .max_panels = tail["max_panels"].cast<std::int64_t>()};
    to.retry = from["retry"].cast<bool>();
    to.c_retry = number(from, "c_retry"), to.g_p = number(from, "g_p");
    to.path_floor = number(from, "path_floor"), to.separation = number(from, "separation");
    to.g_t = number(from, "g_t");
    return to;
}

// (value, error, scale, failure), one entry per distance.
py::tuple integrate_call(const py::dict& stack_, const py::dict& integrand_,
                         const py::dict& settings_, const Doubles& rho_, int threads) {
    const StackData stack(stack_);
    const Integrand integrand = integrand_of(integrand_);
    const auto point = take<double>(settings_["point"], "point");
    const auto weight = take<double>(settings_["weight"], "weight");
    DriverSettings settings = driver_settings_of(settings_, point, weight);
    double points[kPanelPoints], weights[kPanelPoints];
    for (int i = 0; i < kPanelPoints; ++i) {
        points[i] = load(point.data() + i);
        weights[i] = load(weight.data() + i);
    }
    settings.point = points, settings.weight = weights;
    check_shape(rho_, {-1}, "rho");
    check(threads >= 1, "threads must be >= 1");
    check(rho_.shape(0) < (py::ssize_t{1} << 30), "too many distances");
    const auto count = static_cast<std::size_t>(rho_.shape(0));
    std::vector<double> rho(count);
    for (std::size_t n = 0; n < count; ++n) {
        rho[n] = load(rho_.data() + n);
        check(rho[n] >= 0.0 && std::isfinite(rho[n]), "rho must be finite and >= 0");
    }
    std::vector<IntegralValue> out(count);
    {
        py::gil_scoped_release release;
        pymom::integrate(stack.stack, integrand, settings, rho.data(), static_cast<int>(count),
                         threads, out.data());
    }
    const auto length = static_cast<py::ssize_t>(count);
    py::array_t<Complex> value(length);
    Doubles error(length), scale(length);
    py::array_t<std::int32_t> failure(length);
    for (std::size_t n = 0; n < count; ++n) {
        value.mutable_data()[n] = out[n].value;
        error.mutable_data()[n] = out[n].error;
        scale.mutable_data()[n] = out[n].scale;
        failure.mutable_data()[n] = static_cast<std::int32_t>(out[n].failure);
    }
    return py::make_tuple(value, error, scale, failure);
}

// ---- failures for the tests: the n-th call of LAPACK throws std::bad_alloc ----------------------

LinearAlgebra real_linear_algebra;
bool wrapped = false;
std::atomic<std::int64_t> lapack_calls{0}, fail_at{-1};

void count_call() {
    if (lapack_calls.fetch_add(1) == fail_at.load()) throw std::bad_alloc();
}

void failing_zgetrf(const int* m, const int* n, C64* a, const int* lda, int* pivot, int* info) {
    count_call();
    real_linear_algebra.zgetrf(m, n, a, lda, pivot, info);
}

void failing_cgeqrf(const int* m, const int* n, C32* a, const int* lda, C32* tau, C32* work,
                    const int* length, int* info) {
    count_call();
    real_linear_algebra.cgeqrf(m, n, a, lda, tau, work, length, info);
}

void failing_zheevd(const char* a, const char* b, const int* n, C64* h, const int* lda, double* w,
                    C64* work, const int* length, double* rwork, const int* real_length, int* iwork,
                    const int* int_length, int* info) {
    count_call();
    real_linear_algebra.zheevd(a, b, n, h, lda, w, work, length, rwork, real_length, iwork,
                               int_length, info);
}

// at: None takes the wrappers out; -1 only counts; >= 0 fails that call. For the tests only, not
// while another solve runs: the addresses are those of the whole process.
void test_fail(const py::object& at) {
    check_solve_available();
    if (wrapped) {
        linear_algebra = real_linear_algebra;
        wrapped = false;
    }
    lapack_calls = 0;
    fail_at = -1;
    if (at.is_none()) return;
    fail_at = at.cast<std::int64_t>();
    real_linear_algebra = linear_algebra;
    linear_algebra.zgetrf = &failing_zgetrf;
    linear_algebra.cgeqrf = &failing_cgeqrf;
    linear_algebra.zheevd = &failing_zheevd;
    wrapped = true;
}

}  // namespace

PYBIND11_MODULE(pymom_native, m) {
    using namespace pymom;
    m.doc() = "The matrix fill and solve of pymom in C++; used by pymom/_native.py only.";
    m.attr("source_hash") = PYMOM_SOURCE_HASH;
    m.attr("tie") = kTie;
    // sizes that the arrays made in Python depend on
    m.attr("tile") = kTile;
    m.attr("max_points") = kMaxPoints;
    m.attr("max_nodes") = kMaxNodes;
    m.attr("gauss_row") = GaussRules::kRow;
    m.attr("register") = kLanes;
    m.attr("line") = kLine;

    py::class_<Mesh>(m, "Mesh")
        .def(py::init(&make_mesh), py::arg("corners").noconvert(), py::arg("level").noconvert(),
             py::arg("index").noconvert(), py::arg("sides").noconvert(), py::arg("unknowns"),
             py::arg("grid"), py::arg("heights").noconvert(),
             py::arg("level_distance").noconvert())
        .def_property_readonly("unknowns", &Mesh::unknowns)
        .def_property_readonly("blocks", &Mesh::blocks);

    py::class_<TileMatrix>(m, "Matrix")
        .def_property_readonly("unknowns", &TileMatrix::unknowns)
        .def_property_readonly("bytes", &TileMatrix::bytes)
        .def(
            "add_list",
            [](TileMatrix& self, const Array<std::int64_t>& i, const Array<std::int64_t>& j,
               const Array<Complex>& value) {
                check_shape(i, {-1}, "i");
                check_shape(j, {i.shape(0)}, "j");
                check_shape(value, {i.shape(0)}, "value");
                const auto count = static_cast<std::size_t>(i.shape(0));
                std::vector<std::int64_t> rows(count), columns(count);
                std::vector<Complex> numbers(count);
                for (std::size_t n = 0; n < count; ++n) {
                    rows[n] = load(i.data() + n);
                    columns[n] = load(j.data() + n);
                    numbers[n] = load(value.data() + n);
                    check(rows[n] >= 0 && rows[n] < self.unknowns() && columns[n] >= 0 &&
                              columns[n] < self.unknowns(),
                          "i, j out of range");
                }
                self.add_list(rows, columns, numbers);
            },
            py::arg("i").noconvert(), py::arg("j").noconvert(), py::arg("value").noconvert())
        .def(
            "first_not_finite",
            [](const TileMatrix& self, int threads) -> py::object {
                check(threads >= 1, "threads must be >= 1");
                std::pair<std::int64_t, std::int64_t> found;
                {
                    py::gil_scoped_release release;
                    found = self.first_not_finite(threads);
                }
                if (found.first < 0) return py::none();
                return py::make_tuple(found.first, found.second);
            },
            py::arg("threads"))
        .def(
            "entry",
            [](const TileMatrix& self, std::int64_t i, std::int64_t j) {
                check(i >= 0 && i < self.unknowns() && j >= 0 && j < self.unknowns(),
                      "i, j out of range");
                return self.entry(i, j);
            },
            py::arg("i"), py::arg("j"))
        .def(
            "multiply",
            [](const TileMatrix& self, const py::array_t<Complex, py::array::f_style>& x,
               int threads) {
                check(threads >= 1, "threads must be >= 1");
                check(x.ndim() == 1 || x.ndim() == 2, "x must have one or two dimensions");
                check(x.shape(0) == self.unknowns(), "x must have one row per unknown");
                const py::ssize_t columns = x.ndim() == 2 ? x.shape(1) : 1;
                std::vector<py::ssize_t> shape(x.shape(), x.shape() + x.ndim());
                py::array_t<Complex, py::array::f_style> y(shape);
                const auto rows = static_cast<std::int64_t>(self.unknowns());
                std::vector<Complex> in(static_cast<std::size_t>(rows * columns));
                if (!in.empty()) std::memcpy(in.data(), x.data(), in.size() * sizeof(Complex));
                Complex* out = y.mutable_data();
                {
                    py::gil_scoped_release release;
                    self.multiply({in.data(), rows, columns, rows}, {out, rows, columns, rows},
                                  threads);
                }
                return y;
            },
            py::arg("x").noconvert(), py::arg("threads"))
        .def(
            "copy_full",
            [](const TileMatrix& self, int threads) {
                check(threads >= 1, "threads must be >= 1");
                const auto n = static_cast<py::ssize_t>(self.unknowns());
                py::array_t<Complex> full({n, n});
                Complex* out = full.mutable_data();
                {
                    py::gil_scoped_release release;
                    self.copy_full(out, threads);
                }
                return full;
            },
            py::arg("threads"));

    m.def("fill", &fill_call, py::arg("mesh"), py::arg("tables"), py::arg("rules").noconvert(),
          py::arg("start").noconvert(), py::arg("point").noconvert(),
          py::arg("weight").noconvert(), py::arg("border"), py::arg("law"),
          py::arg("wave_number"), py::arg("far_tol"), py::arg("factors"), py::arg("threads"));
    m.def("port_integrals", &port_call, py::arg("mesh"), py::arg("tables"),
          py::arg("rules").noconvert(), py::arg("start").noconvert(), py::arg("point").noconvert(),
          py::arg("weight").noconvert(), py::arg("border"), py::arg("law"), py::arg("wave_number"),
          py::arg("far_tol"), py::arg("feed").noconvert(), py::arg("cells"), py::arg("threads"));
    m.def("test_points", &test_points, py::arg("mesh"), py::arg("tables"), py::arg("law"),
          py::arg("wave_number"), py::arg("far_tol"));
    m.def("test_far", &test_far, py::arg("mesh"), py::arg("tables"), py::arg("rules").noconvert(),
          py::arg("start").noconvert(), py::arg("law"), py::arg("wave_number"),
          py::arg("far_tol"));
    m.def("test_classes", &test_classes, py::arg("mesh"), py::arg("tables"),
          py::arg("point").noconvert(), py::arg("weight").noconvert(), py::arg("border"),
          py::arg("pairs").noconvert());
    m.def("test_table", &test_table, py::arg("tables"), py::arg("levels"), py::arg("level_a"),
          py::arg("level_b"), py::arg("rho").noconvert(), py::arg("blend") = false);
    m.def("test_layout", &test_layout);

    // ---- the Sommerfeld integrals (WP-10d-1)
    integral_reason = load_bessel();
    m.def("integral_available",
          [] { return py::make_tuple(integral_reason.empty(), integral_reason); });
    m.attr("max_layers") = kMaxLayers;
    m.attr("panel_points") = kPanelPoints;
    m.def("integrate", &integrate_call, py::arg("stack"), py::arg("integrand"),
          py::arg("settings"), py::arg("rho").noconvert(), py::arg("threads"));
    m.def(
        "test_spectral",
        [](const py::dict& stack, const py::dict& integrand, Complex k_rho) {
            return pymom::spectral(StackData(stack).stack, integrand_of(integrand), k_rho);
        },
        py::arg("stack"), py::arg("integrand"), py::arg("k_rho"));

    // ---- the compressed solve (WP-10b)
    solve_reason = load_linear_algebra();
    m.def("solve_available", [] { return py::make_tuple(solve_reason.empty(), solve_reason); });
    py::class_<PyLoops>(m, "Loops")
        .def(py::init(&make_loops), py::arg("matrix"), py::arg("start").noconvert(),
             py::arg("row").noconvert(), py::arg("sign").noconvert(),
             py::arg("place").noconvert(), py::arg("block"));
    py::class_<PyFactors>(m, "Factors")
        .def("solve", &factors_solve, py::arg("B"))
        .def("release_matrix", &release_matrix)
        .def_property_readonly("bytes",
                               [](const PyFactors& self) { return self.factors->bytes(); });
    m.def("factorise", &factorise_call, py::arg("matrix"), py::arg("loops"), py::arg("settings"));
    m.def("refine", &refine_call, py::arg("matrix"), py::arg("factors"), py::arg("settings"),
          py::arg("B"), py::arg("z_dir"));
    m.def(
        "one_norm",
        [](const TileMatrix& matrix, int threads) {
            check(threads >= 1, "threads must be >= 1");
            py::gil_scoped_release release;
            return pymom::one_norm(matrix, threads);
        },
        py::arg("matrix"), py::arg("threads") = 1);
    m.def(
        "test_block",
        [](py::object matrix, const PyLoops& loops, std::int64_t i, std::int64_t j) {
            Status status;
            const auto scaled = scaled_of(matrix, loops, 1, status);
            if (status.failed()) throw py::value_error("singular");
            const std::int64_t n = scaled->unknowns(), block = scaled->block();
            check(j >= 0 && j <= i && i * block < n, "no such block");
            Fortran out({static_cast<py::ssize_t>(std::min(block, n - i * block)),
                         static_cast<py::ssize_t>(std::min(block, n - j * block))});
            ScaledMatrix::Work work;
            scaled->read(i, j, out.mutable_data(), out.shape(0), work);
            return out;
        },
        py::arg("matrix"), py::arg("loops"), py::arg("i"), py::arg("j"));
    for (const auto& [name, what] : {std::pair<const char*, Apply>{"test_to_solve", Apply::to_solve},
                                     {"test_from_solve", Apply::from_solve},
                                     {"test_times", Apply::times}}) {
        m.def(
            name,
            [what](py::object matrix, const PyLoops& loops, const Fortran& x, int threads) {
                Status status;
                const auto scaled = scaled_of(matrix, loops, 1, status);
                if (status.failed()) throw py::value_error("singular");
                return apply(*scaled, x, what, threads);
            },
            py::arg("matrix"), py::arg("loops"), py::arg("x"), py::arg("threads") = 1);
    }
    m.def("test_row", &test_row, py::arg("factors"), py::arg("i"));
    m.def(
        "test_solve_inside",
        [](const PyFactors& self, const Fortran& b) {
            const std::int64_t n = self.scaled->unknowns(), k = columns_of(b, n, "b");
            Fortran x = like(b);
            const Columns<const Complex> in{b.data(), n, k, n};
            const Columns<Complex> out{x.mutable_data(), n, k, n};
            py::gil_scoped_release release;
            self.factors->solve(in, out, self.threads);
            return x;
        },
        py::arg("factors"), py::arg("b"));
    m.def("test_fail", &test_fail, py::arg("at"));
    m.def("test_calls", [] { return lapack_calls.load(); });
}
