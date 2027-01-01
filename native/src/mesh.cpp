// Cells in blocks and the numbering of the unknowns (memory-layout.md Sec. 3 "Cells", F1, M3).
// The geometry of the matrix fill: AD-126, AD-127b, AD-127c.
#include "mesh.hpp"

#include <algorithm>
#include <numeric>

namespace pymom {
namespace {

std::int64_t corner(const MeshInput& input, std::int64_t cell, int which) {
    std::int64_t value;
    std::memcpy(&value, input.corners + 4 * cell + which, sizeof value);
    return value;
}

std::int32_t level_of(const MeshInput& input, std::int64_t cell) {
    std::int32_t value;
    std::memcpy(&value, input.level + cell, sizeof value);
    return value;
}

std::int64_t index_of(const MeshInput& input, std::int64_t cell) {
    std::int64_t value;
    std::memcpy(&value, input.index + cell, sizeof value);
    return value;
}

std::int32_t side_of(const MeshInput& input, std::int64_t cell, int which) {
    std::int32_t value;
    std::memcpy(&value, input.sides + 4 * cell + which, sizeof value);
    return value;
}

// AD-126 (the blocks of the fill), F1: cuts the cells [first, last) in two along the longer direction of their extent, by the
// middle of the cell, the first part the multiple of kBlock nearest to one half, at least kBlock,
// until kBlock or fewer are left. Appends the count of every block to `counts`; `order` is permuted.
void cut(const MeshInput& input, std::vector<std::int64_t>& order, std::size_t first,
         std::size_t last, std::vector<int>& counts) {
    const std::size_t count = last - first;
    if (count <= static_cast<std::size_t>(kBlock)) {
        counts.push_back(static_cast<int>(count));
        return;
    }
    std::int64_t low[2], high[2];
    for (int axis = 0; axis < 2; ++axis) {
        low[axis] = corner(input, order[first], axis);
        high[axis] = corner(input, order[first], axis + 2);
        for (std::size_t n = first + 1; n < last; ++n) {
            low[axis] = std::min(low[axis], corner(input, order[n], axis));
            high[axis] = std::max(high[axis], corner(input, order[n], axis + 2));
        }
    }
    const int axis = high[1] - low[1] > high[0] - low[0] ? 1 : 0;
    std::sort(order.begin() + static_cast<std::ptrdiff_t>(first),
              order.begin() + static_cast<std::ptrdiff_t>(last),
              [&](std::int64_t a, std::int64_t b) {
                  // twice the middle of the cell, in grid integers
                  const std::int64_t of_a = corner(input, a, axis) + corner(input, a, axis + 2);
                  const std::int64_t of_b = corner(input, b, axis) + corner(input, b, axis + 2);
                  if (of_a != of_b) return of_a < of_b;
                  return index_of(input, a) < index_of(input, b);
              });
    // the multiple of kBlock nearest to count/2 (a tie upwards)
    const std::size_t half = (count + static_cast<std::size_t>(kBlock)) /
                             (2 * static_cast<std::size_t>(kBlock));
    const std::size_t part = std::max<std::size_t>(half, 1) * static_cast<std::size_t>(kBlock);
    cut(input, order, first, first + part, counts);
    cut(input, order, first + part, last, counts);
}

}  // namespace

// AD-126, AD-127b, AD-127c: the cells in blocks, the sides and the numbering of the unknowns.
Mesh::Mesh(const MeshInput& input) : grid_(input.grid) {
    const auto cells = static_cast<std::size_t>(input.cells);
    heights_.assign(input.heights.begin(), input.heights.end());
    level_distance_.assign(input.level_distance.begin(), input.level_distance.end());

    // the different side lengths, grid integers ascending, then metres
    std::vector<std::int64_t> lengths;
    lengths.reserve(2 * cells);
    for (std::size_t c = 0; c < cells; ++c) {
        for (int axis = 0; axis < 2; ++axis) {
            lengths.push_back(corner(input, static_cast<std::int64_t>(c), axis + 2) -
                              corner(input, static_cast<std::int64_t>(c), axis));
        }
    }
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
    for (const std::int64_t length : lengths) {
        sides_.push_back(static_cast<double>(length) / input.grid);
    }
    const auto side_index = [&](std::int64_t length) {
        return static_cast<std::int32_t>(
            std::lower_bound(lengths.begin(), lengths.end(), length) - lengths.begin());
    };

    // blocks: level by level, each level cut by location
    std::vector<std::int64_t> order(cells);
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        if (level_of(input, a) != level_of(input, b)) return level_of(input, a) < level_of(input, b);
        return index_of(input, a) < index_of(input, b);
    });
    std::vector<int> counts;
    for (std::size_t first = 0; first < cells;) {
        std::size_t last = first + 1;
        while (last < cells && level_of(input, order[last]) == level_of(input, order[first])) ++last;
        cut(input, order, first, last, counts);
        first = last;
    }

    // numbering of the unknowns by first appearance in the blocks (M3)
    auto numbering = std::make_shared<Numbering>();
    numbering->inside.assign(static_cast<std::size_t>(input.unknowns), -1);
    numbering->outside.reserve(static_cast<std::size_t>(input.unknowns));
    const auto number = [&](std::int32_t unknown) {
        auto& inside = numbering->inside[static_cast<std::size_t>(unknown)];
        if (inside < 0) {
            inside = static_cast<std::int32_t>(numbering->outside.size());
            numbering->outside.push_back(unknown);
        }
    };
    for (std::size_t place = 0; place < cells; ++place) {
        for (int k = 0; k < kSides; ++k) {
            const std::int32_t unknown = side_of(input, order[place], k);
            if (unknown >= 0) number(unknown);
        }
    }
    for (std::int64_t unknown = 0; unknown < input.unknowns; ++unknown) {
        number(static_cast<std::int32_t>(unknown));  // one without a cell, at the end
    }

    cells_ = Buffer<Cells>(counts.size());
    info_.resize(counts.size());
    corners_.resize(4 * cells);
    index_.resize(cells);
    std::int64_t first = 0;
    for (std::size_t block = 0; block < counts.size(); ++block) {
        const int count = counts[block];
        Cells& out = cells_[block];
        BlockInfo& info = info_[block];
        info.count = count;
        info.level = level_of(input, order[static_cast<std::size_t>(first)]);
        info.first = first;

        std::vector<std::int32_t> list;
        for (int c = 0; c < count; ++c) {
            const std::int64_t cell = order[static_cast<std::size_t>(first + c)];
            for (int k = 0; k < kSides; ++k) {
                const std::int32_t unknown = side_of(input, cell, k);
                if (unknown >= 0) {
                    list.push_back(numbering->inside[static_cast<std::size_t>(unknown)]);
                }
            }
        }
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        info.unknowns = static_cast<std::int64_t>(list_.size());
        info.unknown_count = static_cast<int>(list.size());
        list_.insert(list_.end(), list.begin(), list.end());

        for (int c = 0; c < kBlock; ++c) {
            const bool filling = c >= count;
            // a short block is filled up with copies of its first cell without unknowns (F1, G4)
            const std::int64_t cell = order[static_cast<std::size_t>(first + (filling ? 0 : c))];
            const std::int64_t x0 = corner(input, cell, 0), y0 = corner(input, cell, 1);
            const std::int64_t x1 = corner(input, cell, 2), y1 = corner(input, cell, 3);
            out.x0[c] = static_cast<double>(x0) / input.grid;
            out.y0[c] = static_cast<double>(y0) / input.grid;
            out.x1[c] = static_cast<double>(x1) / input.grid;
            out.y1[c] = static_cast<double>(y1) / input.grid;
            const double width_x = static_cast<double>(x1 - x0) / input.grid;
            const double width_y = static_cast<double>(y1 - y0) / input.grid;
            out.diagonal2[c] = width_x * width_x + width_y * width_y;
            out.side_x[c] = side_index(x1 - x0);
            out.side_y[c] = side_index(y1 - y0);
            const double area = width_x * width_y;
            for (int k = 0; k < kSides; ++k) {
                const std::int32_t unknown = filling ? -1 : side_of(input, cell, k);
                if (unknown < 0) {
                    out.g[k][c] = 0.0;
                    out.s[k][c] = 0.0;
                    out.local[k][c] = -1;
                    continue;
                }
                // the width across the current: y for the x-directed sides 0, 1
                out.g[k][c] = 1.0 / (k < 2 ? width_y : width_x);
                out.s[k][c] = (k % 2 == 0 ? 1.0 : -1.0) / area;
                const std::int32_t inside = numbering->inside[static_cast<std::size_t>(unknown)];
                out.local[k][c] = static_cast<std::int32_t>(
                    std::lower_bound(list.begin(), list.end(), inside) - list.begin());
            }
            if (!filling) {
                const auto place = static_cast<std::size_t>(first + c);
                corners_[4 * place + 0] = x0;
                corners_[4 * place + 1] = y0;
                corners_[4 * place + 2] = x1;
                corners_[4 * place + 3] = y1;
                index_[place] = index_of(input, cell);
            }
        }
        first += count;
    }
    numbering_ = std::move(numbering);
}

}  // namespace pymom
