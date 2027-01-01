// Cells in blocks, numbering of the unknowns. Memory layout Sec. 3 (Cells, F1), M3. Once per mesh.
#pragma once

#include <span>
#include <utility>

#include "base.hpp"

namespace pymom {

// As Python gives it: only cells that carry a half function, in the order of the mesh.
struct MeshInput {
    std::int64_t cells = 0;
    std::int64_t unknowns = 0;
    const std::int64_t* corners = nullptr;    // [cells][4]: x0, y0, x1, y1 in grid integers
    const std::int32_t* level = nullptr;      // [cells]: index into heights
    const std::int64_t* index = nullptr;      // [cells]: index of the cell in the mesh (for messages)
    const std::int32_t* sides = nullptr;      // [cells][4]: unknown of the mesh on each side, or -1
    double grid = 0.0;                        // grid integers per metre
    std::span<const double> heights;          // z of each level, metres, ascending index
    std::span<const double> level_distance;   // pymom.mom._level_distance of each level; may be inf
};

// One block of at most kBlock cells of one level. A short block is filled up with copies of its first
// cell whose sides carry no unknown (F1, G4).
struct alignas(kLine) Cells {
    double x0[kBlock], y0[kBlock], x1[kBlock], y1[kBlock];  // metres: grid integer / grid
    double diagonal2[kBlock];                               // squared diagonal
    double g[kSides][kBlock];  // 1 / width across the current; 0 on a side without unknown
    double s[kSides][kBlock];  // charge: +1/area for a first cell, -1/area for a second one; else 0
    std::int32_t side_x[kBlock], side_y[kBlock];  // place in Mesh::sides()
    std::int32_t local[kSides][kBlock];           // place in the block's list of unknowns, or -1
};
static_assert(sizeof(Cells) == (5 + 2 * kSides) * kBlock * 8 + (2 + kSides) * kBlock * 4);
static_assert(offsetof(Cells, g) % kLine == 0 && offsetof(Cells, side_x) % kLine == 0);

struct BlockInfo {
    int count = 0;               // cells that are not filling
    int level = 0;
    std::int64_t first = 0;      // place of its first cell in Mesh::order() and Mesh::corners()
    std::int64_t unknowns = 0;   // start and length of its list in Mesh::unknowns_of()
    int unknown_count = 0;       // at most kSides * kBlock
};

// Order of the unknowns inside the C++ (M3), shared by all matrices of the mesh.
struct Numbering {
    std::vector<std::int32_t> inside;   // [unknown of the mesh] -> number inside
    std::vector<std::int32_t> outside;  // [number inside] -> unknown of the mesh
};

class Mesh {
  public:
    // Cuts the cells into blocks by location (F1) and numbers the unknowns in the order in which
    // they first appear in the blocks, sides in the order of kSides. Deterministic: equal
    // coordinates by the lower index of the mesh.
    explicit Mesh(const MeshInput& input);

    int blocks() const { return static_cast<int>(info_.size()); }
    const Cells& cells(int block) const { return cells_[static_cast<std::size_t>(block)]; }
    const BlockInfo& info(int block) const { return info_[static_cast<std::size_t>(block)]; }
    std::span<const std::int32_t> unknowns_of(int block) const {  // numbers inside, ascending
        const BlockInfo& one = info(block);
        return {list_.data() + one.unknowns, static_cast<std::size_t>(one.unknown_count)};
    }
    std::span<const double> sides() const { return sides_; }  // different lengths, metres, ascending
    double grid() const { return grid_; }
    std::int64_t unknowns() const { return static_cast<std::int64_t>(numbering_->inside.size()); }
    std::shared_ptr<const Numbering> numbering() const { return numbering_; }
    // corners of the cell at a place (block info.first + place in the block), grid integers
    const std::int64_t* corners(std::int64_t place) const {
        return corners_.data() + 4 * place;
    }
    std::int64_t cell_of_mesh(std::int64_t place) const {
        return index_[static_cast<std::size_t>(place)];
    }
    std::span<const double> heights() const { return heights_; }
    std::span<const double> level_distance() const { return level_distance_; }

  private:
    Buffer<Cells> cells_;
    std::vector<BlockInfo> info_;
    std::vector<std::int32_t> list_;
    std::vector<double> sides_, heights_, level_distance_;
    std::vector<std::int64_t> corners_, index_;
    std::shared_ptr<const Numbering> numbering_;
    double grid_ = 0.0;
};

}  // namespace pymom
