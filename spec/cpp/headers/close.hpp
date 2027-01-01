// Close cell pairs: classes of equal pairs, border rule. Memory layout Sec. 3 (Classes, CloseTable),
// F8; mathematics: mom-assembly.md Sec. 5.6 "Border rule", "Translation classes" (AD-127b).
#pragma once

#include "far.hpp"

namespace pymom {

struct ClassKey {
    std::int32_t side_x, side_y;    // side of p * S + side of q
    std::int32_t level_p, level_q;
    std::int64_t dx, dy;            // lower left corner of q from that of p, grid integers
    bool operator==(const ClassKey&) const = default;
};
static_assert(sizeof(ClassKey) == 32 && std::has_unique_object_representations_v<ClassKey>);

// Open addressing with linear steps, at most half full; a slot holds the number of a key or -1.
class Classes {
  public:
    void clear();                        // also before the first add: without it there are no slots
    void add(const ClassKey& key);       // nothing if it is there; may throw std::bad_alloc
    int find(const ClassKey& key) const; // its number, or -1
    int size() const { return static_cast<int>(keys_.size()); }
    const ClassKey& key(int number) const { return keys_[static_cast<std::size_t>(number)]; }
    void make_values();                  // room for size() * kIntegrals numbers, once, after the last add
    double* values(int number) const {   // [kIntegrals], order of BlockIntegrals
        return values_.data() + static_cast<std::size_t>(number) * kIntegrals;
    }

  private:
    std::vector<ClassKey> keys_;
    std::vector<std::int32_t> slots_;    // a power of two
    Buffer<double> values_;
};

inline constexpr int kMaxSegments = 56;  // 32 borders and 24 parallel pieces of two rectangles
inline constexpr int kMaxNodes = 41;     // N_MAX_BORDER + N_EXTRA of pymom.mom, per piece

// Gauss points and weights on 0 ... 1 for n = 1 ... kMaxNodes, from Python (pymom.mom._gauss01):
// [kMaxNodes + 1][kRow], row n for n points, row 0 not used; filling: point 0.5, weight 0.
struct GaussRules {
    const double* point = nullptr;
    const double* weight = nullptr;
    static constexpr int kRow = padded(kMaxNodes);
};

// Settings of the border rule, from pymom.mom.
struct BorderSettings {
    double pair_tol = 0.0;
    double drop = 0.0;         // BORDER_DROP
    double segment_tol = 0.0;  // SEGMENT_TOL
    double u_max = 0.0;        // U_MAX
    int least = 0;             // N_MIN
    int most = 0;              // N_MAX_BORDER
    int extra = 0;             // N_EXTRA
};

// Work space of one thread: 4 nodes in a register, distances and 21 factors times weight per node.
struct alignas(kLine) CloseWork {
    struct Nodes {
        double rho[kLanes];
        double factor[3][7][kLanes];
    };
    static constexpr int kRoom = 64;  // sets of 4 nodes, 45 KB; a segment with more is done in parts
    Nodes nodes[kRoom];
};

// The 16 integrals of one class, without any factor, p with its lower left corner at 0.
void close_integrals(const ClassKey& key, const Mesh& mesh, const LevelPair& kernels,
                     const GaussRules& gauss, const BorderSettings& settings, CloseWork& work,
                     double* values);

}  // namespace pymom
