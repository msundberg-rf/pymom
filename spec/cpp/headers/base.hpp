// Sizes, lanes, owned memory, views, errors, threads. Memory layout: spec/cpp/memory-layout.md Sec. 1, 2, 5.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <experimental/simd>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace pymom {

// ---- sizes (none of them changes a number beyond rounding) ------------------------------------

inline constexpr int kBlock = 64;         // cells in a block
inline constexpr int kGroup = 32;         // cell pairs side by side in a group (F3)
inline constexpr int kTile = 96;          // rows and columns of a matrix tile (M1)
inline constexpr int kSides = 4;          // sides of a cell: x first, x second, y first, y second
inline constexpr int kIntegrals = 16;     // 8 basic integrals, real parts, then imaginary parts
inline constexpr int kMaxPoints = 40;     // N_MAX_FAR of pymom.mom: most points per axis
inline constexpr int kTaskColumns = 8;    // blocks Q in one task of the fill (T2)
inline constexpr int kClassesPerTask = 16;  // classes of close pairs handed out together (F8)

using Vec = std::experimental::native_simd<double>;
inline constexpr int kLanes = 4;
static_assert(Vec::size() == kLanes, "built for AVX2 (x86-64-v3)");
static_assert(kBlock % kLanes == 0 && kGroup % kLanes == 0);

inline constexpr std::size_t kLine = 64;  // cache line; every array of our own starts on one (G4)
inline constexpr int kGap = 32;           // numbers left free between long work arrays (G5)

constexpr int padded(int count) { return (count + kLanes - 1) / kLanes * kLanes; }

// ---- memory -----------------------------------------------------------------------------------

// The only owner of heap memory for numbers (G9). Move-only. Not zeroed.
template <class T>
class Buffer {
    static_assert(std::is_trivially_copyable_v<T>);

  public:
    Buffer() = default;
    explicit Buffer(std::size_t count)
        : data_(static_cast<T*>(::operator new[](count * sizeof(T), std::align_val_t{kLine}))),
          size_(count) {}
    T* data() const { return data_.get(); }
    std::size_t size() const { return size_; }
    T& operator[](std::size_t i) const { return data_[i]; }

  private:
    struct Free {
        void operator()(T* p) const { ::operator delete[](p, std::align_val_t{kLine}); }
    };
    std::unique_ptr<T[], Free> data_;
    std::size_t size_ = 0;
};

// Columns in memory one after the other: element (row, column) at data[row + column * step].
template <class T>
struct Columns {
    T* data = nullptr;
    std::int64_t rows = 0;
    std::int64_t columns = 0;
    std::int64_t step = 0;
    T& operator()(std::int64_t row, std::int64_t column) const { return data[row + column * step]; }
    operator Columns<const T>() const requires(!std::is_const_v<T>) { return {data, rows, columns, step}; }
};

// ---- errors (T7) ------------------------------------------------------------------------------

enum class Error : int {
    none = 0,
    no_memory = 1,
    close_not_finite = 2,  // a = place 0 ... 7 in the list of BlockIntegrals (K first), p, q = cells by
    far_not_finite = 3,    // Mesh::cell_of_mesh, p the row (its index may be the higher one); re, im:
                           // the value
    internal = 4,          // a close pair whose class is missing
    singular = 5,          // of the solve: a = 1 diagonal entry of T^T C T, 2 diagonal block, 3 nan or
                           // inf in the solution; p = an unknown of the mesh
};

// One per call. The first thread that fails writes it; every wait and every task loop reads it.
// No exception leaves a thread.
class Status {
  public:
    bool failed() const { return flag_.load(std::memory_order_acquire) != 0; }
    void set(Error error, std::int64_t a = 0, std::int64_t p = 0, std::int64_t q = 0,
             double re = 0.0, double im = 0.0) {
        int expected = 0;
        if (claimed_.compare_exchange_strong(expected, 1)) {
            error_ = error, a_ = a, p_ = p, q_ = q, re_ = re, im_ = im;
            flag_.store(1, std::memory_order_release);
        }
    }
    Error error() const { return error_; }  // read these after the threads have ended
    std::int64_t a() const { return a_; }
    std::int64_t p() const { return p_; }
    std::int64_t q() const { return q_; }
    double re() const { return re_; }
    double im() const { return im_; }

  private:
    std::atomic<int> claimed_{0};
    std::atomic<int> flag_{0};
    Error error_ = Error::none;
    std::int64_t a_ = 0, p_ = 0, q_ = 0;
    double re_ = 0.0, im_ = 0.0;
};

// ---- threads (T1, T3) -------------------------------------------------------------------------

// Runs work(id), id = 0 ... threads - 1, the calling thread being 0, and waits for all. `work` must
// not throw. If a thread cannot be started the others do the work. Therefore `work` takes its tasks from
// a counter, never waits for a thread that may be missing (no barrier) and never relies on every id running.
// The queue of `factorise` waits only for tasks that a running thread has.
template <class Work>
void run_team(int threads, Work&& work) {
    std::vector<std::jthread> team;
    team.reserve(static_cast<std::size_t>(threads));
    for (int id = 1; id < threads; ++id) {
        try {
            team.emplace_back([&work, id] { work(id); });
        } catch (const std::exception&) {  // no thread, or no memory for its state
            break;
        }
    }
    work(0);
}

}  // namespace pymom
