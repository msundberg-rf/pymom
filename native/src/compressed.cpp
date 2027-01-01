// M = L D L^T with the blocks of L as U V^T (WP-10b, D165; spec/algorithms/compressed-solve.md,
// memory layout Sec. 7). M is the matrix of the loop unknowns (AR-062a, `ScaledMatrix`).
#include "compressed.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <random>
#include <utility>

namespace pymom {
namespace {

using Row = CompressedFactors::Row;

bool finite(const C64* data, std::size_t count) {
    for (std::size_t n = 0; n < count; ++n) {
        if (!std::isfinite(data[n].real()) || !std::isfinite(data[n].imag())) return false;
    }
    return true;
}

template <class T>
T* room(std::vector<T>& buffer, std::int64_t count) {
    if (buffer.size() < static_cast<std::size_t>(count)) buffer.resize(static_cast<std::size_t>(count));
    return buffer.data();
}

void widen(const C32* from, C64* to, std::int64_t count) {
    for (std::int64_t n = 0; n < count; ++n) to[n] = C64(from[n]);
}

void narrow(const C64* from, C32* to, std::int64_t count) {
    for (std::int64_t n = 0; n < count; ++n) to[n] = C32(from[n]);
}

// What one thread needs for its tasks; grows at the first use.
struct Work {
    ScaledMatrix::Work read;
    std::vector<C64> m, y, x, gram, inverse, work_d;
    std::vector<C32> ms, a, t, ag, z1, z2, q, tau, work, e, h, qm, qu, qut, p, r, er, u, v, w, vw, uw;
    std::vector<double> w_eig, rwork;
    std::vector<int> ipiv, iwork;
    std::vector<std::int64_t> a_start;
};

// Block column J while it is open (memory layout Sec. 7).
struct Column {
    std::vector<C32> omega;  // O = D^-1 Omega [block, kMostVectors]
    std::vector<C32> g;      // U_J^T O [rank of row J, kMostVectors]
    std::vector<C32> d, dinv;  // D and D^-1 of the diagonal block, single
    int state = 0;           // 0: first vectors only, 1: the later ones are being made, 2: made
    std::int64_t left = 0;   // tasks (I, J), I > J, not finished
};

struct Task {
    std::int64_t column, row;  // ordered by (J, I)
    bool operator>(const Task& other) const {
        return column != other.column ? column > other.column : row > other.row;
    }
};

class Factoriser {
  public:
    Factoriser(const ScaledMatrix& matrix, const CompressedSettings& settings, Status& status,
               std::vector<Row>& rows, std::vector<std::vector<C64>>& inverse)
        : matrix_(matrix), settings_(settings), status_(status), rows_(rows), inverse_(inverse),
          n_(matrix.unknowns()), block_(matrix.block()),
          count_((n_ + block_ - 1) / block_) {
        rows_.resize(static_cast<std::size_t>(count_));
        inverse_.resize(static_cast<std::size_t>(count_));
        w_.resize(static_cast<std::size_t>(count_));
        sum_.resize(static_cast<std::size_t>(count_));
        columns_.resize(static_cast<std::size_t>(count_));
        row_done_.assign(static_cast<std::size_t>(count_), 0);
        diagonal_done_.assign(static_cast<std::size_t>(count_), 0);
        for (std::int64_t j = 0; j < count_; ++j) {
            rows_[static_cast<std::size_t>(j)].start.reserve(static_cast<std::size_t>(j) + 1);
            rows_[static_cast<std::size_t>(j)].full.reserve(static_cast<std::size_t>(j));
            rows_[static_cast<std::size_t>(j)].start.push_back(0);
            columns_[static_cast<std::size_t>(j)].left = count_ - 1 - j;
        }
        // the random numbers of all columns (package Sec. 4.6)
        omega_.resize(static_cast<std::size_t>(block_ * kMostVectors));
        std::mt19937_64 generator(settings.seed);
        std::normal_distribution<double> normal;
        for (C32& value : omega_) {
            const double re = normal(generator);
            const double im = normal(generator);
            value = C32(static_cast<float>(re), static_cast<float>(im));
        }
        left_ = count_ * (count_ + 1) / 2;
        heap_.reserve(static_cast<std::size_t>(count_) + 1);
        if (count_ > 0) heap_.push_back({0, 0});
    }

    void run(int threads) {
        const int team = static_cast<int>(std::min<std::int64_t>(std::max(threads, 1),
                                                                 std::max<std::int64_t>(count_, 1)));
        run_team(team, [this](int) { worker(); });
    }

    FactorReport report() const {
        FactorReport out;
        out.blocks = blocks_.load();
        out.full_blocks = full_blocks_.load();
        out.enlarged = enlarged_.load();
        out.numbers = numbers_.load();
        return out;
    }

  private:
    std::int64_t size(std::int64_t i) const { return std::min(block_, n_ - i * block_); }

    void worker() {
        Work work;
        for (;;) {
            Task task{};
            {
                std::unique_lock<std::mutex> lock(lock_);
                ready_.wait(lock, [&] { return status_.failed() || left_ == 0 || !heap_.empty(); });
                if (status_.failed() || heap_.empty()) return;
                std::pop_heap(heap_.begin(), heap_.end(), std::greater<Task>{});
                task = heap_.back();
                heap_.pop_back();
            }
            try {
                if (task.row == task.column) {
                    diagonal(task.column, work);
                } else {
                    off_diagonal(task.row, task.column, work);
                }
            } catch (const std::bad_alloc&) {
                status_.set(Error::no_memory);
            } catch (...) {
                status_.set(Error::internal);
            }
            const std::lock_guard<std::mutex> lock(lock_);
            if (!status_.failed()) finish(task);
            ready_.notify_all();
            if (status_.failed()) return;
        }
    }

    void push(std::int64_t column, std::int64_t row) {
        heap_.push_back({column, row});  // at most one task per block row: room reserved
        std::push_heap(heap_.begin(), heap_.end(), std::greater<Task>{});
    }

    // R5: what becomes possible after a task. Called under the lock.
    void finish(const Task& task) {
        const std::int64_t i = task.row, j = task.column;
        --left_;
        if (i == j) {
            diagonal_done_[static_cast<std::size_t>(j)] = 1;
            for (std::int64_t below = j + 1; below < count_; ++below) {
                if (row_done_[static_cast<std::size_t>(below)] == j) push(j, below);
            }
            return;
        }
        row_done_[static_cast<std::size_t>(i)] = j + 1;
        if (j + 1 == i || diagonal_done_[static_cast<std::size_t>(j + 1)]) push(j + 1, i);
        Column& column = columns_[static_cast<std::size_t>(j)];
        if (--column.left == 0) {  // the column is done: W of row J and its vectors
            std::vector<C32>().swap(column.omega);
            std::vector<C32>().swap(column.g);
            std::vector<C32>().swap(column.d);
            std::vector<C32>().swap(column.dinv);
            std::vector<C32>().swap(w_[static_cast<std::size_t>(j)]);
        }
    }

    // O = D^-1 Omega and U_J^T O for the columns first ... first + count.
    void vectors(std::int64_t j, std::int64_t first, std::int64_t count) {
        Column& column = columns_[static_cast<std::size_t>(j)];
        const Row& row = rows_[static_cast<std::size_t>(j)];
        const std::int64_t rank = row.start.back();
        C32* o = column.omega.data() + block_ * first;
        product<C32>('N', 'N', block_, count, block_, C32(1), column.dinv.data(), block_,
                     omega_.data() + block_ * first, block_, C32(0), o, block_);
        product<C32>('T', 'N', rank, count, block_, C32(1), row.u.data(), block_, o, block_,
                     C32(0), column.g.data() + rank * first, std::max<std::int64_t>(rank, 1));
    }

    // The later random vectors of column J, made once; false if the factorisation has failed.
    bool later_vectors(std::int64_t j) {
        Column& column = columns_[static_cast<std::size_t>(j)];
        {
            std::unique_lock<std::mutex> lock(lock_);
            if (column.state == 1) {
                ready_.wait(lock, [&] { return column.state == 2 || status_.failed(); });
            }
            if (column.state == 2) return true;
            if (status_.failed()) return false;
            column.state = 1;
        }
        vectors(j, kFirstVectors, kMostVectors - kFirstVectors);  // no memory is requested
        const std::lock_guard<std::mutex> lock(lock_);
        column.state = 2;
        ready_.notify_all();
        return true;
    }

    // Task (J, J): compressed-solve.md Sec. 1.
    void diagonal(std::int64_t j, Work& work) {
        const std::int64_t p = size(j);
        Row& row = rows_[static_cast<std::size_t>(j)];
        row.u.shrink_to_fit();
        row.v.shrink_to_fit();
        std::vector<C64>& inverse = inverse_[static_cast<std::size_t>(j)];
        C64* d = room(work.m, p * p);
        matrix_.read(j, j, d, p, work.read);
        std::vector<C64>& sum = sum_[static_cast<std::size_t>(j)];
        if (j > 0) {
            for (std::int64_t n = 0; n < p * p; ++n) d[n] -= sum[static_cast<std::size_t>(n)];
        }
        std::vector<C64>().swap(sum);
        for (std::int64_t a = 0; a < p; ++a) {
            for (std::int64_t b = 0; b < a; ++b) {
                const C64 mean = 0.5 * (d[a + p * b] + d[b + p * a]);
                d[a + p * b] = d[b + p * a] = mean;
            }
        }
        const auto singular = [&] {
            status_.set(Error::singular, 2, matrix_.mesh_unknown(j * block_));
        };
        if (!finite(d, static_cast<std::size_t>(p * p))) return singular();
        inverse.assign(d, d + p * p);
        const int order = static_cast<int>(p);
        int info = 0;
        int* pivot = room(work.ipiv, p);
        linear_algebra.zgetrf(&order, &order, inverse.data(), &order, pivot, &info);
        if (info != 0) return singular();
        const int length = 64 * order;
        linear_algebra.zgetri(&order, inverse.data(), &order, pivot, room(work.work_d, length),
                              &length, &info);
        if (info != 0 || !finite(inverse.data(), inverse.size())) return singular();
        if (j + 1 == count_) return;
        // the column opens: its memory, also for the later vectors; then the first 56
        Column& column = columns_[static_cast<std::size_t>(j)];
        const std::int64_t rank = row.start.back();
        column.d.resize(static_cast<std::size_t>(p * p));
        column.dinv.resize(static_cast<std::size_t>(p * p));
        narrow(d, column.d.data(), p * p);
        narrow(inverse.data(), column.dinv.data(), p * p);
        column.omega.resize(static_cast<std::size_t>(block_ * kMostVectors));
        column.g.resize(static_cast<std::size_t>(std::max<std::int64_t>(rank, 1) * kMostVectors));
        vectors(j, 0, kFirstVectors);
    }

    // Task (I, J), I > J: compressed-solve.md Sec. 2.
    void off_diagonal(std::int64_t i, std::int64_t j, Work& work) {
        const std::int64_t p = size(i), q = block_;  // J is not the last block row
        Row& row_i = rows_[static_cast<std::size_t>(i)];
        const Row& row_j = rows_[static_cast<std::size_t>(j)];
        std::vector<C32>& w_i = w_[static_cast<std::size_t>(i)];
        const std::vector<C32>& w_j = w_[static_cast<std::size_t>(j)];
        const Column& column = columns_[static_cast<std::size_t>(j)];
        const std::int64_t rank_i = row_i.start.back(), rank_j = row_j.start.back();
        const std::int64_t step_i = std::max<std::int64_t>(rank_i, 1);
        const std::int64_t step_j = std::max<std::int64_t>(rank_j, 1);
        const C32 one(1), none(0), less(-1);

        C64* m = room(work.m, p * q);
        matrix_.read(i, j, m, p, work.read);
        C32* ms = room(work.ms, p * q);
        narrow(m, ms, p * q);

        // A_k = V_Ik^T W_Jk, k < J, one after the other; T = A U_J^T [rank of row I, q]
        std::vector<std::int64_t>& a_start = work.a_start;
        a_start.assign(static_cast<std::size_t>(j) + 1, 0);
        for (std::int64_t k = 0; k < j; ++k) {
            const std::int64_t ranks = (row_i.start[k + 1] - row_i.start[k]) *
                                       (row_j.start[k + 1] - row_j.start[k]);
            a_start[static_cast<std::size_t>(k) + 1] = a_start[static_cast<std::size_t>(k)] + ranks;
        }
        C32* a = room(work.a, a_start.back());
        C32* t = room(work.t, step_i * q);
        for (std::int64_t k = 0; k < j; ++k) {
            const std::int64_t ri = row_i.start[k + 1] - row_i.start[k];
            const std::int64_t rj = row_j.start[k + 1] - row_j.start[k];
            C32* a_k = a + a_start[static_cast<std::size_t>(k)];
            const C32* w = w_j.data() + block_ * row_j.start[k];
            if (row_i.full[static_cast<std::size_t>(k)]) {  // V_Ik is the unit matrix
                std::copy(w, w + block_ * rj, a_k);
            } else {
                product<C32>('T', 'N', ri, rj, block_, one, row_i.v.data() + block_ * row_i.start[k],
                             block_, w, block_, none, a_k, std::max<std::int64_t>(ri, 1));
            }
            product<C32>('N', 'T', ri, q, rj, one, a_k, std::max<std::int64_t>(ri, 1),
                         row_j.u.data() + block_ * row_j.start[k], block_, none, t + row_i.start[k],
                         step_i);
        }

        // the first rank (R2)
        const std::int64_t checks = settings_.check_vectors;
        const std::int64_t m_small = std::min<std::int64_t>(kMostVectors, std::min(p, q) / 2);
        const std::int64_t most = m_small - checks;
        std::int64_t k = 24;
        if (j > 0) {
            const std::int64_t before = row_i.full[static_cast<std::size_t>(j - 1)]
                                            ? kMostVectors
                                            : row_i.start[j] - row_i.start[j - 1];
            k = std::clamp<std::int64_t>((before + before / 4 + 15) / 8 * 8, 16,
                                         std::max<std::int64_t>(kMostVectors - checks, 16));
        }
        k = std::min(k, most);
        const double limit = settings_.tolerance * settings_.tolerance *
                             static_cast<double>(std::min(p, q));
        bool full = k <= 0;
        std::int64_t have = 0, rank = 0;
        C64* y = room(work.y, p * kMostVectors);
        while (!full) {
            const std::int64_t need = k + checks;
            if (need > kFirstVectors && !later_vectors(j)) return;
            if (need > have) {  // Y = (M_IJ - Sigma) O for the columns not there yet
                const std::int64_t more = need - have;
                C32* z1 = room(work.z1, p * more);
                C32* z2 = room(work.z2, p * more);
                C32* ag = room(work.ag, step_i * more);
                product<C32>('N', 'N', p, more, q, one, ms, p, column.omega.data() + block_ * have,
                             block_, none, z1, p);
                for (std::int64_t n = 0; n < j; ++n) {
                    const std::int64_t ri = row_i.start[n + 1] - row_i.start[n];
                    const std::int64_t rj = row_j.start[n + 1] - row_j.start[n];
                    product<C32>('N', 'N', ri, more, rj, one, a + a_start[static_cast<std::size_t>(n)],
                                 std::max<std::int64_t>(ri, 1),
                                 column.g.data() + row_j.start[n] + rank_j * have, step_j, none,
                                 ag + row_i.start[n], step_i);
                }
                product<C32>('N', 'N', p, more, rank_i, one, row_i.u.data(), block_, ag, step_i,
                             none, z2, p);
                for (std::int64_t n = 0; n < p * more; ++n) {
                    y[p * have + n] = C64(z1[n]) - C64(z2[n]);
                }
                have = need;
            }
            // an orthonormal basis of the first k columns, and what is left of the check columns
            C32* basis = room(work.q, p * k);
            narrow(y, basis, p * k);
            const int rows = static_cast<int>(p), columns = static_cast<int>(k);
            const int length = 64 * static_cast<int>(kMostVectors);
            int info = 0;
            C32* tau = room(work.tau, k);
            C32* space = room(work.work, length);
            linear_algebra.cgeqrf(&rows, &columns, basis, &rows, tau, space, &length, &info);
            linear_algebra.cungqr(&rows, &columns, &columns, basis, &rows, tau, space, &length,
                                  &info);
            C32* e = room(work.e, p * checks);
            narrow(y + p * k, e, p * checks);
            C32* h = room(work.h, k * checks);
            product<C32>('C', 'N', k, checks, p, one, basis, p, e, p, none, h, k);
            product<C32>('N', 'N', p, checks, k, less, basis, p, h, k, one, e, p);
            double norm = 0.0;
            for (std::int64_t n = 0; n < p * checks; ++n) norm += std::norm(C64(e[n]));
            if (norm / static_cast<double>(checks) <= 0.25 * limit) break;
            if (k == most) {
                full = true;
            } else {
                k = std::min<std::int64_t>((3 * k / 2 + 7) / 8 * 8, most);
                ++enlarged_;
            }
        }

        C32* u = nullptr;
        C32* v = nullptr;
        C32* w = nullptr;
        if (!full) {
            const C32* basis = work.q.data();
            // P = Q^H (M_IJ - Sigma), R = P D^-1
            C32* qm = room(work.qm, k * q);
            C32* qu = room(work.qu, k * step_i);
            C32* qut = room(work.qut, k * q);
            C32* pm = room(work.p, k * q);
            C32* r = room(work.r, k * q);
            product<C32>('C', 'N', k, q, p, one, basis, p, ms, p, none, qm, k);
            product<C32>('C', 'N', k, rank_i, p, one, basis, p, row_i.u.data(), block_, none, qu, k);
            product<C32>('N', 'N', k, q, rank_i, one, qu, k, t, step_i, none, qut, k);
            for (std::int64_t n = 0; n < k * q; ++n) pm[n] = C32(C64(qm[n]) - C64(qut[n]));
            product<C32>('N', 'N', k, q, q, one, pm, k, column.dinv.data(), block_, none, r, k);
            // R R^H = sum w e e^H
            C64* wide = room(work.x, k * q);
            widen(r, wide, k * q);
            C64* gram = room(work.gram, k * k);
            product<C64>('N', 'C', k, k, q, C64(1), wide, k, wide, k, C64(0), gram, k);
            const int order = static_cast<int>(k);
            const int length = 2 * order + order * order, real_length = 1 + 5 * order + 2 * order * order;
            const int int_length = 3 + 5 * order;
            int info = 0;
            double* values = room(work.w_eig, k);
            const char vectors_too = 'V', lower = 'L';
            linear_algebra.zheevd(&vectors_too, &lower, &order, gram, &order, values,
                                  room(work.work_d, length), &length, room(work.rwork, real_length),
                                  &real_length, room(work.iwork, int_length), &int_length, &info);
            if (info != 0) {
                full = true;
            } else {
                std::int64_t dropped = 0;
                double left = 0.0;
                while (k - dropped > 1 && left + values[dropped] <= limit) {
                    left += values[dropped];
                    ++dropped;
                }
                rank = k - dropped;
                // the eigenvectors of the kept values, largest first, and their conjugate
                C32* er = room(work.er, 2 * k * rank);
                C32* conjugate = er + k * rank;
                for (std::int64_t c = 0; c < rank; ++c) {
                    for (std::int64_t n = 0; n < k; ++n) {
                        er[n + k * c] = C32(gram[n + k * (k - 1 - c)]);
                        conjugate[n + k * c] = std::conj(er[n + k * c]);
                    }
                }
                u = room(work.u, p * rank);
                v = room(work.v, q * rank);
                w = room(work.w, q * rank);
                product<C32>('N', 'N', p, rank, k, one, basis, p, er, k, none, u, p);
                product<C32>('T', 'N', q, rank, k, one, r, k, conjugate, k, none, v, q);
                product<C32>('T', 'N', q, rank, k, one, pm, k, conjugate, k, none, w, q);
            }
        }
        if (full) {  // U = (M_IJ - Sigma) D^-1 in double, V the unit matrix, W = D
            rank = q;
            C32* sigma = room(work.z1, p * q);
            product<C32>('N', 'N', p, q, rank_i, one, row_i.u.data(), block_, t, step_i, none, sigma,
                         p);
            C64* left = room(work.x, p * q);
            for (std::int64_t n = 0; n < p * q; ++n) left[n] = m[n] - C64(sigma[n]);
            C64* whole = room(work.y, p * q);
            product<C64>('N', 'N', p, q, q, C64(1), left, p,
                         inverse_[static_cast<std::size_t>(j)].data(), block_, C64(0), whole, p);
            u = room(work.u, p * q);
            narrow(whole, u, p * q);
        }

        // append the block to row I
        const std::size_t columns = static_cast<std::size_t>(block_ * (rank_i + rank));
        row_i.u.resize(columns);
        row_i.v.resize(columns);
        w_i.resize(columns);
        for (std::int64_t c = 0; c < rank; ++c) {
            const std::int64_t at = block_ * (rank_i + c);
            std::copy(u + p * c, u + p * (c + 1), row_i.u.data() + at);
            if (full) {
                std::copy(column.d.data() + q * c, column.d.data() + q * (c + 1), w_i.data() + at);
            } else {
                std::copy(v + q * c, v + q * (c + 1), row_i.v.data() + at);
                std::copy(w + q * c, w + q * (c + 1), w_i.data() + at);
            }
        }
        row_i.start.push_back(rank_i + rank);
        row_i.full.push_back(full ? 1 : 0);
        ++blocks_;
        if (full) ++full_blocks_;
        numbers_ += full ? p * q : (p + q) * rank;

        // S_I += U (V^T W) U^T
        std::vector<C64>& sum = sum_[static_cast<std::size_t>(i)];
        if (j == 0) sum.assign(static_cast<std::size_t>(p * p), C64(0.0));
        const C32* middle = column.d.data();
        if (!full) {
            C32* vw = room(work.vw, rank * rank);
            product<C32>('T', 'N', rank, rank, q, one, v, q, w, q, none, vw, rank);
            middle = vw;
        }
        C32* uw = room(work.uw, p * rank);
        C32* z = room(work.z2, p * p);
        product<C32>('N', 'N', p, rank, rank, one, u, p, middle, rank, none, uw, p);
        product<C32>('N', 'T', p, p, rank, one, uw, p, u, p, none, z, p);
        for (std::int64_t n = 0; n < p * p; ++n) sum[static_cast<std::size_t>(n)] += C64(z[n]);
    }

    const ScaledMatrix& matrix_;
    const CompressedSettings& settings_;
    Status& status_;
    std::vector<Row>& rows_;
    std::vector<std::vector<C64>>& inverse_;
    const std::int64_t n_, block_, count_;
    std::vector<std::vector<C32>> w_;     // W = D V per row, as U and V
    std::vector<std::vector<C64>> sum_;   // RowSum per open row
    std::vector<Column> columns_;
    std::vector<std::int64_t> row_done_;  // per row the number of its finished blocks below D
    std::vector<std::uint8_t> diagonal_done_;
    std::vector<C32> omega_;
    std::vector<Task> heap_;
    std::int64_t left_ = 0;
    std::mutex lock_;
    std::condition_variable ready_;
    std::atomic<std::int64_t> blocks_{0}, full_blocks_{0}, enlarged_{0}, numbers_{0};
};

}  // namespace

// D165: what the factors keep.
std::size_t CompressedFactors::bytes() const {
    std::size_t bytes = 0;
    for (const Row& row : rows_) {
        bytes += (row.u.capacity() + row.v.capacity()) * sizeof(C32) +
                 row.start.capacity() * sizeof(std::int64_t) + row.full.capacity();
    }
    for (const std::vector<C64>& inverse : inverse_) bytes += inverse.capacity() * sizeof(C64);
    return bytes;
}

// AR-062a: x = about M^-1 b (compressed-solve.md Sec. 3).
void CompressedFactors::solve(Columns<const C64> b, Columns<C64> x, int threads) const {
    const std::int64_t n = unknowns_, block = block_, count = block_rows();
    if (b.columns == 0 || n == 0) return;
    std::int64_t most = block;
    for (const Row& row : rows_) most = std::max(most, row.start.back());
    struct Space {
        std::vector<C32> x, t;
        std::vector<C64> in, out;
    };
    const int team = static_cast<int>(std::min<std::int64_t>(std::max(threads, 1), b.columns));
    std::vector<Space> spaces(static_cast<std::size_t>(team));
    for (Space& space : spaces) {
        space.x.resize(static_cast<std::size_t>(n));
        space.t.resize(static_cast<std::size_t>(most));
        space.in.resize(static_cast<std::size_t>(block));
        space.out.resize(static_cast<std::size_t>(block));
    }
    std::atomic<std::int64_t> next{0};
    run_team(team, [&](int id) {
        Space& space = spaces[static_cast<std::size_t>(id)];
        C32* v = space.x.data();
        C32* t = space.t.data();
        const C32 one(1), none(0), less(-1);
        for (std::int64_t c = next.fetch_add(1); c < b.columns; c = next.fetch_add(1)) {
            double scale = 0.0;
            bool good = true;
            for (std::int64_t i = 0; i < n; ++i) {
                const double size = std::abs(b(i, c));
                good = good && std::isfinite(size);
                scale = std::max(scale, size);
            }
            if (!good || scale == 0.0) {
                const C64 value = good ? C64(0.0) : C64(std::numeric_limits<double>::quiet_NaN());
                for (std::int64_t i = 0; i < n; ++i) x(i, c) = value;
                continue;
            }
            for (std::int64_t i = 0; i < n; ++i) v[i] = C32(b(i, c) / scale);
            // forward: x_I -= U_I t, t_k = V_Ik^T x_k
            for (std::int64_t i = 1; i < count; ++i) {
                const Row& row = rows_[static_cast<std::size_t>(i)];
                const std::int64_t p = std::min(block, n - i * block), rank = row.start.back();
                for (std::int64_t k = 0; k < i; ++k) {
                    const std::int64_t r = row.start[k + 1] - row.start[k];
                    if (row.full[static_cast<std::size_t>(k)]) {
                        std::copy(v + k * block, v + (k + 1) * block, t + row.start[k]);
                    } else {
                        product<C32>('T', 'N', r, 1, block, one, row.v.data() + block * row.start[k],
                                     block, v + k * block, block, none, t + row.start[k],
                                     std::max<std::int64_t>(r, 1));
                    }
                }
                product<C32>('N', 'N', p, 1, rank, less, row.u.data(), block, t,
                             std::max<std::int64_t>(rank, 1), one, v + i * block, p);
            }
            // D^-1 in double
            for (std::int64_t i = 0; i < count; ++i) {
                const std::int64_t p = std::min(block, n - i * block);
                widen(v + i * block, space.in.data(), p);
                product<C64>('N', 'N', p, 1, p, C64(1), inverse_[static_cast<std::size_t>(i)].data(),
                             p, space.in.data(), p, C64(0), space.out.data(), p);
                narrow(space.out.data(), v + i * block, p);
            }
            // back: t = U_I^T x_I, x_k -= V_Ik t_k
            for (std::int64_t i = count - 1; i > 0; --i) {
                const Row& row = rows_[static_cast<std::size_t>(i)];
                const std::int64_t p = std::min(block, n - i * block), rank = row.start.back();
                product<C32>('T', 'N', rank, 1, p, one, row.u.data(), block, v + i * block, p, none,
                             t, std::max<std::int64_t>(rank, 1));
                for (std::int64_t k = 0; k < i; ++k) {
                    const std::int64_t r = row.start[k + 1] - row.start[k];
                    if (row.full[static_cast<std::size_t>(k)]) {
                        const C32* from = t + row.start[k];
                        for (std::int64_t m = 0; m < block; ++m) v[k * block + m] -= from[m];
                    } else {
                        product<C32>('N', 'N', block, 1, r, less,
                                     row.v.data() + block * row.start[k], block, t + row.start[k],
                                     std::max<std::int64_t>(r, 1), one, v + k * block, block);
                    }
                }
            }
            for (std::int64_t i = 0; i < n; ++i) x(i, c) = C64(v[i]) * scale;
        }
    });
}

// D165, D166: the factorisation.
std::unique_ptr<CompressedFactors> factorise(const ScaledMatrix& matrix,
                                             const CompressedSettings& settings, Status& status) {
    const auto start = std::chrono::steady_clock::now();
    try {
        auto out = std::make_unique<CompressedFactors>();
        out->unknowns_ = matrix.unknowns();
        out->block_ = matrix.block();
        Factoriser factoriser(matrix, settings, status, out->rows_, out->inverse_);
        factoriser.run(settings.threads);
        if (status.failed()) return nullptr;
        out->report_ = factoriser.report();
        out->report_.seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return out;
    } catch (const std::bad_alloc&) {
        status.set(Error::no_memory);
    } catch (...) {
        status.set(Error::internal);
    }
    return nullptr;
}

}  // namespace pymom
