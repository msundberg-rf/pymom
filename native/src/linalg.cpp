// Products by the BLAS of SciPy (compressed solve, WP-10b); with PYMOM_PLAIN_PRODUCTS (make
// native-sanitize) as plain loops, because ThreadSanitizer does not see what BLAS writes.
#include "linalg.hpp"

#include <type_traits>

namespace pymom {

LinearAlgebra linear_algebra;

namespace {

template <class T>
void scale(std::int64_t rows, std::int64_t columns, T beta, T* c, std::int64_t step_c) {
    for (std::int64_t j = 0; j < columns; ++j) {
        for (std::int64_t i = 0; i < rows; ++i) {
            T& value = c[i + j * step_c];
            value = beta == T(0) ? T(0) : beta * value;
        }
    }
}

#ifdef PYMOM_PLAIN_PRODUCTS
// Element (i, l) of op(a); a has the step `step`.
template <class T>
T element(char op, const T* a, std::int64_t step, std::int64_t i, std::int64_t l) {
    if (op == 'N') return a[i + l * step];
    if (op == 'T') return a[l + i * step];
    return std::conj(a[l + i * step]);
}
#else
void gemm(const char* op_a, const char* op_b, const int* m, const int* n, const int* k,
          const C32* alpha, const C32* a, const int* lda, const C32* b, const int* ldb,
          const C32* beta, C32* c, const int* ldc) {
    linear_algebra.cgemm(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(const char* op_a, const char* op_b, const int* m, const int* n, const int* k,
          const C64* alpha, const C64* a, const int* lda, const C64* b, const int* ldb,
          const C64* beta, C64* c, const int* ldc) {
    linear_algebra.zgemm(op_a, op_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
#endif

}  // namespace

template <class T>
void product(char op_a, char op_b, std::int64_t rows, std::int64_t columns, std::int64_t inner, T alpha,
             const T* a, std::int64_t step_a, const T* b, std::int64_t step_b, T beta, T* c,
             std::int64_t step_c) {
    if (rows <= 0 || columns <= 0) return;
    if (inner <= 0) {
        scale(rows, columns, beta, c, step_c);
        return;
    }
#ifdef PYMOM_PLAIN_PRODUCTS
    scale(rows, columns, beta, c, step_c);
    for (std::int64_t j = 0; j < columns; ++j) {
        for (std::int64_t l = 0; l < inner; ++l) {
            const T factor = alpha * element(op_b, b, step_b, l, j);
            for (std::int64_t i = 0; i < rows; ++i) {
                c[i + j * step_c] += element(op_a, a, step_a, i, l) * factor;
            }
        }
    }
#else
    const int m = static_cast<int>(rows), n = static_cast<int>(columns), k = static_cast<int>(inner);
    const int lda = static_cast<int>(step_a), ldb = static_cast<int>(step_b);
    const int ldc = static_cast<int>(step_c);
    gemm(&op_a, &op_b, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
#endif
}

template void product<C32>(char, char, std::int64_t, std::int64_t, std::int64_t, C32, const C32*,
                           std::int64_t, const C32*, std::int64_t, C32, C32*, std::int64_t);
template void product<C64>(char, char, std::int64_t, std::int64_t, std::int64_t, C64, const C64*,
                           std::int64_t, const C64*, std::int64_t, C64, C64*, std::int64_t);

}  // namespace pymom
