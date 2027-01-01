// BLAS and LAPACK of SciPy, by the addresses that scipy.linalg.cython_blas and cython_lapack give
// (documented interface). Set once when the module is loaded. Called from our own threads, so the
// threads of the library itself must be off meanwhile: Python switches them (package Sec. 4.5).
#pragma once

#include <complex>

#include "base.hpp"

namespace pymom {

using C32 = std::complex<float>;
using C64 = std::complex<double>;

// Fortran interface: everything by address, matrices column by column, int of 32 bits.
struct LinearAlgebra {
    void (*cgemm)(const char*, const char*, const int*, const int*, const int*, const C32*, const C32*,
                  const int*, const C32*, const int*, const C32*, C32*, const int*) = nullptr;
    void (*zgemm)(const char*, const char*, const int*, const int*, const int*, const C64*, const C64*,
                  const int*, const C64*, const int*, const C64*, C64*, const int*) = nullptr;
    void (*cgeqrf)(const int*, const int*, C32*, const int*, C32*, C32*, const int*, int*) = nullptr;
    void (*cungqr)(const int*, const int*, const int*, C32*, const int*, const C32*, C32*, const int*,
                   int*) = nullptr;
    void (*zheevd)(const char*, const char*, const int*, C64*, const int*, double*, C64*, const int*,
                   double*, const int*, int*, const int*, int*) = nullptr;
    void (*zgetrf)(const int*, const int*, C64*, const int*, int*, int*) = nullptr;
    void (*zgetri)(const int*, C64*, const int*, const int*, C64*, const int*, int*) = nullptr;
};
extern LinearAlgebra linear_algebra;

// c = alpha op(a) op(b) + beta c; op: 'N', 'T' or 'C'. rows, columns of c; inner: the common length.
// Nothing for rows or columns 0; c = beta c for inner = 0. T = C32 or C64.
template <class T>
void product(char op_a, char op_b, std::int64_t rows, std::int64_t columns, std::int64_t inner, T alpha,
             const T* a, std::int64_t step_a, const T* b, std::int64_t step_b, T beta, T* c,
             std::int64_t step_c);

}  // namespace pymom
