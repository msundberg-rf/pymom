"""Test matrices and error measure of LAPACK for complex symmetric systems, in NumPy.

Translated from the LAPACK test programs (TESTING/LIN: zlatb4.f, zchksy.f, zlatsy.f, zsyt02.f;
https://github.com/Reference-LAPACK/lapack). Changed: Python instead of Fortran, NumPy's random numbers,
full instead of triangular storage, orthogonal factors from a QR factorisation. Their licence:

    Copyright (c) 1992-2025 The University of Tennessee and The University
                            of Tennessee Research Foundation.  All rights
                            reserved.
    Copyright (c) 2000-2025 The University of California Berkeley. All
                            rights reserved.
    Copyright (c) 2006-2025 The University of Colorado Denver.  All rights
                            reserved.

    $COPYRIGHT$

    Additional copyrights may follow

    $HEADER$

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are
    met:

    - Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    - Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer listed
      in this license in the documentation and/or other materials
      provided with the distribution.

    - Neither the name of the copyright holders nor the names of its
      contributors may be used to endorse or promote products derived from
      this software without specific prior written permission.

    The copyright holders provide no reassurances that the source code
    provided does not infringe any patent, copyright, or any other
    intellectual property rights of third parties.  The copyright holders
    disclaim any liability to any recipient for claims brought against
    recipient by any third party for infringement of that parties
    intellectual property rights.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
    A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
    OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
    LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
    THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import math

import numpy as np

EPS = 2.0**-53  # DLAMCH('Epsilon') with rounding
BAD_1 = math.sqrt(0.1 / EPS)  # condition numbers of the types 7 and 8 (zlatb4.f): 3.0e7, 9.0e14
BAD_2 = 0.1 / EPS
SMALL = 0.25 * (2.0**-1022 / EPS)
KINDS = {
    1: "diagonal", 2: "random", 3: "first row and column zero", 4: "last row and column zero",
    5: "middle row and column zero", 6: "last half of the rows and columns zero",
    7: "condition 3e7", 8: "condition 9e14", 9: "very small numbers", 10: "very large numbers",
    11: "special diagonal blocks",
}
SINGULAR = (3, 4, 5, 6)


def _disc(rng):
    """A random number in the unit disc (ZLARND, distribution 4)."""
    return math.sqrt(rng.random()) * np.exp(2j * math.pi * rng.random())


def _circle(rng):
    """A random number on the unit circle (ZLARND, distribution 5)."""
    return np.exp(2j * math.pi * rng.random())


def _special_blocks(n, rng):
    """ZLATSY, lower triangle: blocks of 5 whose entries upset the choice of pivots."""
    alpha = (1.0 + math.sqrt(17.0)) / 8.0
    beta = alpha - 1.0 / 1000.0
    x = np.zeros((n, n), complex)

    def three(i):  # rows i, i + 1, i + 2
        a = alpha**3 * _circle(rng)
        b = _circle(rng) / alpha
        c = a - 2j * b
        x[i, i], x[i + 2, i], x[i + 2, i + 1], x[i + 2, i + 2] = a, b, c / beta, c
        x[i + 1, i + 1] = _disc(rng)

    def two(i):  # rows i, i + 1
        x[i, i], x[i + 1, i + 1] = _disc(rng), _disc(rng)
        x[i + 1, i] = 2.0 * max(x[i, i], x[i + 1, i + 1], key=abs)

    i = 0
    while n - i >= 5:
        three(i)
        two(i + 3)
        i += 5
    if n - i >= 3:
        three(i)
        i += 3
    if n - i == 2:
        two(i)
    elif n - i == 1:
        x[i, i] = _disc(rng)
    return x + np.tril(x, -1).T


def matrix(kind, n, seed=0):
    """The complex symmetric test matrix `kind` (1 to 11, `KINDS`) of size n."""
    rng = np.random.default_rng(seed)
    if kind == 11:
        return _special_blocks(n, rng)
    condition = {7: BAD_1, 8: BAD_2}.get(kind, 2.0)
    size = {9: SMALL, 10: 1.0 / SMALL}.get(kind, 1.0)
    values = condition ** (-np.arange(n) / max(n - 1, 1))
    if kind == 1:
        return np.diag(values * np.exp(2j * math.pi * rng.random(n)))
    u = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    a = (u * values) @ u.T
    a = (a + a.T) / 2 * size
    if kind in (3, 4, 5):
        zero = {3: 0, 4: n - 1, 5: n // 2}[kind]
        a[zero, :] = a[:, zero] = 0.0
    elif kind == 6:
        a[n // 2:, :] = a[:, n // 2:] = 0.0
    return a


def error(a, x, b):
    """ZSYT02: the largest |b - A x| / (|A| |x| eps) over the columns, in the 1-norm. LAPACK's limit: 30."""
    size = np.abs(a).sum(0).max()
    if size == 0.0:
        return 1.0 / EPS
    rest, length = np.abs(b - a @ x).sum(0), np.abs(x).sum(0)
    return max((r / size / s / EPS if s > 0.0 else 1.0 / EPS for r, s in zip(rest, length)), default=0.0)
