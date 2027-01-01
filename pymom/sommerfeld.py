"""Sommerfeld integrals of order 0 (ladder rung 4): detour and real-axis tail.

Rung 4, WP-04a: the integral of f(k_rho) J_0(k_rho rho) k_rho from 0 to the break point a along
a semi-elliptical detour in the first quadrant (spec/algorithms/integration-path.md).
Rung 4, WP-04b: the integral of the same integrand along the real axis from a to infinity, by
graded 16-point panels, the modified Sidi partition and the Mosig-Michalski weighted averages,
or by direct integration when the exponential decay dominates
(spec/algorithms/tail-extrapolation.md, steps 1-8).
Rung 4, WP-04c: the driver `s0`, S_0 = (I + S)/(2 pi) with its error estimate, scale and
condition number (spec/algorithms/sommerfeld-driver.md Sec. 4.1). Input checks of every entry
point: `pymom._checks` (Q148).
Rung 6, WP-06a: the subtracted integrand of the regular part at z = z' (driver Sec. 4.1 steps
1, 2a, 4, 6 and Sec. 4.3 with the input C_s; D46, D47, D49) and the tail's `algebraic` mode
for rho = 0 (tail-extrapolation.md step 4a; D48, D51) with C_s as a stopping scale (step 7).
"""

import cmath
import functools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import j0, jn_zeros, jv

from pymom import _checks
from pymom.kernels import KRHO_MIN
from pymom.tl import EPS_0, MU_0

C_H = 2.0
"""Height constant: h = k0 if k0 rho <= C_H, else C_H / rho (step 3).

Decision: D13
"""

N_GAUSS = 16
"""Gauss-Legendre points per panel (step 5).

Decision: D10
"""

M0_MIN = 4
"""Smallest first panel count: M_0 = max(M0_MIN, ceil(a rho / pi)) (step 8).

Decision: D12
"""

TAU = 1.0e-12
"""Stopping tolerance of the panel doubling, relative to A (step 8).

Decision: D12
"""

TAU_S = 1.0e-9
"""Stagnation is accepted only if the last difference is below TAU_S A (step 8).

Decision: D12
"""

STAGNATION_FACTOR = 4.0
"""Stagnation: the difference has not fallen by this factor over two doublings (step 8).

Decision: D12
"""

M_MAX = 65536
"""Largest panel count; more panels needed raises ValueError (step 8).

Decision: D12
"""

C_E = 200.0
"""Floor term of the error estimate: E = Delta + C_E eps_mach A (step 9).

Decision: D79
"""

EPS_MACH = 2.0**-52  # machine constant, not a setting (step 9)

_DEFAULTS = {"c_h": C_H, "tau": TAU, "tau_s": TAU_S, "m_max": M_MAX}


@dataclass(frozen=True)
class PathResult:
    """Result of `path_integral`.

    Implements: AA-035a

    integral    : I = integral of f(k_rho) J_0(k_rho rho) k_rho dk_rho along the detour
    abs_integral: A, the absolute-value integral (the scale of all errors)
    error       : E, error estimate (integration-path.md Sec. 7)
    panels      : final panel count M
    stagnated   : True if the doubling ended by the stagnation rule, not by tau
    a, h        : break point and height of the path, rad/m
    settings    : keyword settings (c_h, tau, tau_s, m_max) passed with a value other than the
                  module default (D50); `a` is recorded in its own field
    Units of I, A, E: those of f times rad^2/m^2.
    """

    integral: complex
    abs_integral: float
    error: float
    panels: int
    stagnated: bool
    a: float
    h: float
    settings: dict = field(default_factory=dict)


def _scales(stack, omega):
    """Steps 1-2 of integration-path.md Sec. 4: (k0, n_max) of a stack, with the scope guard.

    Serves `path_integral`, `s0`, and `greens._regular_pair` / `_space_pair` (the admission
    rule of the path cache, WP-08c-2), i.e. the public `mom.mesh_kernels` and
    `tables.kernel_table`; `s0` computes them once and passes the break point a in. k0 = omega sqrt(mu0 eps0) as in `pymom.tl.layer_constants`.
    n_max^2 = max over all layers of max(Re(mu_t eps_z), Re(eps_t mu_z)).
    Raises ValueError if any layer is not ordinary (Re eps_t, Re eps_z, Re mu_t, Re mu_z,
    Re(mu_t eps_z) or Re(eps_t mu_z) <= 0).
    """
    k0 = omega * math.sqrt(MU_0 * EPS_0)
    n2 = -math.inf
    for n, layer in enumerate(stack.layers, start=1):
        p_e = (layer.mu_t * layer.eps_z).real
        p_h = (layer.eps_t * layer.mu_z).real
        parts = (layer.eps_t.real, layer.eps_z.real, layer.mu_t.real, layer.mu_z.real, p_e, p_h)
        if not all(x > 0 for x in parts):
            raise ValueError(
                f"layer {n} is not ordinary (scope guard, integration-path.md step 1): "
                f"Re eps_t, Re eps_z, Re mu_t, Re mu_z, Re(mu_t eps_z), Re(eps_t mu_z) = "
                f"{parts!r} must all be > 0")
        n2 = max(n2, p_e, p_h)
    return k0, math.sqrt(n2)


def _default_a(k0, n_max):
    """Default break point a = k0 (n_max + 1) (D14; integration-path.md step 2).

    Serves `path_integral` and `s0`, so that both form the default a by one expression.
    """
    return k0 * (n_max + 1.0)


@functools.lru_cache(maxsize=None)
def _gauss_legendre(n):
    """Gauss-Legendre nodes and weights of order n on [-1, 1]
    (`numpy.polynomial.legendre.leggauss`, D10) as two tuples of Python floats, computed
    once per order and reused. Serves `path_integral` and `partial_integral`."""
    x, w = np.polynomial.legendre.leggauss(n)
    return tuple(float(v) for v in x), tuple(float(v) for v in w)


def _halfspace_constants(stack, omega):
    """(k_t^2, nu^p) of every half-space layer and both modes, for check 2 of step 6.

    Same expressions and operation order as `pymom.tl.layer_constants`, which does not return
    them.
    """
    k0 = omega * math.sqrt(MU_0 * EPS_0)
    out = []
    for n in range(1, stack.n_layers + 1):
        if stack.thickness(n) is not None:
            continue
        layer = stack.layers[n - 1]
        kt2 = k0**2 * layer.mu_t * layer.eps_t
        for nu in (layer.eps_t / layer.eps_z, layer.mu_t / layer.mu_z):
            out.append((kt2, nu))
    return out


def _panel_nodes(a, h, m_panels, x, wts):
    """Nodes k_rho, Jacobians dk_rho/dt and weights W of step 4-5 for M panels, in node order."""
    nodes = []
    for m in range(1, m_panels + 1):
        for xi, wi in zip(x, wts):
            t = (math.pi / m_panels) * (m - 1 + (1.0 + xi) / 2.0)
            krho = a * math.sin(t / 2.0) ** 2 + 1j * h * math.sin(t)
            dk = (a / 2.0) * math.sin(t) + 1j * h * math.cos(t)
            nodes.append((krho, dk, (math.pi / (2.0 * m_panels)) * wi))
    return nodes


def _check_nodes(nodes, halfspace):
    """Step 6, before f is called: node floor (D11) and Im w <= 0 for half-space layers."""
    for krho, _, _ in nodes:
        if abs(krho) < KRHO_MIN:
            raise ValueError(
                f"path node |k_rho| = {abs(krho)!r} rad/m is below {KRHO_MIN!r} (decision D11)")
        for kt2, nu in halfspace:
            w = complex(kt2) - complex(nu) * complex(krho) ** 2
            if w.imag > 0:
                raise ValueError(
                    "branch precondition Im w <= 0 violated at a path node "
                    f"(k_rho = {krho!r}, w = {w!r}; kz-branch.md Sec. 6)")


def _sum(f, rho, nodes):
    """Step 7: I_M and A_M as plain sums over panels, then nodes (f called once per node)."""
    total = 0.0j
    absolute = 0.0
    for krho, dk, w in nodes:
        fv = f(krho) * complex(jv(0, krho * rho)) * krho * dk
        total += w * fv
        absolute += w * abs(fv)
    return total, absolute


def path_integral(f, stack, omega, rho, *, a=None, c_h=C_H, tau=TAU, tau_s=TAU_S, m_max=M_MAX):
    """Detour integral of f(k_rho) J_0(k_rho rho) k_rho from 0 to the break point a.

    Implements: AA-035a
    Decision: D8, D10, D11, D12, D13, D14, D15, D79

    Procedure: spec/algorithms/integration-path.md Sec. 4 steps 1-9. Path: upper half of the
    ellipse k_rho(t) = a sin^2(t/2) + j h sin t, t in [0, pi] (D8), M panels of 16-point
    Gauss-Legendre in t (D10), M doubled from M_0 until the difference is below tau A
    (converged) or has stagnated (D12). J_0 by `scipy.special.jv` (D15). The factor 1/(2 pi)
    is not applied.

    f     : callable of one complex k_rho (rad/m), returns a complex number; analytic in the
            open first quadrant with decaying exponentials; called once per node
    stack : `pymom.tl.Stack`; used for the break point and the branch check only
    omega : angular frequency, rad/s, > 0 (D67)
    rho   : lateral distance, m, >= 0
    a     : break point, rad/m; default k0 (n_max + 1) (D14)
    c_h   : height constant (D13); tau, tau_s : relative tolerances (D12);
    m_max : largest panel count (D12)
    Returns `PathResult`.

    Raises ValueError for: rho < 0 or not a finite real number; omega <= 0 or not a finite
    real number; a, c_h, tau, tau_s not positive finite real numbers; m_max not an integer
    (bool excluded) or < 1 ("real number" is the rule of `_checks.real`: a Python or NumPy
    complex, a bool, a string, None are not); a layer that is not ordinary; a node with
    |k_rho| < `KRHO_MIN` or Im w > 0 (raised before f is called at that M); more than m_max
    panels needed, including M_0 > m_max (raised before f is called at all); I_M or A_M not
    finite after a sum (f returned nan or inf; Q148 (iv)).
    """
    # Checks (Q148): one rule for every real argument, `_checks`; the returned floats are used.
    rho = _checks.non_negative("rho", rho)
    omega = _checks.positive("omega", omega)
    k0, n_max = _scales(stack, omega)
    if a is None:
        a = _default_a(k0, n_max)
    a = _checks.positive("a", a)
    c_h = _checks.positive("c_h", c_h)
    tau = _checks.positive("tau", tau)
    tau_s = _checks.positive("tau_s", tau_s)
    m_max = _checks.integer("m_max", m_max, 1)
    h = k0 if k0 * rho <= c_h else c_h / rho

    given = {"c_h": c_h, "tau": tau, "tau_s": tau_s, "m_max": m_max}
    settings = {k: v for k, v in given.items() if v != _DEFAULTS[k]}
    halfspace = _halfspace_constants(stack, omega)
    x, wts = _gauss_legendre(N_GAUSS)

    def evaluate(m_panels):
        nodes = _panel_nodes(a, h, m_panels, x, wts)
        _check_nodes(nodes, halfspace)
        i_m, a_m = _sum(f, rho, nodes)
        # Q148 (iv): a nan or inf from f is named here, not reported as "not converged".
        _checks.finite_value(
            f"f returned nan or inf, or a sum overflowed, on the path: I_M (M = {m_panels})", i_m)
        _checks.finite_value(
            f"f returned nan or inf, or a sum overflowed, on the path: A_M (M = {m_panels})", a_m)
        return i_m, a_m

    m_now = max(M0_MIN, math.ceil(a * rho / math.pi))
    if m_now > m_max:
        raise ValueError(f"first panel count M_0 = {m_now} exceeds m_max = {m_max}")
    i_now, a_now = evaluate(m_now)
    deltas = []
    while True:
        m_next = 2 * m_now
        if m_next > m_max:
            raise ValueError(
                f"not converged with {m_now} panels; the next count {m_next} exceeds "
                f"m_max = {m_max}")
        i_next, a_next = evaluate(m_next)
        delta = abs(i_next - i_now)
        deltas.append(delta)
        m_now, i_now, a_now = m_next, i_next, a_next
        if delta <= tau * a_now:
            err = delta + C_E * EPS_MACH * a_now
            stagnated = False
            break
        if (len(deltas) >= 3 and delta <= tau_s * a_now
                and delta > deltas[-3] / STAGNATION_FACTOR):
            err = max(delta, deltas[-2]) + C_E * EPS_MACH * a_now
            stagnated = True
            break
    return PathResult(i_now, a_now, err, m_now, stagnated, a, h, settings)


# ---------------------------------------------------------------------------------------------
# Real-axis tail (WP-04b; spec/algorithms/tail-extrapolation.md steps 1-8, without step 4a)

C_Z = 8.0
"""Panel bound from the decay: no tail panel is longer than C_Z / zeta (step 3).

Decision: D16
"""

LAST_PANEL_FRACTION = 0.5
"""Last-panel threshold of step 3: if the remnant hi - (x_m + L_m) is shorter than
LAST_PANEL_FRACTION times the bound L' at x_m + L_m, the rest [x_m, hi] is cut at its
midpoint into two equal panels.

Decision: D22, D88
"""

A_MARGIN = 1.0e-6
"""Margin between the break point and the singularities: a >= k_s (1 + A_MARGIN) (step 1).

Decision: D21
"""

C_CUT = 50.0
"""Direct mode if zeta pi > C_CUT rho (step 2); the direct interval is [a, a + C_CUT/zeta]
(step 4).

Decision: D19
"""

RESIDUAL_LIMIT = 1.0e-15
"""Residual check of direct mode: raise unless A_last <= RESIDUAL_LIMIT A (step 4).

Decision: D19
"""

MM_ORDER = 2
"""Order gained per step, mu, of the Mosig-Michalski algorithm (step 6; AC-p303).

Decision: D18
"""

TAIL_TAU = 1.0e-12
"""Stopping tolerance of the tail, relative to T_k = max |S_n| (step 7).

Decision: D20
"""

K_MAX = 40
"""Largest index k of a partial integral; more needed raises ValueError (step 7).

Decision: D20
"""

TAIL_C_E = 200.0
"""Floor term of the tail error estimate: E = Delta_K + eps_mach (TAIL_C_E + 2 xi_K rho) T
(step 8); in direct mode E = A_last + TAIL_C_E eps_mach A (step 4).

Decision: D20, D19
"""

BESSEL_ROUNDING_FACTOR = 2.0
"""The factor 2 of the Bessel-argument rounding term 2 xi_K rho of E (step 8).

Decision: D20
"""

MAX_PANELS = 10**6
"""Largest number of panels `_tail_panels` builds on one interval; more raises ValueError
(resource guard against a panel loop that would not end in reasonable time or memory, not an
accuracy setting; WP-04b-fix item 21).

Decision: D90
"""

C_R = 8.0
"""Rounding term of the algebraic mode (step 4a): stop when Delta_j <= tau T_j +
C_R eps_mach |C_s| X_j; the same term enters E. To be re-set from the measured accuracy of the
rung 3 kernels at large k_rho (driver Sec. 5.7).

Decision: D48, D51
"""

ALG_TAU_S = 1.0e-9
"""Stagnation exit of the algebraic mode (step 4a): accepted only if Delta_{j-1} <= ALG_TAU_S
T_j.

Decision: D51
"""

J_MAX = 40
"""Largest doubling index j of the algebraic mode; more needed raises ValueError (step 4a).

Decision: D48
"""

ALPHA_SUBTRACTED = 2.5
"""Envelope exponent alpha of the subtracted integrand f~ - C_s/k_rho (delta = 3), passed to
the tail by `s0` when C_s is given (driver step 4).

Decision: D47
"""

_TAIL_DEFAULTS = {"tau": TAIL_TAU, "k_max": K_MAX, "c_z": C_Z, "c_cut": C_CUT, "c_r": C_R,
                  "tau_s": ALG_TAU_S, "j_max": J_MAX}


class TailResidualError(ValueError):
    """Raised by `tail` only, for the residual check of direct mode (step 4).

    Implements: AC-066

    The kernel has not decayed by e^{-c_cut} over [a, a + c_cut/zeta]: either the declared zeta
    is too large, or zeta is right and a layer is strongly lossy (tail-extrapolation.md
    Sec. 5.4). The check is "raise unless A_last <= RESIDUAL_LIMIT A" (D19); a nan or inf
    from f is raised before it as a plain ValueError (Q159), so it does not reach this error.
    A type of its own, so that the driver
    (sommerfeld-driver.md step 4) can tell it from the other errors of the tail; a subclass
    of ValueError.
    """


@dataclass(frozen=True)
class PartialResult:
    """Result of `partial_integral`.

    Implements: AC-067

    integral    : integral of f(xi) J_0(xi rho) xi over [lo, hi]
    abs_integral: the same sum with |f(xi) J_0(xi rho) xi|
    abs_last    : absolute-value integral of the last panel (step 4)
    panels      : number of panels
    Units: those of f times rad^2/m^2.
    """

    integral: complex
    abs_integral: float
    abs_last: float
    panels: int


@dataclass(frozen=True)
class TailResult:
    """Result of `tail`.

    Implements: AC-066

    integral     : S, the tail integral from a to infinity (val_K in pe mode)
    error        : E, error estimate (tail-extrapolation.md Sec. 7)
    scale        : T; pe mode: max |S_n|, n = 0 ... K, plus |C_s|/rho if C_s is given
                   (step 7, D49); direct mode: A, the absolute-value integral (two kinds of
                   scale, Sec. 2, RF13); algebraic mode: T_J = max |val_j|, j = 1 ... J
    last_index   : K, index of the last partial integral; 0 in direct mode; J in algebraic
                   mode
    mode         : "pe", "direct" or "algebraic" (rho = 0 with C_s, step 4a)
    bridge       : B, the integral from a to xi_{-1}; 0 in direct and algebraic mode
    break_points : (xi_{-1}, xi_0, ..., xi_K); empty in direct mode; (X_0, ..., X_J) in
                   algebraic mode
    partial_sums : (S_0, ..., S_K), each with the bridge included; empty in direct mode;
                   (I_1, ..., I_J) in algebraic mode (without the remainder R_j)
    calls        : number of calls of f
    alpha        : the exponent alpha used
    settings     : keyword settings (tau, k_max, c_z, c_cut, c_r, tau_s, j_max) passed with a
                   value other than the module default (D50)
    stagnated    : True only for an algebraic-mode stop by the stagnation exit (step 4a, D51)
    Units of S, E, T, B, S_k: those of f times rad^2/m^2.
    """

    integral: complex
    error: float
    scale: float
    last_index: int
    mode: str
    bridge: complex
    break_points: tuple
    partial_sums: tuple
    calls: int
    alpha: float
    settings: dict = field(default_factory=dict)
    stagnated: bool = False


def _tail_panels(lo, hi, k_s, zeta, c_z):
    """Panel ends x_0 = lo, ..., x_n = hi of step 3 (first part); serves `partial_integral`.

    L_m = min(x_m - k_s, c_z/zeta) (second term only if zeta > 0; D16). If x_m + L_m >= hi the
    panel ends at hi. Otherwise, if the remnant hi - (x_m + L_m) is shorter than
    LAST_PANEL_FRACTION times the bound L' at x_m + L_m, [x_m, hi] is cut at its midpoint
    (D22, D88). Otherwise x_{m+1} = x_m + L_m. Requires k_s < lo.

    Raises ValueError if a panel would not advance x (L_m <= 0, nan, or x_m + L_m == x_m in
    floating point, e.g. c_z/zeta far below the spacing of floats at x_m), instead of looping
    without end. Raises ValueError as soon as the number of panels would exceed MAX_PANELS
    (D90, WP-04b-fix item 21): counted while the ends are built, no estimate beforehand.
    """

    def bound(x):
        length = x - k_s
        if zeta > 0.0:
            length = min(length, c_z / zeta)
        return length

    def check_count(n_panels, x, length):
        # n_panels: the number of panels once the ends of this step are appended (D90). The
        # message is formed only if the guard raises.
        _checks.count_guard(n_panels, MAX_PANELS, lambda: (
            f"tail interval needs more than MAX_PANELS = {MAX_PANELS!r} panels: "
            f"lo = {lo!r}, hi = {hi!r} rad/m, at x = {x!r} rad/m the bound is "
            f"L = {length!r} rad/m (c_z = {c_z!r}, zeta = {zeta!r} m; step 3, D90)"))

    ends = [lo]
    x = lo
    while True:
        length = bound(x)
        if x + length >= hi:
            check_count(len(ends), x, length)
            ends.append(hi)
            return ends
        if hi - (x + length) < LAST_PANEL_FRACTION * bound(x + length):
            check_count(len(ends) + 1, x, length)
            ends.append((x + hi) / 2.0)
            ends.append(hi)
            return ends
        if not length > 0.0 or x + length == x:
            raise ValueError(
                f"tail panel does not advance x: x = {x!r} rad/m, bound L = {length!r} rad/m "
                f"(hi = {hi!r}), c_z = {c_z!r}, zeta = {zeta!r} m; c_z/zeta is too small for "
                "the floating-point spacing at x (step 3)")
        check_count(len(ends), x, length)
        x = x + length
        ends.append(x)


def partial_integral(f, rho, lo, hi, k_s, zeta, *, c_z=C_Z):
    """Integral of f(xi) J_0(xi rho) xi over [lo, hi] on the real axis, by graded panels.

    Implements: AC-067
    Decision: D10, D16, D22

    Step 3 of spec/algorithms/tail-extrapolation.md: panels of `_tail_panels` (length
    <= min(x_m - k_s, c_z/zeta), D16; last panel by D22), on each the 16-point Gauss-Legendre
    rule of `numpy.polynomial.legendre.leggauss` (D10; computed once
    per order, `_gauss_legendre`) mapped linearly. The partial integral
    is the plain sum over panels, then nodes, of weight x f(node) J_0(node rho) node; the same
    sum with |.| gives its absolute-value integral. J_0 by `scipy.special.j0` (real argument;
    D15 as amended 2026-12-21, D129);
    rho = 0 gives J_0 = 1.

    f    : callable of one real k_rho (rad/m, a Python float), returns a number; called once
           per node, in node order
    rho  : lateral distance, m, >= 0
    lo, hi : interval, rad/m, k_s < lo <= hi
    k_s  : bound of the singularities on the real axis, rad/m, >= 0
    zeta : decay constant, m, >= 0 (0: no decay bound)
    c_z  : decay panel constant (D16)
    Returns `PartialResult`.

    Raises ValueError unless all arguments are finite real numbers (complex, bool, a string
    or None excluded; `_checks.real`), k_s >= 0, k_s < lo <= hi, rho >= 0, zeta >= 0 and
    c_z > 0 (otherwise the panel rule would not end); if a panel of `_tail_panels`
    would not advance x (c_z/zeta below the floating-point spacing at a panel end); and if
    [lo, hi] would need more than MAX_PANELS panels (D90; e.g. c_z/zeta tiny against
    hi - lo). All before f is called.
    """
    rho, lo, hi, k_s, zeta, c_z = (_checks.real(name, value) for name, value in (
        ("rho", rho), ("lo", lo), ("hi", hi), ("k_s", k_s), ("zeta", zeta), ("c_z", c_z)))
    if not (0.0 <= k_s < lo <= hi and rho >= 0.0 and zeta >= 0.0 and c_z > 0.0):
        raise ValueError(
            f"need 0 <= k_s < lo <= hi, rho >= 0, zeta >= 0, c_z > 0; got k_s={k_s!r}, "
            f"lo={lo!r}, hi={hi!r}, rho={rho!r}, zeta={zeta!r}, c_z={c_z!r}")
    ends = _tail_panels(lo, hi, k_s, zeta, c_z)
    x, wts = _gauss_legendre(N_GAUSS)
    total = 0.0j
    absolute = 0.0
    abs_last = 0.0
    for x0, x1 in zip(ends[:-1], ends[1:]):
        half = (x1 - x0) / 2.0
        mid = (x1 + x0) / 2.0
        panel_abs = 0.0
        for xi, wi in zip(x, wts):
            node = half * xi + mid
            v = half * wi * (f(node) * float(j0(node * rho)) * node)
            total += v
            panel_abs += abs(v)
        absolute += panel_abs
        abs_last = panel_abs
    return PartialResult(total, absolute, abs_last, len(ends) - 1)


def omega_ratio(k, x_prev, x_k, q, zeta, alpha):
    """Ratio Omega_k = omega_k / omega_{k-1} of the analytical remainder estimates.

    Implements: AC-077

    Omega_0 = 0 (x_prev, x_k not read); for k >= 1
    Omega_k = -e^{-q zeta} (x_prev / x_k)^alpha   (77), MM2016 p. 302, with x_n the break
    points xi_n (Algorithm 7, AC-p306). The product q zeta is formed here only.

    k      : index, integer >= 0
    x_prev : x_{k-1}, rad/m;  x_k : x_k, rad/m
    q      : half-period pi/rho, rad/m;  zeta : decay constant, m, >= 0
    alpha  : exponent of the envelope (tail-extrapolation.md Sec. 3.1), dimensionless
    Returns a float (<= 0).
    """
    if k == 0:
        return 0.0
    return -math.exp(-(q * zeta)) * (x_prev / x_k) ** alpha


def mosig_michalski(mu, k, s_k, omega_k, x, r):
    """One step of the Mosig-Michalski weighted averages (Algorithm 5, MM2016 p. 299, as printed).

    Implements: AC-062
    Decision: D18

    R(k) <- S_k; for j = 1 ... k: d = X(k-j+1) - X(k-j),
    eta = Omega_k / (1 + mu (j-1) d / X(k-j))   (asymptotic form of (61), AC-061),
    R(k-j) <- (R(k-j+1) - eta R(k-j)) / (1 - eta)   (62); returns R(0).
    One Omega_k for the whole counterdiagonal (D18).

    mu      : order gained per step (MM_ORDER in the tail)
    k       : index of the new partial sum, >= 0
    s_k     : the partial sum S_k
    omega_k : Omega_k (`omega_ratio`; Omega_0 = 0)
    x       : sequence with x[n] = X(n) for n = 0 ... k (at least k + 1 entries)
    r       : list R(0 ... k-1) from the previous calls (empty for k = 0); extended by R(k)
              and updated in place
    Returns R(0), the extrapolated value after k + 1 partial sums.

    Raises ValueError if len(r) != k.
    """
    if len(r) != k:
        raise ValueError(f"r must hold R(0 ... k-1): len(r) = {len(r)}, k = {k}")
    r.append(s_k)
    for j in range(1, k + 1):
        d = x[k - j + 1] - x[k - j]
        eta = omega_k / (1 + mu * (j - 1) * d / x[k - j])
        r[k - j] = (r[k - j + 1] - eta * r[k - j]) / (1 - eta)
    return r[0]


def _bridge_end(a, rho):
    """xi_{-1} = j_{0,m}/rho, the smallest zero of J_0(xi rho) greater than a (step 5).

    Serves `tail`. m starts at floor(a rho/pi) + 1 and grows by 1 until the last zero returned
    by `scipy.special.jn_zeros(0, m)` satisfies j_{0,m}/rho > a in floating point (D17).
    """
    m = math.floor(a * rho / math.pi) + 1
    while True:
        zeros = jn_zeros(0, m)
        if float(zeros[-1]) / rho > a:
            for z in zeros:
                if float(z) / rho > a:
                    return float(z) / rho
        m += 1


def _tail_arguments(rho, a, k_s, zeta, alpha, c_s, tau, k_max, c_z, c_cut, c_r, tau_s, j_max):
    """Step 1 of tail-extrapolation.md: the argument checks of `tail`, before f is called.

    Serves `tail` (its step 1) and `s0` (driver step 2b, Q160: the tail's argument errors are
    raised before the path calls f). Returns (rho, a, k_s, zeta, alpha, c_s, tau, k_max, c_z,
    c_cut, c_r, tau_s, j_max) as checked and converted by `_checks` (floats; c_s None or a
    complex; k_max, j_max ints). The conditions are listed in the docstring of `tail`.
    """
    rho = _checks.real("rho", rho)
    a = _checks.real("a", a)
    k_s = _checks.real("k_s", k_s)
    zeta = _checks.real("zeta", zeta)
    if c_s is not None:
        c_s = _checks.finite_number("c_s", c_s)
    if rho < 0.0:
        raise ValueError(f"rho must be >= 0, got {rho!r}")
    if zeta < 0.0:
        raise ValueError(f"zeta must be >= 0, got {zeta!r}")
    if k_s < 0.0:
        raise ValueError(f"k_s must be >= 0, got {k_s!r}")
    if a < k_s * (1.0 + A_MARGIN) or a <= k_s:
        raise ValueError(
            f"a = {a!r} must satisfy a >= k_s (1 + {A_MARGIN!r}) and a > k_s, k_s = {k_s!r} "
            "(decision D21)")
    if rho == 0.0 and zeta == 0.0 and c_s is None:
        raise ValueError("rho = 0 with zeta = 0 and no C_s: the tail integral diverges "
                         "(decision D26)")
    if c_s is not None and zeta > 0.0:
        raise ValueError(f"C_s is admitted only with zeta = 0, got zeta = {zeta!r} "
                         "(tail-extrapolation.md step 1)")
    tau = _checks.positive("tau", tau)
    c_z = _checks.positive("c_z", c_z)
    c_cut = _checks.real("c_cut", c_cut, finite=False)  # +inf allowed, nan not
    if not c_cut > 0.0:
        raise ValueError(f"c_cut must be a real number > 0 (finite or inf), got {c_cut!r}")
    if rho == 0.0 and c_s is None and not math.isfinite(c_cut):
        # With C_s and rho = 0 the mode is algebraic (step 4a), which does not use c_cut.
        raise ValueError("c_cut must be finite for rho = 0 (direct mode)")
    k_max = _checks.integer("k_max", k_max, 2)
    alpha = _checks.real("alpha", alpha)
    c_r = _checks.positive("c_r", c_r)
    tau_s = _checks.positive("tau_s", tau_s)
    j_max = _checks.integer("j_max", j_max, 4)  # the stagnation test needs j >= 4
    return rho, a, k_s, zeta, alpha, c_s, tau, k_max, c_z, c_cut, c_r, tau_s, j_max


def _finite_partial(res, where):
    """Q159: raise ValueError (not `TailResidualError`) if a partial integral of `tail` or its
    absolute-value integral is nan or inf (f returned nan or inf on [lo, hi]).

    Serves `tail`: called once per partial integral it forms (the direct interval, B, each
    u_k), before the residual check; no per-node check (Q148 (i)).
    """
    _checks.finite_value(
        f"f returned nan or inf, or a sum overflowed, in the tail ({where}): integral",
        res.integral)
    _checks.finite_value(
        f"f returned nan or inf, or a sum overflowed, in the tail ({where}): absolute-value "
        "integral", res.abs_integral)


def _algebraic_tail(f, a, k_s, c_s, tau, c_z, c_r, tau_s, j_max):
    """Step 4a of tail-extrapolation.md (algebraic mode: rho = 0, zeta = 0, C_s given).

    Serves `tail` (its mode `algebraic`), and through it `s0` for the regular part F(0)
    (driver Sec. 4.3). Written as printed in step 4a [P], [D] (D48, D51):
    g(xi) = f(xi) xi (J_0(0) = 1); X_0 = a, P_0 = a^2 g(a), I_0 = 0; for j = 1, 2, ...:
    X_j = 2 X_{j-1}; I_j = I_{j-1} + integral of g over [X_{j-1}, X_j] by step 3
    (`partial_integral` with rho = 0, zeta = 0); P_j = X_j^2 g(X_j) (one more call of f);
    R_j = (P_j - (2/9)(P_{j-1} - P_j))/X_j; val_j = I_j + R_j; T_j = max(|val_1|, ...,
    |val_j|). For j >= 3: Delta_j = max(|val_j - val_{j-1}|, |val_j - val_{j-2}|), converged
    at the first j with Delta_j <= tau T_j + c_r eps_mach |C_s| X_j. For j >= 4, if not
    converged: stagnated if Delta_j >= Delta_{j-1} and Delta_{j-1} <= tau_s T_j; then
    J = j - 1. If j would exceed j_max: ValueError, no value.

    f is the (already subtracted) integrand factor f~_r of one real k_rho; c_s is the C_s
    of the subtraction, used as a scale only (RV9). Each partial integral and each P_j is
    checked for nan or inf (ValueError, Q159).
    Returns (val_J, E, T_J, J, stagnated, (X_0, ..., X_J), (I_1, ..., I_J)) with
    E = Delta_J + c_r eps_mach |C_s| X_J if converged, and
    E = 2 max(Delta_J, Delta_{J+1}) + c_r eps_mach |C_s| X_{J+1} if stagnated.
    """
    rounding = c_r * EPS_MACH * abs(c_s)  # c_r eps_mach |C_s|, times X_j below
    xs = [a]  # X_0 ... X_j
    p_prev = a**2 * (f(a) * a)  # P_0 = X_0^2 g(X_0)
    _checks.finite_value("f returned nan or inf in the tail (algebraic mode, P_0)", p_prev)
    i_now = 0.0j  # I_0
    sums = []  # I_1 ... I_j
    vals = []  # val_1 ... val_j (vals[j - 1] = val_j)
    scales = []  # T_1 ... T_j
    deltas = {}  # Delta_j, j >= 3
    j = 0
    while True:
        j += 1
        if j > j_max:
            raise ValueError(
                f"tail (algebraic mode) not converged with j_max = {j_max} doublings "
                f"(step 4a); X = {xs[-1]!r} rad/m, last difference "
                f"{deltas.get(j - 1, math.inf)!r}, tau T = {tau * scales[-1]!r}. A wrong C_s, "
                "a kernel that is inaccurate at large k_rho, or a level very close to another "
                "interface")
        x_j = 2.0 * xs[-1]
        res = partial_integral(f, 0.0, xs[-1], x_j, k_s, 0.0, c_z=c_z)
        _finite_partial(res, f"algebraic mode, [X_{j - 1}, X_{j}]")
        xs.append(x_j)
        i_now = i_now + res.integral
        sums.append(i_now)
        p_j = x_j**2 * (f(x_j) * x_j)  # P_j = X_j^2 g(X_j)
        _checks.finite_value(
            f"f returned nan or inf in the tail (algebraic mode, P_{j})", p_j)
        r_j = (p_j - (2.0 / 9.0) * (p_prev - p_j)) / x_j
        p_prev = p_j
        vals.append(i_now + r_j)
        scales.append(max(scales[-1], abs(vals[-1])) if scales else abs(vals[-1]))
        if j >= 3:
            deltas[j] = max(abs(vals[j - 1] - vals[j - 2]), abs(vals[j - 1] - vals[j - 3]))
            if deltas[j] <= tau * scales[j - 1] + rounding * x_j:
                big_j = j
                err = deltas[big_j] + rounding * xs[big_j]
                stagnated = False
                break
            if (j >= 4 and deltas[j] >= deltas[j - 1]
                    and deltas[j - 1] <= tau_s * scales[j - 1]):
                big_j = j - 1
                err = (2.0 * max(deltas[big_j], deltas[big_j + 1])
                       + rounding * xs[big_j + 1])
                stagnated = True
                break
    return (vals[big_j - 1], err, scales[big_j - 1], big_j, stagnated, tuple(xs[:big_j + 1]),
            tuple(sums[:big_j]))


def tail(f, rho, a, k_s, zeta, *, alpha=0.5, c_s=None, tau=TAIL_TAU, k_max=K_MAX, c_z=C_Z,
         c_cut=C_CUT, c_r=C_R, tau_s=ALG_TAU_S, j_max=J_MAX):
    """Real-axis tail: integral of f(xi) J_0(xi rho) xi from the break point a to infinity.

    Implements: AC-066, AC-078
    Decision: D9, D10, D15, D16, D17, D18, D19, D20, D21, D22, D26, D48, D49, D51

    Procedure: spec/algorithms/tail-extrapolation.md Sec. 4, steps 1-8 with step 4a. Mode
    `algebraic` (step 4a, D48, D51) if rho = 0 and zeta = 0 (C_s is then given): doubling
    intervals [X_{j-1}, 2 X_{j-1}] from a with the two-term remainder R_j, stopped by
    tau T_j + c_r eps_mach |C_s| X_j or by the stagnation exit (`_algebraic_tail`). Mode
    `direct` (D19) if rho = 0 or zeta pi > c_cut rho: one partial
    integral over [a, a + c_cut/zeta] with the residual check. Otherwise mode `pe`: bridge from
    a to the first zero xi_{-1} of J_0(xi rho) above a (modified Sidi partition, D17), break
    points xi_k = xi_{-1} + (k + 1) pi/rho, partial sums S_k = B + u_0 + ... + u_k, Omega_k of
    (77), Mosig-Michalski weighted averages with mu = MM_ORDER (Algorithm 5 as printed, D9,
    D18); stop at the first k >= 2 with max(|val_k - val_{k-1}|, |val_k - val_{k-2}|) <= tau T_k,
    T_k = max |S_n| (D20), plus |C_s|/rho when C_s is given (D49; step 8 uses that T). Every
    partial integral by `partial_integral` (D10, D16, D22); J_0 by `scipy.special.j0` (real
    argument; D15 as amended 2026-12-21, D129).
    The factor 1/(2 pi) is not applied. rho = 0 is allowed for zeta > 0, or with C_s (D26).

    f     : callable of one real k_rho (rad/m), returns a number; no singularity on [a, inf)
    rho   : lateral distance, m, >= 0
    a     : break point (lower limit), rad/m; a >= k_s (1 + A_MARGIN) and a > k_s (D21)
    k_s   : bound of the singularities on the real axis, k0 n_max, rad/m, >= 0
    zeta  : decay constant of f, m, >= 0
    alpha : envelope exponent; 1/2 for kernels with delta = 1 (tail-extrapolation.md
            Sec. 3.1: a property of the kernel, not an accuracy setting); 5/2 for the
            subtracted integrand (D47)
    c_s   : None, or the C_s of a kernel from which the caller has already subtracted
            C_s/k_rho (driver step 2a): a finite number, real or complex, used only as a
            scale (steps 4a, 7); only with zeta = 0. Not a setting
    tau   : stopping tolerance relative to T (D20; also the tau of step 4a); k_max : largest
            k, integer >= 2 (D20)
    c_z   : decay panel constant (D16); c_cut : direct-mode threshold and cut (D19), > 0,
            finite or +inf (+inf: never direct mode; needs rho > 0)
    c_r   : rounding term of step 4a, > 0 (D48, D51); tau_s : stagnation limit of step 4a,
            > 0 (D51); j_max : largest doubling index of step 4a, integer >= 4 (D48)
    Returns `TailResult`.

    Raises ValueError for: rho, zeta, a, k_s or alpha not a finite real number; rho < 0,
    zeta < 0, k_s < 0; a < k_s (1 + A_MARGIN) or a <= k_s; rho = 0 with zeta = 0 and no C_s
    (divergent); C_s given with zeta > 0; C_s (if not None) not a finite number
    (`_checks.finite_number`: a bool, a string, a list, nan, inf rejected); tau, c_z, c_r or tau_s not a
    positive finite real number; c_cut not a positive real number or nan; c_cut infinite with
    rho = 0 and no C_s (direct mode); k_max not an integer (bool excluded) or < 2; j_max not an integer or < 4. "Real number"
    is one rule for all of them (`_checks.real`): a Python or numpy complex, a Python or numpy
    bool, a string, None and an int too large for a float are not. All these are raised
    before f is called (step 1 is `_tail_arguments`, which `s0` also calls before its path).
    Also for a panel that does not advance x (`_tail_panels`: c_z/zeta below the
    floating-point spacing at a panel end), for an interval that would need more than
    MAX_PANELS panels (`_tail_panels`, D90: c_z/zeta tiny against the interval), and for no
    convergence with k <= k_max, or with j <= j_max in algebraic mode (no value returned).
    In direct mode the no-progress and
    panel-count errors come before f is called; in pe mode they can come from a later
    partial integral (a later k, or the first after the bridge), after f was called.
    Raises ValueError (not `TailResidualError`) when a partial integral it forms (the direct
    interval, the bridge B, a u_k, a doubling interval of step 4a) or its absolute-value
    integral is nan or inf, or a P_j of step 4a is, i.e. f returned nan or inf there (Q159;
    checked before the residual check, once per partial integral). Raises `TailResidualError` (a ValueError) for the residual check of direct
    mode, unless A_last <= RESIDUAL_LIMIT A (D19). A finite S with an overflow elsewhere is
    left to the driver's step 7.
    """
    # Step 1: checks (`_tail_arguments`, also called by `s0` before its path, Q160).
    rho, a, k_s, zeta, alpha, c_s, tau, k_max, c_z, c_cut, c_r, tau_s, j_max = _tail_arguments(
        rho, a, k_s, zeta, alpha, c_s, tau, k_max, c_z, c_cut, c_r, tau_s, j_max)

    given = {"tau": tau, "k_max": k_max, "c_z": c_z, "c_cut": c_cut, "c_r": c_r,
             "tau_s": tau_s, "j_max": j_max}
    settings = {k: v for k, v in given.items() if v != _TAIL_DEFAULTS[k]}
    n_calls = 0

    def g(xi):
        nonlocal n_calls
        n_calls += 1
        return f(xi)

    # Step 2: mode (written as zeta pi > c_cut rho, nothing divided by rho).
    if rho == 0.0 and zeta == 0.0:
        # Step 4a: algebraic mode (C_s is given, checked in step 1).
        val, err, scale, big_j, stagnated, xs, sums = _algebraic_tail(
            g, a, k_s, c_s, tau, c_z, c_r, tau_s, j_max)
        return TailResult(val, err, scale, big_j, "algebraic", 0.0j, xs, sums, n_calls, alpha,
                          settings, stagnated)
    if rho == 0.0 or zeta * math.pi > c_cut * rho:
        # Step 4: direct mode.
        res = partial_integral(g, rho, a, a + c_cut / zeta, k_s, zeta, c_z=c_z)
        _finite_partial(res, "direct interval")  # Q159: before the residual check
        # Written as "not (A_last <= limit A)", so that a nan in A_last or A raises (D19).
        if not (res.abs_last <= RESIDUAL_LIMIT * res.abs_integral):
            raise TailResidualError(
                f"direct mode: A_last = {res.abs_last!r} is not <= {RESIDUAL_LIMIT!r} A "
                f"(A = {res.abs_integral!r}): the kernel has not decayed by e^-c_cut over "
                f"[a, a + c_cut/zeta]. Either the declared zeta = {zeta!r} m is too large, or "
                "zeta is right and a layer is strongly lossy (tail-extrapolation.md Sec. 5.4)")
        err = res.abs_last + TAIL_C_E * EPS_MACH * res.abs_integral
        return TailResult(res.integral, err, res.abs_integral, 0, "direct", 0.0j, (), (),
                          n_calls, alpha, settings)

    # Step 5: bridge (modified Sidi partition).
    q = math.pi / rho
    xi_m1 = _bridge_end(a, rho)
    res = partial_integral(g, rho, a, xi_m1, k_s, zeta, c_z=c_z)
    _finite_partial(res, "bridge B")  # Q159
    bridge = res.integral

    # Steps 6-7: partial sums, extrapolation, stopping.
    xs = []  # X(n) = xi_n, n = 0 ... k
    r = []
    sums = []
    vals = []
    s = bridge
    s_max = 0.0  # max |S_n|
    cs_scale = 0.0 if c_s is None else abs(c_s) / rho  # step 7 with C_s (D49)
    scale = 0.0
    delta = math.inf
    k = 0
    while True:
        if k > k_max:
            raise ValueError(
                f"tail not converged with k_max = {k_max} partial integrals (step 7); "
                f"last difference {delta!r}, tau T = {tau * scale!r}")
        xs.append(xi_m1 + (k + 1) * q)  # product form, not accumulated
        lo = xi_m1 if k == 0 else xs[k - 1]
        res = partial_integral(g, rho, lo, xs[k], k_s, zeta, c_z=c_z)
        _finite_partial(res, f"u_k, k = {k}")  # Q159
        s = s + res.integral
        sums.append(s)
        s_max = max(s_max, abs(s))
        scale = s_max + cs_scale  # T_k (step 7); exactly max |S_n| without C_s
        om = omega_ratio(k, xs[k - 1] if k >= 1 else None, xs[k], q, zeta, alpha)
        vals.append(mosig_michalski(MM_ORDER, k, s, om, xs, r))
        if k >= 2:
            delta = max(abs(vals[k] - vals[k - 1]), abs(vals[k] - vals[k - 2]))
            if delta <= tau * scale:
                break
        k += 1

    # Step 8: return.
    err = delta + EPS_MACH * (TAIL_C_E + BESSEL_ROUNDING_FACTOR * xs[k] * rho) * scale
    return TailResult(vals[k], err, scale, k, "pe", bridge, (xi_m1, *xs), tuple(sums),
                      n_calls, alpha, settings)


# ---------------------------------------------------------------------------------------------
# Driver (WP-04c, WP-06a; spec/algorithms/sommerfeld-driver.md Sec. 4.1 steps 1-7)

G_P = 10.0
"""Weight g_p of the path estimate E_p in E_S when the path floor is high: `stagnated`, or
E_p > PATH_FLOOR A, or k0 n_max zeta >= SEPARATION_LIMIT (driver step 6, Sec. 5.5).

Decision: D92
"""

PATH_FLOOR = 1.0e-13
"""Path-floor trigger of g_p: E_p > PATH_FLOOR A (driver step 6; integration-path.md Sec. 7).

Decision: D92
"""

SEPARATION_LIMIT = 30.0
"""Separation trigger of g_p: k0 n_max zeta >= SEPARATION_LIMIT (driver step 6, Sec. 5.5).

Decision: D92
"""

G_T = 4.0
"""Weight g_t of the tail estimate E_t in E_S after a retry (driver step 6, Sec. 5.3).

Decision: D25
"""

C_RETRY = 2.0e5
"""Cost cap of the retry: retried only if zeta pi <= C_RETRY rho (driver step 4, Sec. 5.3).

Decision: D25
"""

_S0_DEFAULTS = {"c_h": C_H, "retry": False, "c_retry": C_RETRY}
_PATH_OPTIONS = frozenset({"tau", "tau_s", "m_max"})
_TAIL_OPTIONS = frozenset({"tau", "k_max", "c_z", "c_cut", "c_r", "tau_s", "j_max"})


@dataclass(frozen=True)
class S0Result:
    """Result of `s0`.

    Implements: AA-035

    value   : S_0 = (I + S)/(2 pi)
    error   : E_S = (g_p E_p + g_t E_t)/(2 pi), an estimate, not a bound (driver Sec. 7)
    scale   : N = (A + T)/(2 pi), not an error bound
    kappa   : N/|S_0|, math.inf if S_0 == 0; with C_s and rho > 0: N/|C_s/(2 pi rho) + F|
              (driver step 6, RV5)
    a       : the break point used by the path and the tail (the same float), rad/m
    path    : `PathResult` of the detour
    tail    : `TailResult` of the tail call whose result is used (the retry's if retried)
    g_p, g_t: the weights of step 6
    retried : True if the tail was called a second time with c_cut = inf (step 4, D25)
    settings: `s0`'s own keyword settings (c_h, retry, c_retry) given with a value other than
              the default, and `a` if it was given (D50); the path and the tail record theirs
    c_s     : the C_s given (as a complex), or None; an input, not a setting. With C_s the
              value is the regular part F = S_0{f - C_s/k_rho} (driver Sec. 4.3)
    Units of S_0, E_S, N: those of f times rad^2/m^2.
    """

    value: complex
    error: float
    scale: float
    kappa: float
    a: float
    path: PathResult
    tail: TailResult
    g_p: float
    g_t: float
    retried: bool
    settings: dict = field(default_factory=dict)
    c_s: complex | None = None


def _options(name, options, allowed):
    """A copy of the options dict `options` (None: empty); ValueError for a value that is not
    a dict or a key not in `allowed`.

    Serves `s0` (path_options, tail_options); the values are checked by `path_integral` and
    `_tail_arguments`.
    """
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError(f"{name} must be a dict or None, got {options!r}")
    unknown = sorted((repr(k) for k in options if k not in allowed))
    if unknown:
        raise ValueError(f"{name}: unknown key(s) {', '.join(unknown)}; allowed: "
                         f"{sorted(allowed)!r}")
    return dict(options)


def s0(f, stack, omega, rho, zeta, *, a=None, c_h=C_H, retry=False, c_retry=C_RETRY,
       path_options=None, tail_options=None, c_s=None):
    """Sommerfeld integral of order 0, S_0{f}(rho) = (1/2 pi) int_0^inf f J_0(k_rho rho) k_rho.

    Implements: AA-035, AB-055, AA-034
    Decision: D13, D14, D23, D24, D25, D26, D46, D47, D49, D92

    Procedure: spec/algorithms/sommerfeld-driver.md Sec. 4.1 steps 1-7 (WP-04c; C_s: WP-06a).
    S_0 = (I + S)/(2 pi) (AA-035): I from `path_integral` (detour from 0 to a), S from
    `tail` (real axis from a, alpha = 1/2); the sum is formed first, then divided once by
    2 pi. k0 and n_max are computed once; k_s = k0 n_max; a = k0 (n_max + 1) unless given
    (D14); the same float a goes to the path and to the tail. Retry (D25 as amended): only if
    `retry` is true, the tail raised `TailResidualError`, rho > 0 and zeta pi <= c_retry rho;
    one more tail call with c_cut = inf, its E_t then weighted by G_T. E_S = (g_p E_p +
    g_t E_t)/(2 pi), g_p = G_P if the path stagnated, or E_p > PATH_FLOOR A, or
    k0 n_max zeta >= SEPARATION_LIMIT (D92), else 1; N = (A + T)/(2 pi); kappa = N/|S_0|. The
    driver reports E_S and kappa and never raises because they are large (D24); its tests
    use the tolerance of D23 against the closed form of AB-055.
    With C_s (zeta = 0 only; driver Sec. 4.3): step 2a forms f_r(k_rho) = f(k_rho) -
    C_s/k_rho at every node from the unchanged f (D46) and passes f_r to the path and the tail;
    the tail gets alpha = ALPHA_SUBTRACTED (D47) and C_s (its stopping scale T + |C_s|/rho for
    rho > 0, D49; its algebraic mode for rho = 0, D48, D51); the value is the regular part
    F = S_0{f - C_s/k_rho}, and kappa = N/|C_s/(2 pi rho) + F| for rho > 0, N/|F| at rho = 0.
    The retry is never taken with C_s (zeta = 0: no direct mode for rho > 0).

    f     : callable of one complex k_rho (rad/m), returns a number: the f~ of
            integration-path.md Sec. 2 and tail-extrapolation.md Sec. 2 (decay constant zeta)
    stack : `pymom.tl.Stack`, for the scales and the branch check of the path
    omega : angular frequency, rad/s, > 0
    rho   : lateral distance, m, >= 0; rho = 0 only with zeta > 0 (D26), or with C_s
    zeta  : decay constant of f (AC-004), m, >= 0
    a     : break point, rad/m, > 0; default k0 (n_max + 1) (D14)
    c_h   : height constant of the path (D13)
    retry : bool (numpy.bool_ allowed): whether step 4 may retry (default false, D25 amended)
    c_retry      : cost cap of the retry, > 0 (D25)
    path_options : dict with keys from {tau, tau_s, m_max}, passed to `path_integral` unchanged
    tail_options : dict with keys from {tau, k_max, c_z, c_cut, c_r, tau_s, j_max}, passed to
                   `tail` unchanged
    c_s   : None, or the coefficient C_s of the subtracted term C_s/k_rho (driver Sec. 4.3):
            a finite number, real or complex; only with zeta = 0. An input, not a setting
    Returns `S0Result`.

    Raises ValueError, before f is called, for: rho or zeta not a finite real number >= 0;
    omega, a (if given), c_h or c_retry not a finite real number > 0 (`_checks.real`: a
    complex, a bool, a string, None are not real numbers); retry not a bool; an options
    argument that is not a dict or has an unknown key; rho = 0 with zeta = 0 and no C_s (D26);
    C_s not a finite number, or given with zeta > 0; a layer
    that is not ordinary (`_scales`); any argument error of the tail for the values s0 passes
    to it (step 2b, `_tail_arguments`, Q160; e.g. a < k_s (1 + A_MARGIN), D21, c_cut = inf
    with rho = 0 and no C_s, or c_r, tau_s, j_max out of range); a value of path_options rejected by `path_integral`, or M_0 > m_max. After
    f was called: the errors of `path_integral` (not converged; nan or inf from f) and of
    `tail` (k_max; j_max; the panel guards; nan or inf from f; `TailResidualError` unless
    retried) and
    any error of the retry, passed on unchanged; ValueError if S_0, E_S or N is not finite
    (step 7, Q51).
    """
    # Step 1: checks (Q148; all before f is called).
    rho = _checks.non_negative("rho", rho)
    zeta = _checks.non_negative("zeta", zeta)
    omega = _checks.positive("omega", omega)
    a_given = a is not None
    if a_given:
        a = _checks.positive("a", a)
    c_h = _checks.positive("c_h", c_h)
    c_retry = _checks.positive("c_retry", c_retry)
    if not isinstance(retry, (bool, np.bool_)):
        raise ValueError(f"retry must be a bool, got {retry!r}")
    retry = bool(retry)
    path_options = _options("path_options", path_options, _PATH_OPTIONS)
    tail_options = _options("tail_options", tail_options, _TAIL_OPTIONS)
    if c_s is not None:
        c_s = _checks.finite_number("c_s", c_s)
        if zeta > 0.0:
            raise ValueError(f"C_s is admitted only with zeta = 0, got zeta = {zeta!r} "
                             "(driver step 1)")
    if rho == 0.0 and zeta == 0.0 and c_s is None:
        raise ValueError("rho = 0 with zeta = 0 and no C_s: S_0 diverges (decision D26)")
    alpha = 0.5 if c_s is None else ALPHA_SUBTRACTED  # step 4 (D47)

    # Step 2: scales, once; one float a for the path and the tail.
    k0, n_max = _scales(stack, omega)
    k_s = k0 * n_max
    if not a_given:
        a = _default_a(k0, n_max)

    # Step 2b (Q160): the tail's argument checks on the values s0 passes, before the path.
    _tail_arguments(rho, a, k_s, zeta, alpha, c_s, **{**_TAIL_DEFAULTS, **tail_options})

    # Step 2a (D46): with C_s, f_r = f - C_s/k_rho at every node, from the unchanged f.
    if c_s is None:
        f_r = f
    else:
        def f_r(krho):
            return f(krho) - c_s / krho

    # Step 3: path.
    path = path_integral(f_r, stack, omega, rho, a=a, c_h=c_h, **path_options)

    # Step 4: tail, with the retry of D25 (outside the except clause, so that an error of the
    # retry is passed on as it is).
    retried = False
    try:
        tail_result = tail(f_r, rho, a, k_s, zeta, alpha=alpha, c_s=c_s, **tail_options)
    except TailResidualError:
        if not (retry and rho > 0.0 and zeta * math.pi <= c_retry * rho):
            raise
        tail_result = None
    if tail_result is None:
        tail_result = tail(f_r, rho, a, k_s, zeta, alpha=alpha, c_s=c_s,
                           **{**tail_options, "c_cut": math.inf})
        retried = True

    # Step 5: the sum first, then one division by 2 pi.
    value = (path.integral + tail_result.integral) / (2.0 * math.pi)

    # Step 6: error estimate, scale, condition number.
    high_floor = (path.stagnated or path.error > PATH_FLOOR * path.abs_integral
                  or k_s * zeta >= SEPARATION_LIMIT)
    g_p = G_P if high_floor else 1.0
    g_t = G_T if retried else 1.0
    error = (g_p * path.error + g_t * tail_result.error) / (2.0 * math.pi)
    scale = (path.abs_integral + tail_result.scale) / (2.0 * math.pi)
    if c_s is not None and rho > 0.0:
        full = c_s / (2.0 * math.pi * rho) + value  # K_s + F (RV5)
    else:
        full = value
    kappa = math.inf if full == 0 else scale / abs(full)

    # Step 7: raise if not finite (Q51); never for a large E_S or kappa (D24).
    if not (cmath.isfinite(value) and math.isfinite(error) and math.isfinite(scale)):
        raise ValueError(
            f"S_0, E_S or N is not finite: S_0 = {value!r}, E_S = {error!r}, N = {scale!r} "
            "(f returned nan or inf, or a sum overflowed; driver step 7)")

    given = {"c_h": c_h, "retry": retry, "c_retry": c_retry}
    settings = {k: v for k, v in given.items() if v != _S0_DEFAULTS[k]}
    if a_given:
        settings["a"] = a
    return S0Result(value, error, scale, kappa, a, path, tail_result, g_p, g_t, retried,
                    settings, c_s)
