"""Space-domain kernels of horizontal electric currents in a layer stack (ladder rung 5).

Rung 5, WP-05a: the lateral distance rho = |rho - rho'| (AA-036), G^A_xx = G^A_yy =
S_0{G~^A_vv} (AA-052, with AA-034 for n = 0) and K^Phi = S_0{K~^Phi} (AA-056), each by one
call of the driver `pymom.sommerfeld.s0` on the rung 3 spectral kernel of `pymom.kernels`
(spec/algorithms/sommerfeld-driver.md Sec. 4.2): zeta = |z - z'| also across layers
(spectral-kernels.md Sec. 6.2), stretched in layers whose eps or mu differ along and across
(`_distance`; D182), `retry` set (D25), one driver call per kernel, no interpolation table and no
cache (Q31).
Rung 6, WP-06a: the split K = K_s + F at z = z' (AD-145, D37; mom-assembly.md Sec. 5.4): the
static parts K_s = C_s/(2 pi rho) of both kernels (AD-146, AD-147; uniaxial layers: AD-146a,
AD-147a, WP-08t) with C_s of spectral-kernels.md Sec. 6.2, and the regular parts F = S_0{f~ -
C_s/k_rho} by one `s0` call with that C_s (sommerfeld-driver.md Sec. 4.3).
Conventions (spec/conventions.md): time dependence e^{j omega t}, SI units; mu_0 is not part
of G^A; both kernels in 1/m. Input checks: `pymom._checks` (Q148).
"""

import cmath
import math

from pymom import _checks, kernels, sommerfeld, tl
from pymom.sommerfeld import C_H, C_RETRY


def lateral_distance(x, y, xp, yp):
    """Lateral distance rho = |rho - rho'| between the observation and the source point.

    Implements: AA-036

    rho -> varrho = |rho - rho'|   (36), MM1997 p. 512 (spec/conventions.md, row "lateral
    distance"). Formed as math.hypot(x - x', y - y'), so the squares neither underflow nor
    overflow. The angle phi of (36) is not computed (n = 1, 2 deferred).

    x, y   : observation point, m
    xp, yp : source point, m
    Returns rho in m, a float >= 0.

    Raises ValueError if an argument is not a finite real number (`_checks.real`), or if
    x - x', y - y' or the distance itself overflows to inf.
    """
    x = _checks.real("x", x)
    y = _checks.real("y", y)
    xp = _checks.real("xp", xp)
    yp = _checks.real("yp", yp)
    dx = x - xp
    dy = y - yp
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError(
            f"the offset (x - xp, y - yp) = ({dx!r}, {dy!r}) overflows: x = {x!r}, y = {y!r}, "
            f"xp = {xp!r}, yp = {yp!r}")
    rho = math.hypot(dx, dy)
    if not math.isfinite(rho):
        raise ValueError(
            f"the lateral distance overflows: hypot({dx!r}, {dy!r}) = {rho!r}")
    return rho


def _check_stack(stack):
    """Raise ValueError unless `stack` is a `pymom.tl.Stack` in which the waves of both modes decay
    at large k_rho: Re sqrt(eps_t/eps_z) > 0 and Re sqrt(mu_t/mu_z) > 0 in every layer (WP-08t
    Sec. 4; always so in an isotropic one).

    Serves `g_a_xx` and `k_phi` (through `_space_kernel`), `static_part_a`, `static_part_phi`,
    `regular_g_a_xx` and `regular_k_phi`; and `pymom.tables.kernel_table` (the stack checks
    "as in greens", WP-06b Sec. 4.2).
    """
    if not isinstance(stack, tl.Stack):
        raise ValueError(f"stack must be a pymom.tl.Stack, got {stack!r}")
    for n, layer in enumerate(stack.layers, start=1):
        if not _stretch(layer) > 0.0:
            raise ValueError(
                f"layer {n} (eps_t = {layer.eps_t!r}, eps_z = {layer.eps_z!r}, mu_t = "
                f"{layer.mu_t!r}, mu_z = {layer.mu_z!r}): Re sqrt(eps_t/eps_z) or "
                "Re sqrt(mu_t/mu_z) is not > 0, so nothing decays there "
                "(sommerfeld-driver.md Sec. 4.2; D182)")


def _static_medium(t, z):
    """sqrt(t) sqrt(z), each root with Re >= 0, the value by which a uniaxial layer enters the
    constants C_s in place of eps_r (t, z = eps_t, eps_z) or mu_r (mu_t, mu_z); t itself if t == z
    (spectral-kernels.md Sec. 6.2; docs/derivations/uniaxial-layers.md Sec. 2).

    Decision: D182

    Serves `static_part_a`, `static_part_phi`, `regular_g_a_xx`, `regular_k_phi` (through
    `_static_constant`).
    """
    if t == z:
        return t
    return cmath.sqrt(t) * cmath.sqrt(z)


def _stretch(layer):
    """The factor of a layer in `_distance`: min(Re sqrt(eps_t/eps_z), Re sqrt(mu_t/mu_z)), the
    decay at large k_rho of the slower of the two modes; exactly 1.0 for an isotropic layer
    (sommerfeld-driver.md Sec. 4.2; docs/derivations/uniaxial-layers.md Sec. 3).

    Decision: D182

    Serves the functions of `_check_stack` and of `_distance`.
    """
    if layer.eps_t == layer.eps_z and layer.mu_t == layer.mu_z:
        return 1.0
    return min(cmath.sqrt(layer.eps_t / layer.eps_z).real,
               cmath.sqrt(layer.mu_t / layer.mu_z).real)


def _distance(stack, z, zp):
    """The stretched distance between two heights of the stack, m: the sum over the layers between
    them of (thickness between them) * `_stretch`, and |z - z'| itself, bit for bit, if every
    stretch is 1.0 (sommerfeld-driver.md Sec. 4.2).

    Decision: D182

    Serves `g_a_xx`, `k_phi` (zeta), `pymom.tables.kernel_table`,
    `pymom.ports.voltage_kernel_table`, `pymom.segment_tables.segment_table` (zeta and the scale of
    the start pieces) and the distance of a level to the next interface (`pymom.mom.z_matrix`,
    `cell_pair_integral`, `pymom.ports.port_impedance`, `b_filament`).
    """
    factors = [_stretch(layer) for layer in stack.layers]
    if all(factor == 1.0 for factor in factors):
        return abs(z - zp)
    low, high = min(z, zp), max(z, zp)
    total = 0.0
    for factor, bottom, top in zip(factors, stack.heights[:-1], stack.heights[1:]):
        thickness = min(high, top) - max(low, bottom)
        if thickness > 0.0:
            total += thickness * factor
    return total


def _index(layers):
    """The index of the wavelength rules: the largest of Re sqrt(eps_t mu_t), Re sqrt(eps_z mu_t),
    Re sqrt(eps_t mu_z) over the layers (mom-assembly.md Sec. 5.4 "Index";
    docs/derivations/uniaxial-layers.md Sec. 4); max Re sqrt(eps mu) for isotropic ones.

    Decision: D182

    layers : a `pymom.tl.Stack` (all its layers) or a sequence of `pymom.tl.Layer`
    Serves `pymom.tables.kernel_table`, `pymom.ports.voltage_kernel_table`,
    `pymom.segment_tables.segment_table`, `pymom.vias.via_matrix` (`tables._wavelength`),
    `pymom.mom.z_matrix`, `pymom.refine.refine_circuit` (`mom._guided_wavelength`) and
    `pymom.deembed.feed_length`, `feed_kind`, `scale_frequency`, `calibrate`, `deembed`.
    """
    if isinstance(layers, tl.Stack):
        layers = layers.layers
    return max(cmath.sqrt(product).real for layer in layers
               for product in (layer.eps_t * layer.mu_t, layer.eps_z * layer.mu_t,
                               layer.eps_t * layer.mu_z))


def _space_kernel(spectral, stack, omega, rho, z, zp, a, c_h, c_retry, path_options,
                  tail_options):
    """Shared body of `g_a_xx` and `k_phi`: the entry checks of WP-05a Sec. 4a and a finite
    zeta, then one `s0` call on f(k_rho) = spectral(stack, omega, k_rho, z, z') with
    zeta = `_distance` and retry set (sommerfeld-driver.md Sec. 4.2).

    Serves `pymom.greens.g_a_xx` (spectral = `kernels.g_a_vv_spectral`) and
    `pymom.greens.k_phi` (spectral = `kernels.k_phi_spectral`). The closure passes the
    checked floats omega, z, z' to the kernel, never the caller's raw values.
    """
    _check_stack(stack)
    omega = _checks.positive("omega", omega)
    z = _checks.real("z", z)
    zp = _checks.real("zp", zp)
    stack.layer_of(z)
    stack.layer_of(zp)
    zeta = _distance(stack, z, zp)
    if not math.isfinite(zeta):
        raise ValueError(
            f"zeta = |z - zp| overflows: z = {z!r}, zp = {zp!r} (heights too far apart)")

    def f(krho):
        return spectral(stack, omega, krho, z, zp)

    return sommerfeld.s0(f, stack, omega, rho, zeta, a=a, c_h=c_h, retry=True,
                         c_retry=c_retry, path_options=path_options,
                         tail_options=tail_options)


def g_a_xx(stack, omega, rho, z, zp, *, a=None, c_h=C_H, c_retry=C_RETRY, path_options=None,
           tail_options=None):
    """Space-domain vector-potential kernel G^A_xx = G^A_yy(rho; z|z') of horizontal currents.

    Implements: AA-052
    Decision: D25, D26, D182

    G^A_xx = G^A_yy = S_0{G~^A_vv(k_rho; z|z')}   (52), MM1997 p. 513, with (34) for n = 0
    and rho from (36) (`lateral_distance`). Procedure: spec/algorithms/sommerfeld-driver.md
    Sec. 4.2: one call of `pymom.sommerfeld.s0` on f = `pymom.kernels.g_a_vv_spectral`,
    zeta = |z - z'| (also across layers; in uniaxial ones the stretched distance `_distance`),
    `retry` set (D25; s0's default is false, so `settings` always holds retry: True, D50). No
    interpolation table, no cache (Q31).

    stack : `pymom.tl.Stack`, isotropic or uniaxial layers
    omega : angular frequency, rad/s, > 0
    rho   : lateral distance, m, >= 0; rho = 0 only for z != z' (D26)
    z, zp : observation and source height, m (same or different layers)
    a, c_h, c_retry, path_options, tail_options : passed to `s0` unchanged (its accuracy
            settings; defaults those of `s0`)
    Returns the `S0Result` of `s0` unchanged (value G^A_xx in 1/m, error E_S, scale N, kappa,
    a, path, tail, g_p, g_t, retried, settings).

    Raises ValueError, before the kernel is called, for: stack not a `pymom.tl.Stack`; a
    layer in which nothing decays (Re sqrt(eps_t/eps_z) or Re sqrt(mu_t/mu_z) not > 0); omega
    not a finite real number > 0; z or z' not a finite real number, or beyond a plane; zeta
    overflowing to inf; an open half-space with loss whose eps_t/eps_z or mu_t/mu_z is complex
    (the path); and
    every argument error of `s0` (rho, a, c_h, c_retry, the options, rho = 0 with z = z').
    After the kernel was called: the errors of `s0`, passed on unchanged
    (`TailResidualError` when the retry is not allowed or itself fails).
    """
    return _space_kernel(kernels.g_a_vv_spectral, stack, omega, rho, z, zp, a, c_h, c_retry,
                         path_options, tail_options)


def k_phi(stack, omega, rho, z, zp, *, a=None, c_h=C_H, c_retry=C_RETRY, path_options=None,
          tail_options=None):
    """Space-domain scalar-potential kernel K^Phi(rho; z|z') of horizontal currents.

    Implements: AA-056
    Decision: D25, D26, D182

    K^Phi = S_0{K~^Phi(k_rho; z|z')}   (56), MM1997 p. 513, rho from (36)
    (`lateral_distance`). Procedure: spec/algorithms/sommerfeld-driver.md Sec. 4.2: one call
    of `pymom.sommerfeld.s0` on f = `pymom.kernels.k_phi_spectral`, zeta = |z - z'| (also
    across layers; stretched as in `g_a_xx`), `retry` set (D25; `settings` always holds retry: True,
    D50). Shares no nodes and no stopping decisions with `g_a_xx`. No interpolation table, no cache
    (Q31).

    Arguments, return value (K^Phi in 1/m) and errors as `g_a_xx`.
    """
    return _space_kernel(kernels.k_phi_spectral, stack, omega, rho, z, zp, a, c_h, c_retry,
                         path_options, tail_options)


# ---------------------------------------------------------------------------------------------
# Rung 6, WP-06a: static and regular parts at z = z' (AD-145, AD-146, AD-147)


def _static_constant(kind, stack, z):
    """C_s of the large-k_rho limit C_s/k_rho at z = z' (spectral-kernels.md Sec. 6.2, the
    rows "inside one layer" and "on the interface"; [D]), one table for both kernels.

    Serves `static_part_a`, `static_part_phi`, `regular_g_a_xx` and `regular_k_phi`, so that
    K_s and F are formed from the same number (D46). kind "a": C of G~^A_vv, kind "phi": C of
    K~^Phi; m = sqrt(mu_t) sqrt(mu_z) and e = sqrt(eps_t) sqrt(eps_z) of a layer
    (`_static_medium`, D182), mu_r and eps_r of an isotropic one (complex for lossy layers).

    - z equal (==) to z_bottom of a `pec` bottom or z_top of a `pec` top: 0 (the kernel is
      identically 0 on the plane, driver Sec. 4.3);
    - z on a metal bottom: refused, ValueError naming the plane: the constants below do not hold
      there (tlgf.md Sec. 6);
    - z equal (==) to an interface height between layers a (below) and b (above):
      m_a m_b/(m_a + m_b) and 1/(e_a + e_b);
    - otherwise inside layer n = `stack.layer_of(z)`: m/2 and 1/(2 e).

    The caller has checked stack (`_check_stack`) and z (a float in the stack).
    """
    heights = stack.heights
    plane = tl._plane_at(stack, z)
    if plane == "pec":
        return 0j
    if plane == "metal":
        raise ValueError(f"z = {z!r} lies on the bottom metal plane: no static part there")
    n = stack.layer_of(z)
    if n >= 2 and z == heights[n - 1]:  # on the interface z_n between layers n - 1 and n
        below = stack.layers[n - 2]
        above = stack.layers[n - 1]
        if kind == "a":
            m_a = _static_medium(below.mu_t, below.mu_z)
            m_b = _static_medium(above.mu_t, above.mu_z)
            return m_a * m_b / (m_a + m_b)
        return 1 / (_static_medium(below.eps_t, below.eps_z)
                    + _static_medium(above.eps_t, above.eps_z))
    inside = stack.layers[n - 1]
    if kind == "a":
        return _static_medium(inside.mu_t, inside.mu_z) / 2
    return 1 / (2 * _static_medium(inside.eps_t, inside.eps_z))


def _static_part(kind, stack, rho, z):
    """K_s = C_s/(2 pi rho) with C_s of `_static_constant`, after the checks.

    Serves `static_part_a` (kind "a") and `static_part_phi` (kind "phi").
    """
    _check_stack(stack)
    rho = _checks.positive("rho", rho)
    z = _checks.real("z", z)
    stack.layer_of(z)
    c_s = _static_constant(kind, stack, z)
    return c_s / (2.0 * math.pi * rho)


def static_part_a(stack, rho, z):
    """Static part G^A_xx,s = C_s/(2 pi rho) of the vector-potential kernel at z = z'.

    Implements: AD-146, AD-146a
    Decision: D37, D182

    G_s = mu/(4 pi |r - r'|)   (146), M1989 p. 190, in the project form of mom-assembly.md
    Sec. 5.4 (mu_0 not part of G^A): C_s/(2 pi rho) with C_s the large-k_rho constant of
    G~^A_vv (spectral-kernels.md Sec. 6.2): mu_r/2 inside a layer, mu_a mu_b/(mu_a + mu_b) on
    the interface of layers a, b (relative values); 0 on a `pec` plane (`_static_constant`).
    Uniaxial layers (AD-146a): sqrt(mu_t) sqrt(mu_z) in place of mu_r. The sign is wrong if both
    values of a layer have negative real parts and only one of them has loss; no such layer gets
    into a table or a matrix, the integrals refuse it.

    stack : `pymom.tl.Stack`, isotropic or uniaxial layers
    rho   : lateral distance, m, > 0
    z     : height of source and observation point, m
    Returns G^A_xx,s in 1/m, complex.

    Raises ValueError for: stack not a `pymom.tl.Stack`; a layer in which nothing decays (as
    `g_a_xx`); rho not a finite real number > 0; z not a finite real number, beyond a `pec` plane,
    or on or beyond a metal one (tlgf.md Sec. 6).
    """
    return _static_part("a", stack, rho, z)


def static_part_phi(stack, rho, z):
    """Static part K^Phi_s = C_s/(2 pi rho) of the scalar-potential kernel at z = z'.

    Implements: AD-147, AD-147a
    Decision: D37, D182

    G_s = 1/(2 pi eps_0 (eps_r + 1) |r - r'|)   (147), M1989 p. 190, in the project form of
    mom-assembly.md Sec. 5.4 (K^Phi_s = eps_0 G_s): C_s/(2 pi rho) with C_s the large-k_rho
    constant of K~^Phi (spectral-kernels.md Sec. 6.2): 1/(2 eps_r) inside a layer,
    1/(eps_a + eps_b) on the interface of layers a, b (complex for lossy layers); 0 on a
    `pec` plane (`_static_constant`). Uniaxial layers (AD-147a): sqrt(eps_t) sqrt(eps_z) in place
    of eps_r; the sign as in `static_part_a`.

    Arguments, errors as `static_part_a`. Returns K^Phi_s in 1/m, complex.
    """
    return _static_part("phi", stack, rho, z)


def _regular_part(kind, spectral, stack, omega, rho, z, a, c_h, path_options, tail_options):
    """Shared body of `regular_g_a_xx` and `regular_k_phi`: the checks of `g_a_xx` in the
    same order (stack, omega, z), then one `s0` call on f(k_rho) =
    spectral(stack, omega, k_rho, z, z) with zeta = 0, C_s of `_static_constant` and `retry`
    not set (sommerfeld-driver.md Sec. 4.3). No zeta is computed.

    Serves `regular_g_a_xx` (kind "a", `kernels.g_a_vv_spectral`) and `regular_k_phi`
    (kind "phi", `kernels.k_phi_spectral`).
    """
    _check_stack(stack)
    omega = _checks.positive("omega", omega)
    z = _checks.real("z", z)
    stack.layer_of(z)
    c_s = _static_constant(kind, stack, z)

    def f(krho):
        return spectral(stack, omega, krho, z, z)

    return sommerfeld.s0(f, stack, omega, rho, 0.0, a=a, c_h=c_h, path_options=path_options,
                         tail_options=tail_options, c_s=c_s)


def regular_g_a_xx(stack, omega, rho, z, *, a=None, c_h=C_H, path_options=None,
                   tail_options=None):
    """Regular part F = G^A_xx - G^A_xx,s of the vector-potential kernel at z = z'.

    Implements: AD-145
    Decision: D37, D46, D47, D48, D49, D51

    G = G_s + (G - G_s)   (145), M1989 p. 190, applied to G^A_xx (AA-052) at z = z' = z
    (mom-assembly.md Sec. 5.4): F = S_0{G~^A_vv - C_s/k_rho}, finite at rho = 0
    (sommerfeld-driver.md Sec. 4.3). One call of `pymom.sommerfeld.s0` on
    f = `pymom.kernels.g_a_vv_spectral`, zeta = 0, C_s of `static_part_a`
    (`_static_constant`), `retry` not set. For rho > 0, G^A_xx = C_s/(2 pi rho) + F with the
    C_s returned in the result.

    stack : `pymom.tl.Stack`, isotropic or uniaxial layers
    omega : angular frequency, rad/s, > 0
    rho   : lateral distance, m, >= 0 (rho = 0 admitted: F(0))
    z     : height of source and observation point, m
    a, c_h, path_options, tail_options : passed to `s0` unchanged (its accuracy settings;
            tail_options may hold c_r, tau_s, j_max of the algebraic mode)
    Returns the `S0Result` of `s0` (value F in 1/m, error E_S, scale N, kappa, ..., and
    `c_s`, the C_s used, so that the caller forms K_s from the same number).

    Raises ValueError, before the kernel is called, for: stack not a `pymom.tl.Stack`; a
    layer in which nothing decays (as `g_a_xx`); omega not a finite real number > 0; z not a
    finite real number, or beyond a `pec` plane, or on or beyond a metal one (tlgf.md Sec. 6); and
    every argument error of `s0`. After the kernel was called: the errors of `s0`, passed on
    unchanged (e.g. the j_max error of the algebraic mode).
    """
    return _regular_part("a", kernels.g_a_vv_spectral, stack, omega, rho, z, a, c_h,
                         path_options, tail_options)


def regular_k_phi(stack, omega, rho, z, *, a=None, c_h=C_H, path_options=None,
                  tail_options=None):
    """Regular part F = K^Phi - K^Phi_s of the scalar-potential kernel at z = z'.

    Implements: AD-145
    Decision: D37, D46, D47, D48, D49, D51

    G = G_s + (G - G_s)   (145), M1989 p. 190, applied to K^Phi (AA-056) at z = z' = z:
    F = S_0{K~^Phi - C_s/k_rho} by one `s0` call on f = `pymom.kernels.k_phi_spectral`,
    zeta = 0, C_s of `static_part_phi`, `retry` not set (sommerfeld-driver.md Sec. 4.3).
    Shares no nodes with `regular_g_a_xx`.

    Arguments, return value (F of K^Phi in 1/m) and errors as `regular_g_a_xx`.
    """
    return _regular_part("phi", kernels.k_phi_spectral, stack, omega, rho, z, a, c_h,
                         path_options, tail_options)


# ---------------------------------------------------------------------------------------------
# WP-08c-1: both kernels of a level pair at one rho from one TLGF evaluation per node
# (sommerfeld-driver.md Sec. 4.2 "Values at coinciding nodes"; D119)


def _pair_integrands(stack, omega, z, zp, path_cache=None):
    """The two spectral integrands (f_k, f_g) of one level pair, sharing the TLGF evaluation
    at coinciding nodes (sommerfeld-driver.md Sec. 4.2, "Values at coinciding nodes"; D119),
    and the path values kept across rho by the caller's table (mom-assembly.md Sec. 5.5
    "Path values across rho"; D121). Returns (f_k, f_g, new).

    Serves `_regular_pair` and `_space_pair`. f_k(k_rho) returns K~^Phi from the pair helper
    `pymom.kernels.spectral_kernels` (AA-050a, bit for bit the single functions) and keeps
    its G~^A_vv, keyed by the node's type and float; f_g(k_rho) returns the kept value at a
    node f_k has seen and `pymom.kernels.g_a_vv_spectral` alone otherwise. The key holds the
    type, so a real tail node and a complex path node never share an entry; a nan node never
    matches and is evaluated alone. The caller passes checked floats omega, z, z'. No check
    per node (Q148).

    path_cache: None, or a dict complex k_rho -> (G~^A_vv, K~^Phi) owned by the caller's
    table. At a complex (path) node that is a key of `path_cache`, f_k returns its K~^Phi and
    f_g (when f_k has not kept the node in this call) its G~^A_vv, without evaluating the
    kernel. `new` is a dict complex k_rho -> (G~^A_vv, K~^Phi) of the path nodes f_k
    evaluated in this pair call; f_g adds nothing to it. The key is the node itself (exact
    equality); real (tail) nodes never read or enter the cache. With `path_cache` None no key
    is found and `new` is not used.
    """
    kept = {}
    new = {}
    cache = {} if path_cache is None else path_cache

    def f_k(krho):
        if type(krho) is complex and krho in cache:
            return cache[krho][1]
        g, k = kernels.spectral_kernels(stack, omega, krho, z, zp)
        kept[(type(krho), krho)] = g
        if type(krho) is complex:
            new[krho] = (g, k)
        return k

    def f_g(krho):
        g = kept.get((type(krho), krho))
        if g is None:
            if type(krho) is complex and krho in cache:
                return cache[krho][0]
            return kernels.g_a_vv_spectral(stack, omega, krho, z, zp)
        return g

    return f_k, f_g, new


def _regular_pair(stack, omega, rho, z, a=None, c_h=C_H, path_options=None,
                  tail_options=None, path_cache=None):
    """(res_g, res_k): the driver results of `regular_g_a_xx` and `regular_k_phi` at one rho
    (z = z'), the K^Phi call first, the G^A_xx call from the kept G~^A_vv values
    (sommerfeld-driver.md Sec. 4.2 "Values at coinciding nodes", Sec. 4.3; D119). Each result
    is equal (==) to its single call.

    Serves `pymom.tables._kernel_table` for z_m = z_n (through `tables._kernel_tables`, i.e.
    `pymom.mom.mesh_kernels`). The checks of `_regular_part` in the same order; each call
    uses its own C_s (`_static_constant`). An error of the K^Phi call is passed on; a
    ValueError of the G^A_xx call is held back (res_g None).

    path_cache (private keyword; mom-assembly.md Sec. 5.5 "Path values across rho"; D121):
    None, or the dict of path values of the caller's K^Phi table (`_pair_integrands`). The
    path nodes f_k evaluated at this rho enter it after both driver calls (whether the
    G^A_xx call gave a result or a held-back ValueError), and only when the K^Phi call's path
    used h = k0; nothing enters when the K^Phi call or the G^A_xx call raises an error that
    is passed on. The values of the pair equal (==) the single calls with or without
    `path_cache` (D121 (i)).
    """
    _check_stack(stack)
    omega = _checks.positive("omega", omega)
    z = _checks.real("z", z)
    stack.layer_of(z)
    c_s_phi = _static_constant("phi", stack, z)
    c_s_a = _static_constant("a", stack, z)
    f_k, f_g, new = _pair_integrands(stack, omega, z, z, path_cache)
    res_k = sommerfeld.s0(f_k, stack, omega, rho, 0.0, a=a, c_h=c_h, path_options=path_options,
                          tail_options=tail_options, c_s=c_s_phi)
    try:
        res_g = sommerfeld.s0(f_g, stack, omega, rho, 0.0, a=a, c_h=c_h,
                              path_options=path_options, tail_options=tail_options, c_s=c_s_a)
    except ValueError:
        # mom-assembly.md Sec. 5.5 "Sharing": the G^A_xx table may never ask for this rho; if
        # it does, its own driver call meets the same error.
        res_g = None
    if path_cache is not None and res_k.path.h == sommerfeld._scales(stack, omega)[0]:
        # mom-assembly.md Sec. 5.5 "Path values across rho": only nodes of a path with h = k0.
        path_cache.update(new)
    return res_g, res_k


def _space_pair(stack, omega, rho, z, zp, a=None, c_h=C_H, c_retry=C_RETRY, path_options=None,
                tail_options=None, path_cache=None):
    """(res_g, res_k): the driver results of `g_a_xx` and `k_phi` at one rho, the K^Phi call
    first, the G^A_xx call from the kept G~^A_vv values (sommerfeld-driver.md Sec. 4.2
    "Values at coinciding nodes"; D119). Each result is equal (==) to its single call (same
    zeta and retry for both).

    Serves `pymom.tables._kernel_table` for z_m != z_n (through `tables._kernel_tables`, i.e.
    `pymom.mom.mesh_kernels`). The checks of `_space_kernel` in the same order and with the
    same messages. An error of the K^Phi call is passed on; a ValueError of the G^A_xx call
    (`TailResidualError` included) is held back (res_g None); any other exception is passed
    on.

    path_cache (private keyword; mom-assembly.md Sec. 5.5 "Path values across rho"; D121):
    None, or the dict of path values of the caller's K^Phi table (`_pair_integrands`). The
    path nodes f_k evaluated at this rho enter it after both driver calls (whether the
    G^A_xx call gave a result or a held-back ValueError), and only when the K^Phi call's path
    used h = k0; nothing enters when the K^Phi call or the G^A_xx call raises an error that
    is passed on. The values of the pair equal (==) the single calls with or without
    `path_cache` (D121 (i)).
    """
    # The checks of `_space_kernel`, same order and messages; written in other words so that
    # the mutant anchors of tests/mutations/greens.yaml stay unique to `_space_kernel`.
    _check_stack(stack)
    omega = _checks.positive("omega", omega)
    z, zp = _checks.real("z", z), _checks.real("zp", zp)
    for height in (z, zp):
        stack.layer_of(height)
    zeta = _distance(stack, z, zp)  # as in `_space_kernel`
    if not math.isfinite(zeta):
        raise ValueError(
            f"zeta = |z - zp| overflows: z = {z!r}, zp = {zp!r} (heights too far apart)")
    f_k, f_g, new = _pair_integrands(stack, omega, z, zp, path_cache)
    res_k = sommerfeld.s0(f_k, stack, omega, rho, zeta, retry=True, c_retry=c_retry, a=a,
                          c_h=c_h, path_options=path_options, tail_options=tail_options)
    try:
        res_g = sommerfeld.s0(f_g, stack, omega, rho, zeta, retry=True, c_retry=c_retry, a=a,
                              c_h=c_h, path_options=path_options, tail_options=tail_options)
    except ValueError:
        # mom-assembly.md Sec. 5.5 "Sharing": the G^A_xx table may never ask for this rho; if
        # it does, its own driver call meets the same error.
        res_g = None
    if path_cache is not None and res_k.path.h == sommerfeld._scales(stack, omega)[0]:
        # mom-assembly.md Sec. 5.5 "Path values across rho": only nodes of a path with h = k0.
        path_cache.update(new)
    return res_g, res_k
