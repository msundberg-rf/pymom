"""Spectral kernels of planar (horizontal) and of vertical electric currents (rungs 3, 7).

Conventions (spec/conventions.md Sec. 2, 4, 6, 7): time dependence e^{j omega t}, SI units;
mu_0 is not part of G^A; the factor k_rho and the 1/(2 pi) belong to S_0, not to the kernels;
mixed-potential form (58) of MM1997 (D2). Both kernels are in m.

Rung 3 (WP-03): `g_a_vv_spectral` (G~^A_vv, AA-042), `k_phi_spectral` (K~^Phi, AA-050) and
`spectral_kernels` (the pair from one V_i^h and one V_i^e, AA-050a), for one
(omega, k_rho, z, z') and any layer stack, built on `pymom.tl.v_i` (rung 2).
Procedure: spec/algorithms/spectral-kernels.md Sec. 4. Scalars only; every call recomputes the
TLGF steps 1-4. `g_a_vv_spectral` goes through `v_i`; `k_phi_spectral` and `spectral_kernels`
take both modes from one `tl._v_i_pair` call, which computes k_zn and the Gamma recursions once
where nu^e and nu^h are the same float (WP-08f A7, D130), with values equal to two `v_i` calls.
No special handling of poles, k_z -> 0 or zeros of K~^Phi (spectral-kernels.md Sec. 6).

Rung 7 (WP-13a, spec/algorithms/vertical-kernels.md): `g_a_zz_spectral` (G~^A_zz, AA-043) and
`c_phi_spectral` (C~^Phi, AA-051) at two heights; `k_phi_average` (AA-050b), `c_phi_average`
(AA-051a) and `g_a_zz_average` (AA-043a), the kernels averaged over vertical segments, the heights
of via walls. Scalars only.
"""

import math

from pymom import _segments, tl
from pymom.tl import EPS_0, MU_0, _v_i_pair, v_i

KRHO_MIN = 1.0e-150
"""Argument floor |k_rho| >= KRHO_MIN in rad/m; smaller values, including 0, raise ValueError.

Decision: D11

A guard against division by zero, not an accuracy threshold: it keeps k_rho^2 a normal
floating-point number (spectral-kernels.md Sec. 4 step 1, Sec. 5).
"""


def _check_krho(krho):
    """Step 1 of spectral-kernels.md Sec. 4: raise before anything is computed (D11)."""
    if abs(complex(krho)) < KRHO_MIN:
        raise ValueError(
            f"|k_rho| must be >= {KRHO_MIN!r} rad/m (decision D11), got k_rho = {krho!r}")


def _g_from_v(v_h, omega):
    """G~^A_vv = V_i^h / (j omega mu_0), omega mu_0 formed as in `pymom.tl.z_char` (step 3)."""
    return v_h / (1j * (omega * MU_0))


def _k_from_v(v_h, v_e, omega, krho):
    """K~^Phi = -j omega eps_0 (V_i^h - V_i^e) / k_rho^2 (step 4).

    The difference is formed first, then divided by k_rho^2 (one complex square, one
    division); omega eps_0 formed as in `pymom.tl.z_char`.
    """
    diff = v_h - v_e
    krho2 = complex(krho) ** 2
    return -1j * (omega * EPS_0) * diff / krho2


def g_a_vv_spectral(stack, omega, krho, z, zp):
    """Spectral vector-potential kernel G~^A_vv(k_rho; z|z') of horizontal currents.

    Implements: AA-042

    j omega mu_0 G~^A_vv = V_i^h   (42), MM1997 p. 513.
    Procedure: spec/algorithms/spectral-kernels.md Sec. 4 steps 1-3. One call of
    `pymom.tl.v_i("h", ...)`.

    stack : `pymom.tl.Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, on the real axis or in the first quadrant, rad/m
    z, zp : observation and source height, m (same or different layers)
    Returns G~^A_vv in m, complex.

    Raises ValueError if |k_rho| < `KRHO_MIN` (D11), before anything is computed, and for z or
    z' outside the stack (as `pymom.tl.v_i`).
    """
    _check_krho(krho)
    v_h = v_i("h", stack, omega, krho, z, zp)
    return _g_from_v(v_h, omega)


def k_phi_spectral(stack, omega, krho, z, zp):
    """Spectral scalar-potential kernel K~^Phi(k_rho; z|z') of horizontal currents.

    Implements: AA-050

    -K~^Phi / (j omega eps_0) = (V_i^h - V_i^e) / k_rho^2   (50), MM1997 p. 513.
    Procedure: spec/algorithms/spectral-kernels.md Sec. 4 steps 1, 2, 4. V_i^h and V_i^e of
    `pymom.tl` (the shared layer constants of tlgf.md Sec. 4 'Between the two modes'). Evaluated
    as printed also near k_rho = 0, where (50) is a 0/0 form; the relative rounding error there
    is about eps_mach * kappa_c (spectral-kernels.md Sec. 6.1, D11).

    stack : `pymom.tl.Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, on the real axis or in the first quadrant, rad/m
    z, zp : observation and source height, m (same or different layers)
    Returns K~^Phi in m, complex.

    Raises ValueError if |k_rho| < `KRHO_MIN` (D11), before anything is computed, and for z or
    z' outside the stack (as `pymom.tl.v_i`).
    """
    _check_krho(krho)
    v_h, v_e = _v_i_pair(stack, omega, krho, z, zp)
    return _k_from_v(v_h, v_e, omega, krho)


def spectral_kernels(stack, omega, krho, z, zp):
    """Pair (G~^A_vv, K~^Phi) from one V_i^h and one V_i^e.

    Implements: AA-050a

    Same procedure as `g_a_vv_spectral` and `k_phi_spectral` (spectral-kernels.md Sec. 4,
    "Rules", third bullet), with V_i^h computed once; returns exactly (bit for bit) the numbers
    of the two single functions for the same arguments.

    Arguments as `k_phi_spectral`. Returns (G~^A_vv, K~^Phi), both in m, complex.

    Raises ValueError if |k_rho| < `KRHO_MIN` (D11), before anything is computed, and for z or
    z' outside the stack (as `pymom.tl.v_i`).
    """
    _check_krho(krho)
    v_h, v_e = _v_i_pair(stack, omega, krho, z, zp)
    return _g_from_v(v_h, omega), _k_from_v(v_h, v_e, omega, krho)


# ---------------------------------------------------------------- rung 7: vertical currents


def _g_zz_from_i(i_v, omega, field_layer, source_layer):
    """G~^A_zz = (mu_t(z)/eps_z(z')) I_v^e/(j omega eps_0) (AA-043; eta_0^2/(j omega mu_0) =
    1/(j omega eps_0)). Serves `g_a_zz_spectral`, `g_a_zz_average`."""
    return field_layer.mu_t / source_layer.eps_z * i_v / (1j * (omega * EPS_0))


def _c_from_w(w_h, w_e, omega, krho, source_layer):
    """C~^Phi = k_0^2 mu_t(z') (W^h - W^e)/k_rho^2 (AA-051), W = V_v less the 1 V of the source
    above it, the same in both modes. Serves `c_phi_spectral`, `c_phi_average`."""
    k02 = (omega * MU_0) * (omega * EPS_0)
    return k02 * source_layer.mu_t * (w_h - w_e) / complex(krho) ** 2


def _one_material(stack):
    """True if every layer has the same eps and mu, isotropic, and no end is `metal`: C~^Phi is 0
    there (vertical-kernels.md Sec. 7.1, D175). Serves `c_phi_spectral`, `c_phi_average`."""
    first = stack.layers[0]
    return (stack.bottom != "metal" and first.eps_t == first.eps_z and first.mu_t == first.mu_z
            and all(layer == first for layer in stack.layers))


def _line_pair(stack, omega, krho):
    """The `pymom.tl._Line` of the mode h and of the mode e, k_z and s formed once where the modes
    share them (D130). Serves `c_phi_spectral`, `c_phi_average`, `k_phi_average`."""
    constants_e, constants_h = tl._mode_constants(stack, omega, krho)
    z_s = tl._bottom_z_s(stack, omega)
    return tl._line(stack, constants_h, z_s), tl._line(stack, constants_e, z_s)


def g_a_zz_spectral(stack, omega, krho, z, zp):
    """Spectral vector-potential kernel G~^A_zz(k_rho; z|z') of vertical currents.

    Implements: AA-043
    Decision: D175

    j omega mu_0 G~^A_zz = eta_0^2 (mu_t/eps_z') I_v^e   (43), MM1997 p. 513: mu_t of the layer of
    z, eps_z of the layer of z' (an interface belongs to the layer above it, D4). Procedure:
    spec/algorithms/vertical-kernels.md Sec. 4, 5.

    stack : `pymom.tl.Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, on the real axis or in the first quadrant, rad/m
    z, zp : observation and source height, m (same or different layers)
    Returns G~^A_zz in m, complex.

    Raises ValueError if |k_rho| < `KRHO_MIN` (D11), before anything is computed, and for z or
    z' outside the stack (as `pymom.tl.v_i`).
    """
    _check_krho(krho)
    m, n = stack.layer_of(z), stack.layer_of(zp)
    constants = tl._line_constants("e", stack, omega, krho)
    line = tl._line(stack, constants, tl._bottom_z_s(stack, omega))
    i_v = tl._i_v_with(line, m, float(z), n, float(zp))
    return _g_zz_from_i(i_v, omega, stack.layers[m - 1], stack.layers[n - 1])


def c_phi_spectral(stack, omega, krho, z, zp):
    """Spectral scalar-potential correction C~^Phi(k_rho; z|z') of vertical currents.

    Implements: AA-051
    Decision: D175

    -C~^Phi/(j omega eps_0) = j omega mu_0 mu_t' (V_v^h - V_v^e)/k_rho^2   (51), MM1997 p. 513,
    mu_t' of the layer of z'. Procedure: spec/algorithms/vertical-kernels.md Sec. 5, 7. The 1 V of the
    source, the same in both modes, is taken out of V_v above z' before the difference is formed, so
    C~^Phi is continuous at z = z'. Near k_rho = 0 a 0/0 form as K~^Phi (`k_phi_spectral`).

    Exactly 0 for z on a `pec` plane, and at all heights if the stack is of one isotropic material
    without a metal end (Sec. 7.1, D175). Rounding only (about 1e-16 k_0^2/|k_rho|^2) in the other
    cases of Sec. 7.1 where the modes agree.

    Arguments as `g_a_zz_spectral`. Returns C~^Phi, complex, no unit.

    Raises ValueError as `g_a_zz_spectral`.
    """
    _check_krho(krho)
    m, n = stack.layer_of(z), stack.layer_of(zp)
    z, zp = float(z), float(zp)
    if _one_material(stack) or tl._plane_at(stack, z) == "pec":
        return 0j
    w_h, w_e = (tl._w_with(line, m, z, n, zp) for line in _line_pair(stack, omega, krho))
    return _c_from_w(w_h, w_e, omega, krho, stack.layers[n - 1])


def _place(stack, name, value, weight=0):
    """The `pymom._segments.Place` of the argument `name` ("field" or "source"): a pair (z_a, z_b)
    or one height, a level. ValueError, naming it, for: not one or two finite numbers; z_a >= z_b;
    outside the stack; a segment in more than one layer; a weight other than 0 or 1, a weight 1
    for a level. A level on an interface lies in the layer above it (`Stack.layer_of`). Serves
    `k_phi_average`, `c_phi_average`, `g_a_zz_average`."""
    is_pair = isinstance(value, (tuple, list))
    try:
        z_a, z_b = (float(z) for z in (value if is_pair else (value, value)))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a pair of heights (z_a, z_b) or one height, "
                         f"got {value!r}") from None
    if not (math.isfinite(z_a) and math.isfinite(z_b)):
        raise ValueError(f"{name} = {value!r}: heights must be finite")
    if is_pair and not z_a < z_b:
        raise ValueError(f"{name} = {value!r}: a segment needs z_a < z_b")
    if weight not in (0, 1):
        raise ValueError(f"{name} = {value!r}: the weight must be 0 or 1, got {weight!r}")
    if weight == 1 and not is_pair:
        raise ValueError(f"{name} = {value!r}: the weight of a level must be 0")
    try:
        n = stack.layer_of(z_a)
        stack.layer_of(z_b)
    except ValueError as error:
        raise ValueError(f"{name} = {value!r}: {error}") from None
    if z_b > stack.heights[n]:
        raise ValueError(f"{name} = {value!r}: a segment must lie in one layer; the interface at "
                         f"{stack.heights[n]!r} cuts it")
    return _segments.Place(n, z_a, z_b)


def _places(stack, field, source, field_weight=0, source_weight=0):
    """The two `Place` after all checks (WP-13a Sec. 4a). ValueError as `_place`, and for two
    segments that overlap without being equal, or a level inside a segment. Heights are compared
    with ==. Serves `k_phi_average`, `c_phi_average`, `g_a_zz_average`."""
    one = _place(stack, "field", field, field_weight)
    two = _place(stack, "source", source, source_weight)
    if one != two and one.z_b > two.z_a and two.z_b > one.z_a:
        raise ValueError(f"field = {field!r} and source = {source!r} overlap: two segments must be "
                         "equal or lie apart (they may touch), and a level must not lie inside a "
                         "segment")
    return one, two


def _is_level_on_pec(stack, place):
    """True for a level on a `pec` plane. Serves `k_phi_average`, `c_phi_average`."""
    return place.z_a == place.z_b and tl._plane_at(stack, place.z_a) == "pec"


def k_phi_average(stack, omega, krho, field, source):
    """K~^Phi(k_rho; z|z') averaged over a field and a source segment, in closed form.

    Implements: AA-050b
    Decision: D175

    <K~^Phi> = -j omega eps_0 (<V_i^h> - <V_i^e>)/k_rho^2, <V_i> = (1/(l l')) int int V_i dz dz'.
    Procedure: spec/algorithms/vertical-kernels.md Sec. 6, 7.

    stack : `pymom.tl.Stack`
    omega : angular frequency, rad/s, > 0 (D67)
    krho  : spectral variable k_rho, complex, on the real axis or in the first quadrant, rad/m
    field, source : each a segment, a pair (z_a, z_b) with z_a < z_b inside one layer, or a level,
        one height (then the value there), in m. Two segments are equal or do not overlap, a level
        is not inside a segment; the heights are compared with == to each other and to those of the
        stack, so the caller passes the same floats.
    Returns the average in m, complex; exactly 0 if one of the two is a level on a `pec` plane.

    Raises ValueError if |k_rho| < `KRHO_MIN` (D11), before anything is computed; and, naming the
    segment, for one that is not as above, or outside the stack.
    """
    _check_krho(krho)
    field, source = _places(stack, field, source)
    if _is_level_on_pec(stack, field) or _is_level_on_pec(stack, source):
        return 0j
    v_h, v_e = (_segments.mean_v_i(line, field, source)
                for line in _line_pair(stack, omega, krho))
    return _k_from_v(v_h, v_e, omega, krho)


def c_phi_average(stack, omega, krho, field, source, source_weight=0):
    """C~^Phi(k_rho; z|z') averaged over a field and a source segment, in closed form.

    Implements: AA-051a
    Decision: D175

    <C~^Phi>_v = k_0^2 mu_t(source) (<W^h>_v - <W^e>_v)/k_rho^2, <W>_v = int_0^1 int_0^1 u'^v W du
    du', u, u' from 0 at the lower to 1 at the upper end of a segment; W is V_v less the 1 V of the
    source where the field is above it, taken out before the difference of the modes is formed.
    Procedure: spec/algorithms/vertical-kernels.md Sec. 6, 7.

    source_weight : v, 0 or 1, 0 for a level. The other arguments as `k_phi_average`.
    Returns the average, complex, no unit; exactly 0 where `c_phi_spectral` is.

    Raises ValueError as `k_phi_average`, and for a weight that is not as above.
    """
    _check_krho(krho)
    field, source = _places(stack, field, source, 0, source_weight)
    if _one_material(stack) or _is_level_on_pec(stack, field):
        return 0j
    w_h, w_e = (_segments.mean_w(line, field, source, int(source_weight))
                for line in _line_pair(stack, omega, krho))
    return _c_from_w(w_h, w_e, omega, krho, stack.layers[source.n - 1])


def g_a_zz_average(stack, omega, krho, field, source, field_weight=0, source_weight=0):
    """G~^A_zz(k_rho; z|z') averaged over a field and a source segment, in closed form.

    Implements: AA-043a
    Decision: D175

    <G~^A_zz>_{w,v} = mu_t(field)/(j omega eps_0 eps_z(source)) <I_v^e>_{w,v}, <f>_{w,v} =
    int_0^1 int_0^1 u^w u'^v f du du', u, u' from 0 at the lower to 1 at the upper end of a segment.
    Procedure: spec/algorithms/vertical-kernels.md Sec. 6, 7.

    field_weight, source_weight : w and v, each 0 or 1, 0 for a level. The other arguments as
    `k_phi_average`.
    Returns the average in m, complex.

    Raises ValueError as `k_phi_average`, and for a weight that is not as above.
    """
    _check_krho(krho)
    field, source = _places(stack, field, source, field_weight, source_weight)
    constants = tl._line_constants("e", stack, omega, krho)
    line = tl._line(stack, constants, tl._bottom_z_s(stack, omega))
    i_v = _segments.mean_i_v(line, field, source, int(field_weight), int(source_weight))
    return _g_zz_from_i(i_v, omega, stack.layers[field.n - 1], stack.layers[source.n - 1])
