"""Test-side references of the same-level port difference (WP-07a2 Sec. 6; AA-028a oracle (ii)).

Not in pymom (Q219). Two spectral oracles of D~ = P~^Phi(k_rho; z_g, z_p | z_p) -
K~^Phi(k_rho; z_p | z_p):

- `form_b`: port-excitation.md Sec. 4.2a.2 ("Result", form B), the cancellation-free form.
  Pieces cut as `ports._voltage_kernel` does; V_i^e at the cut points and V_i^h at z_p by
  `tl.v_i`, k_z^e by `tl.layer_constants`. Independent of the P~ and K~ assembly
  (`ports._voltage_kernel`, `kernels.k_phi_spectral`), **not independent of the TLGF**: it
  shares `tl` with the code under test.
- `mp_difference`: P~^Phi (port-excitation.md Sec. 4.2, first bold line) minus K~^Phi (AA-050)
  in mpmath at 30 + 2 log10(1 + |k_rho|/k_0) digits; V_i^p(z|z_p) by transfer matrices of the
  AA-022 line equations, layer by layer, k_z by AA-017 (Im k_z <= 0), Z by AA-018.
  Independent of `tl`'s Gamma recursion and of form B.

k_0 = omega sqrt(`tl.MU_0` `tl.EPS_0`) in both.
"""

import math

import mpmath

from pymom import tl

MP_BASE = 30
"""mpmath digits of `mp_difference` at small k_rho; 2 log10(1 + |k_rho|/k_0) are added
(WP-07a2 Sec. 6)."""


def cut_points(stack, z_g, z_p):
    """The cut points t_0 = z_g < t_1 < ... < t_N = z_p (the interfaces strictly inside the
    span), as `ports._voltage_kernel` cuts with z' = z_p."""
    cuts = {z_g, z_p}
    for h in stack.heights[1:-1]:
        if z_g < h < z_p:
            cuts.add(h)
    return sorted(cuts)


def form_b(stack, omega, krho, z_g, z_p):
    """D~ by form B (port-excitation.md Sec. 4.2a.2, "Result"):
    j omega eps_0 { [V^h - c_N V^e]/k_rho^2 + nu_1 V_0/k_z,1^2
    + sum_{n=1}^{N-1} (nu_{n+1} k_t,n^2 - nu_n k_t,n+1^2) V_n/(k_z,n^2 k_z,n+1^2) },
    c_N = k_t,N^2/k_z,N^2; piece n in the layer of its lower end (D4)."""
    k0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    cuts = cut_points(stack, z_g, z_p)
    kz_list = tl.layer_constants("e", stack, omega, krho)[0]
    nu, kt2, kz2 = [], [], []
    for bottom in cuts[:-1]:
        n = stack.layer_of(bottom)
        lay = stack.layers[n - 1]
        nu.append(lay.eps_t / lay.eps_z)
        kt2.append(k0**2 * lay.mu_t * lay.eps_t)
        kz2.append(kz_list[n - 1] ** 2)
    volts = [tl.v_i("e", stack, omega, krho, z, z_p) for z in cuts]
    v_h = tl.v_i("h", stack, omega, krho, z_p, z_p)
    v_e = volts[-1]
    krho2 = complex(krho) ** 2
    total = (v_h - kt2[-1] / kz2[-1] * v_e) / krho2
    total += nu[0] * volts[0] / kz2[0]
    for i in range(len(cuts) - 2):  # interior cut points t_1 ... t_{N-1}
        coef = nu[i + 1] * kt2[i] - nu[i] * kt2[i + 1]
        total += coef * volts[i + 1] / (kz2[i] * kz2[i + 1])
    return 1j * (omega * tl.EPS_0) * total


def _mp_layer(stack, n, k0sq, krho2, mode):
    """(k_z, Z, nu) of layer n in mpmath: AA-017 with Im k_z <= 0, AA-018."""
    lay = stack.layers[n - 1]
    eps_t, eps_z = mpmath.mpc(lay.eps_t), mpmath.mpc(lay.eps_z)
    mu_t, mu_z = mpmath.mpc(lay.mu_t), mpmath.mpc(lay.mu_z)
    nu = eps_t / eps_z if mode == "e" else mu_t / mu_z
    kz = mpmath.sqrt(k0sq * mu_t * eps_t - nu * krho2)
    if mpmath.im(kz) > 0:
        kz = -kz
    return kz, eps_t, mu_t, nu


def _mp_z(mode, kz, omega, eps_t, mu_t):
    """AA-018 in mpmath."""
    if mode == "e":
        return kz / (omega * mpmath.mpf(tl.EPS_0) * eps_t)
    return omega * mpmath.mpf(tl.MU_0) * mu_t / kz


def _mp_march(stack, omega, k0sq, krho2, mode, z_from, z_to, state):
    """(V, I) carried from z_from to z_to through the layers by the solution of the AA-022
    line equations dV/dz = -j k_z Z I, dI/dz = -j k_z Y V in each layer:
    V(z + d) = V cos(k_z d) - j Z I sin(k_z d), I(z + d) = -j V sin(k_z d)/Z + I cos(k_z d)."""
    v, i = state
    heights = stack.heights[1:-1]
    step = 1 if z_to > z_from else -1
    bounds = sorted({z_from, z_to} | {h for h in heights
                                       if min(z_from, z_to) < h < max(z_from, z_to)})
    if step < 0:
        bounds = bounds[::-1]
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = stack.layer_of(min(a, b))
        kz, eps_t, mu_t, _ = _mp_layer(stack, n, k0sq, krho2, mode)
        zc = _mp_z(mode, kz, omega, eps_t, mu_t)
        d = mpmath.mpf(b) - mpmath.mpf(a)
        c, s = mpmath.cos(kz * d), mpmath.sin(kz * d)
        v, i = v * c - 1j * zc * i * s, -1j * v * s / zc + i * c
    return v, i


def _mp_voltages(stack, omega, k0sq, krho2, mode, z_p, points):
    """V_i^p(z|z_p) at the heights `points` (all <= z_p) and at z_p, by transfer matrices:
    from the bottom up to z_p (pec: V = 0, I = 1; half-space: the outgoing wave, I = -V/Z),
    from the top down to z_p (pec: V = 0, I = 1; half-space: I = V/Z); at z_p V continuous and
    I jumps by 1 A, so V(z_p) = 1/(I_a/V_a - I_b/V_b)."""
    n_bot = 1
    n_top = stack.n_layers
    if stack.bottom == "pec":
        z0, below = stack.heights[0], (mpmath.mpc(0), mpmath.mpc(1))
    else:
        z0 = stack.heights[1] if stack.n_layers > 1 else z_p
        z0 = min(z0, min(points), z_p)
        kz, eps_t, mu_t, _ = _mp_layer(stack, n_bot, k0sq, krho2, mode)
        zc = _mp_z(mode, kz, omega, eps_t, mu_t)
        below = (mpmath.mpc(1), -1 / zc)
    if stack.top == "pec":
        z1, above = stack.heights[-1], (mpmath.mpc(0), mpmath.mpc(1))
    else:
        z1 = stack.heights[-2] if stack.n_layers > 1 else z_p
        z1 = max(z1, z_p)
        kz, eps_t, mu_t, _ = _mp_layer(stack, n_top, k0sq, krho2, mode)
        zc = _mp_z(mode, kz, omega, eps_t, mu_t)
        above = (mpmath.mpc(1), 1 / zc)
    states = {}
    z_prev, state = z0, below
    for z in sorted(set(points)):
        state = _mp_march(stack, omega, k0sq, krho2, mode, z_prev, z, state)
        states[z] = state
        z_prev = z
    v_b, i_b = _mp_march(stack, omega, k0sq, krho2, mode, z_prev, z_p, state)
    v_a, i_a = _mp_march(stack, omega, k0sq, krho2, mode, z1, z_p, above)
    v_p = 1 / (i_a / v_a - i_b / v_b)
    out = {z: v_p * st[0] / v_b for z, st in states.items()}
    out[z_p] = v_p
    return out


def mp_difference(stack, omega, krho, z_g, z_p):
    """D~ = P~^Phi - K~^Phi in mpmath (module docstring), returned as a Python complex.

    Valid for a `pec` bottom only: the h-mode branch calls `_mp_voltages` with no points, and
    on a half-space bottom its `min(points)` is taken of that empty list (a ValueError, not a
    value). No stack of the tests has a half-space bottom (WP-07b Sec. 4b item 2).
    """
    k0 = omega * math.sqrt(tl.MU_0 * tl.EPS_0)
    digits = MP_BASE + 2.0 * math.log10(1.0 + abs(krho) / k0)
    with mpmath.workdps(int(math.ceil(digits))):
        om = mpmath.mpf(omega)
        k0sq = om**2 * mpmath.mpf(tl.MU_0) * mpmath.mpf(tl.EPS_0)
        kr = mpmath.mpc(krho)
        krho2 = kr**2
        cuts = cut_points(stack, z_g, z_p)
        v_e = _mp_voltages(stack, om, k0sq, krho2, "e", z_p, cuts[:-1])
        v_h = _mp_voltages(stack, om, k0sq, krho2, "h", z_p, [])[z_p]
        jwe = 1j * om * mpmath.mpf(tl.EPS_0)
        p_sum = mpmath.mpc(0)
        for bottom, top in zip(cuts[:-1], cuts[1:]):
            n = stack.layer_of(bottom)
            kz, _, _, nu = _mp_layer(stack, n, k0sq, krho2, "e")
            p_sum += nu * (v_e[top] - v_e[bottom]) / kz**2
        p_tilde = -jwe * p_sum
        k_tilde = -jwe * (v_h - v_e[z_p]) / krho2
        return complex(p_tilde - k_tilde)
