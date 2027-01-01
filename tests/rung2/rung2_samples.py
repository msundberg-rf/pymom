"""Shared sample set of the rung 2 tests: media, stacks, k_rho samples, helpers.

Moved unchanged from tests/rung2/test_tl_stack.py (WP-02a Sec. 6) so that the V_i tests of
WP-02b (tests/rung2/test_tl_vi.py) use the same stacks and samples (WP-02b Sec. 8).
Not a test module (no test_ prefix).
"""

import cmath
import math

import mpmath

from pymom import tl

F = 1.0e9
OMEGA = 2.0 * math.pi * F
K0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)

MODES = ("e", "h")

# Media of WP-01 Sec. 6: (eps_t, eps_z, mu_t, mu_z), relative.
MEDIA = {
    "vacuum": tl.Layer(1.0, 1.0, 1.0, 1.0),
    "eps4.34": tl.Layer(4.34, 4.34, 1.0, 1.0),
    "eps4.34_lossy": tl.Layer(4.34 * (1 - 0.02j), 4.34 * (1 - 0.02j), 1.0, 1.0),
    "eps10.2": tl.Layer(10.2, 10.2, 1.0, 1.0),
    "uniaxial": tl.Layer(5.12, 3.4, 1.0, 1.0),
    "magnetic": tl.Layer(3.0, 3.0, 2.0, 2.0),
}
VAC = MEDIA["vacuum"]
# mu-uniaxial medium of WP-03 Sec. 6 (nu^h = 2/1.5): (eps_t, eps_z, mu_t, mu_z).
# Not in MEDIA (that would change the parametrization of other tests).
MU_UNI = tl.Layer(3.0, 3.0, 2.0, 1.5)
E434 = MEDIA["eps4.34"]
LOSSY = MEDIA["eps4.34_lossy"]
E102 = MEDIA["eps10.2"]
UNI = MEDIA["uniaxial"]
MAG = MEDIA["magnetic"]


def make_stacks():
    return {
        "H1": tl.Stack([VAC], []),
        "P1": tl.Stack([E434], [], "pec", "pec", z_bottom=0.0, z_top=1e-3),
        "H2": tl.Stack([E434, E434], [0.0]),
        "H3": tl.Stack([E434, E434, E434], [0.0, 1e-3]),
        "HS": tl.Stack([E102, VAC], [0.0]),
        "MS": tl.Stack([LOSSY, VAC], [1.524e-3], "pec", "halfspace", z_bottom=0.0),
        "M5": tl.Stack(
            [E102, UNI, MAG, LOSSY, VAC],
            [0.635e-3, 0.835e-3, 1.335e-3, 2.335e-3],
            "pec",
            "halfspace",
            z_bottom=0.0,
        ),
        "SL": tl.Stack([E434, E434], [0.8e-3], "pec", "pec", z_bottom=0.0, z_top=1.6e-3),
    }


STACKS = make_stacks()


def mirror(st):
    """z-mirrored stack: layers reversed, ends swapped, heights negated and reversed."""
    h = st.heights
    return tl.Stack(
        list(reversed(st.layers)),
        [-z for z in reversed(h[1:-1])],
        bottom=st.top,
        top=st.bottom,
        z_bottom=-h[-1] if st.top == "pec" else None,
        z_top=-h[0] if st.bottom == "pec" else None,
    )


def split(st, n):
    """Stack with finite layer n (1-based) cut at its midpoint into two identical layers."""
    h = list(st.heights)
    mid = 0.5 * (h[n - 1] + h[n])
    layers = list(st.layers)
    layers.insert(n, layers[n - 1])
    h.insert(n, mid)
    return tl.Stack(
        layers,
        h[1:-1],
        bottom=st.bottom,
        top=st.top,
        z_bottom=h[0] if st.bottom == "pec" else None,
        z_top=h[-1] if st.top == "pec" else None,
    )


def finite_layers(st):
    return [n for n in range(1, st.n_layers + 1) if st.thickness(n) is not None]


def split_stacks(names=("M5", "SL")):
    """(label, original, n, split stack) for every finite layer n of the named stacks."""
    out = []
    for name in names:
        st = STACKS[name]
        for n in finite_layers(st):
            out.append((f"{name}-split{n}", st, n, split(st, n)))
    return out


SPLITS = split_stacks()

# ------------------------------------------------------------------- samples


def nu_of(layer, mode):
    nu = layer.eps_t / layer.eps_z if mode == "e" else layer.mu_t / layer.mu_z
    assert nu.imag == 0 and nu.real > 0
    return nu.real


def scale_of(layer, mode):
    """Re(k_t) / sqrt(nu) (decision WP-01-1)."""
    kt = cmath.sqrt(K0**2 * layer.mu_t * layer.eps_t)
    return kt.real / math.sqrt(nu_of(layer, mode))


def is_lossless(layer):
    return all(x.imag == 0 for x in (layer.eps_t, layer.eps_z, layer.mu_t, layer.mu_z))


S_REAL = (0.0, 0.3, 1.5, 10.0, 1e3)
N_ARC = 201
KRHO_EVAN = 1e4 * K0


def krho_regular(st, mode):
    """Real k_rho / k_0 samples (not the k_s samples)."""
    return [s * K0 for s in S_REAL]


def krho_near_branch(st, mode):
    """k_s (1 +- 1e-9), k_s = Re(k_t)/sqrt(nu), for each lossless layer of the stack."""
    out = []
    for layer in st.layers:
        if is_lossless(layer):
            ks = scale_of(layer, mode)
            out += [ks * (1 - 1e-9), ks * (1 + 1e-9)]
    return out


def krho_real(st, mode):
    return krho_regular(st, mode) + krho_near_branch(st, mode)


def krho_arc(st, mode):
    km = max(scale_of(layer, mode) for layer in st.layers)
    out = []
    for i in range(N_ARC):
        theta = math.pi * (1 - i / (N_ARC - 1))
        out.append(km * (1 + cmath.exp(1j * theta)) / 2 * 2.5)
    return out


def krho_all(st, mode):
    return krho_real(st, mode) + krho_arc(st, mode)


def krho_no_branch(st, mode):
    """All samples except k_s (1 +- 1e-9): there k_z ~ 0 in a finite layer, which the path
    avoids (tlgf.md Sec. 6). Used by the layer-split and zero-thickness tests (WP-02a-2)."""
    return krho_regular(st, mode) + krho_arc(st, mode)


def close(a, b, rel, abs_=0.0):
    return abs(a - b) <= max(rel * abs(b), abs_)


def recursions(mode, st, krho):
    kz, zc, t = tl.layer_constants(mode, st, OMEGA, krho)
    return kz, zc, t, tl.gamma_left(zc, t, st.bottom), tl.gamma_right(zc, t, st.top)


STACK_MODE = [(name, mode) for name in STACKS for mode in MODES]

# AA-059b only (D81): one more stack, with the mu-uniaxial medium, so that nu^h != 1 is tested.
STACKS_059B = dict(STACKS, MU=tl.Stack([MU_UNI, VAC], [1e-3], "pec", "halfspace", z_bottom=0.0))
STACK_MODE_059B = [(name, mode) for name in STACKS_059B for mode in MODES]


def mpc(x):
    x = complex(x)
    return mpmath.mpc(x.real, x.imag)


# ----------------------------------------------- shared with rung 3 (moved by WP-03 Sec. 6)
# Moved unchanged from tests/rung2/test_tl_vi.py (WP-02b Sec. 6) so that the rung 3 tests
# (tests/rung3/) use the same stacks, points and samples.

# Stacks added by WP-02b Sec. 6.
VI_STACKS = dict(STACKS)
VI_STACKS["PI"] = tl.Stack([E434, E434], [1e-3], "pec", "halfspace", z_bottom=0.0)
VI_STACKS["PI-lossy"] = tl.Stack([LOSSY, LOSSY], [1e-3], "pec", "halfspace", z_bottom=0.0)
VI_STACKS["HS-mirror"] = mirror(STACKS["HS"])
VI_STACKS["M5-mirror"] = mirror(STACKS["M5"])  # top pec, bottom half-space (m = 1 branch)

ARC_STEP = 10  # every 10th arc point for tests over point pairs (WP-02b Sec. 6)


def close_s(v, oracle, s, rel, abs_s):
    """D73: |v - oracle| <= max(rel |oracle|, abs_s S)."""
    return abs(v - oracle) <= max(rel * abs(oracle), abs_s * s)


def finite_ks(st, mode):
    """k_s of the lossless finite layers (k_z = 0 there)."""
    return [scale_of(st.layers[n - 1], mode) for n in finite_layers(st)
            if is_lossless(st.layers[n - 1])]


def krho_vi(st, mode, arc_step=ARC_STEP):
    """k_rho samples of the V_i value comparisons (D72): real samples, every `arc_step`-th arc
    point, and the k_s (1 +- 1e-9) samples except those of lossless finite layers."""
    bad = finite_ks(st, mode)
    near = [k for k in krho_near_branch(st, mode)
            if all(abs(k - ks) > 1e-8 * ks for ks in bad)]
    return krho_regular(st, mode) + near + krho_arc(st, mode)[::arc_step]


def krho_vi_all(st, mode, arc_step=ARC_STEP):
    """All k_s samples included (tests that are not value comparisons)."""
    return krho_regular(st, mode) + krho_near_branch(st, mode) + krho_arc(st, mode)[::arc_step]


def points(st):
    """Observation / source heights of WP-02b Sec. 6."""
    h = st.heights
    out = []
    if st.n_layers == 1 and st.bottom == "halfspace" and st.top == "halfspace":
        return [0.0, 1e-4, -1e-4, 1e-3, -1e-3]
    for n in range(1, st.n_layers + 1):
        lo, hi = h[n - 1], h[n]
        if math.isinf(lo):
            out += [hi - 1e-3, hi - 1e-4]
        elif math.isinf(hi):
            out += [lo + 1e-4, lo + 1e-3]
        else:
            d = hi - lo
            out += [lo, lo + d / 3, lo + d / 2, math.nextafter(hi, -math.inf)]
    if st.top == "pec":
        out.append(h[-1])
    return out


def scale_s(zc, m, n):
    """S of D73 for z in layer m, z' in layer n (1-based)."""
    return max(abs(zc[m - 1]), abs(zc[n - 1])) / 2


def mpf(x):
    return mpmath.mpf(float(x))


def all_pairs(st):
    pts = points(st)
    return [(z, zp) for z in pts for zp in pts]


def pec_planes(st):
    out = []
    if st.bottom == "pec":
        out.append(st.heights[0])
    if st.top == "pec":
        out.append(st.heights[-1])
    return out


def near_pec(st, z):
    """z on a pec plane or within 1 ulp of one (D74: skipped as source point)."""
    return any(z == p or math.nextafter(p, z) == z for p in pec_planes(st))
