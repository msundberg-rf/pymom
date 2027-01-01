"""WP-10d-1: the Sommerfeld integrals in C++ (native/src/integral.cpp, pymom/_native.py) and the
kernel tables made with them (`engine`), against the Python driver, which is the reference for
every number.

Limits: the layer response at one k_rho D171 (against 40 digits, the cases of
tests/rung2/test_tl_impedance.py); a driver value D172: |difference| <= E_S(C++) + E_S(Python), N
within 1e-8, E_S within a factor of 2 on fixed cases; a table its stated accuracy against direct
values of the Python driver; S of a circuit 1e-9 between the two ways.

SP: 0.762 mm of eps_r 3.66 (1 - 0.0037j) on `pec`. COVER: two metal heights, 0.762 and 1.27 mm,
under a `pec` cover 20 mm above the upper one. Comparisons print "R10LOG {json}" (run with -s).
"""

import dataclasses
import functools
import json
import math
import pathlib
import random
import subprocess
import sys
import threading
import types

import numpy as np
import pytest
from test_driver import (
    CLOSED, CLOSED_IDS, MEDIA, MPMATH_REL, RHO0_ZS, d23, oracle, rho0_run, run, stack_of,
)
from test_path import K0, OMEGA
from test_tl_impedance import REL, digit_references, of_limit, random_case

from pymom import (
    _native, deembed, greens, kernels, mom, ports, refine, sommerfeld, sweep, tables, tl,
)
from pymom.circuit import LineEnd, mesh_circuit

ROOT = pathlib.Path(__file__).resolve().parents[2]
MM = 1.0e-3
H = 0.762 * MM
UPPER = 1.27 * MM
W0 = 2.0 * math.pi * 2.45e9

SCALE_REL = 1.0e-8
"""Limit of the scale N between the two ways.

Decision: D172
"""
ERROR_FACTOR = 2.0
"""Limit of the ratio of the two E_S, either way, on the cases of `test_native_integral_error`.

Decision: D172
"""
S_LIMIT = 1.0e-9
"""Limit of S between tables of the two ways.

Decision: D172
"""
SEED = 20261230
"""Seed of the random stacks and distances (writer's choice)."""

LOSSY = 3.66 * (1.0 - 0.0037j)
SP = tl.Stack([tl.Layer(LOSSY, LOSSY, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)], [H], "pec",
              "halfspace", z_bottom=0.0)
COVER = tl.Stack([tl.Layer(4.34 - 0.08j, 4.34 - 0.08j, 1.0, 1.0), tl.Layer(2.2, 2.2, 1.0, 1.0),
                  tl.Layer(1.0, 1.0, 1.0, 1.0)], [H, UPPER], "pec", "pec", z_bottom=0.0,
                 z_top=UPPER + 20.0 * MM)
THIN = tl.Stack([tl.Layer(LOSSY, LOSSY, 1.0, 1.0), tl.Layer(9.8, 9.8, 1.0, 1.0),
                 tl.Layer(1.0, 1.0, 1.0, 1.0)], [H, H + 0.01 * MM], "pec", "halfspace",
                z_bottom=0.0)
METAL = tl.Stack([tl.Layer(LOSSY, LOSSY, 1.0, 1.0), tl.Layer(1.0, 1.0, 1.0, 1.0)], [H], "metal",
                 "halfspace", z_bottom=0.0, ground=tl.Ground(5.8e7, 17.0e-6))
RHO = (0.0, 1.0e-7, 1.0e-5, 3.0e-4, 3.0e-3, 3.0e-2, 0.5)


def log(test, **numbers):
    print("R10LOG " + json.dumps({"test": test, **numbers}, default=str))


def c_s_of(stack, kernel, z):
    """C_s of the kernel at z = z' (D46); that of P~^Phi is the one of K~^Phi."""
    return complex(greens._static_constant("a" if kernel == "g_a_xx" else "phi", stack, z))


def spectral(stack, omega, kernel, heights):
    """The spectral kernel of Python as a function of k_rho."""
    if kernel == "p_phi":
        z_g, z_p, source = (heights[name] for name in ("z_g", "z_p", "z_source"))
        return lambda krho: ports.voltage_kernel_spectral(stack, omega, krho, z_g, z_p, source)
    function = kernels.g_a_vv_spectral if kernel == "g_a_xx" else kernels.k_phi_spectral
    return lambda krho: function(stack, omega, krho, heights["z"], heights["z_source"])


def python_values(stack, omega, kernel, rho, heights, zeta=0.0, c_s=None, retry=False, **driver):
    """`sommerfeld.s0` at every distance: an `S0Result`, or the error it raises (OverflowError: an
    absolute value too large for a float)."""
    out = []
    for one in rho:
        try:
            out.append(sommerfeld.s0(spectral(stack, omega, kernel, heights), stack, omega, one,
                                     zeta, c_s=c_s, retry=retry, **driver))
        except (ValueError, OverflowError) as error:
            out.append(error)
    return out


def native_values(stack, omega, kernel, rho, heights, zeta=0.0, c_s=None, retry=False, threads=2,
                  **driver):
    return _native.driver_values(stack, omega, kernel, list(rho), **heights, zeta=zeta, c_s=c_s,
                                 retry=retry, threads=threads, **driver)


def compare(test, case, *arguments, **options):
    """Both ways at the distances of `arguments`: where Python has a value the C++ has one within
    D172. Returns the number of distances compared."""
    reference = python_values(*arguments, **options)
    found = native_values(*arguments, **options)
    assert len(found) == len(reference)
    compared, value, scale = 0, 0.0, 0.0
    for rho, one, other in zip(arguments[3], found, reference):
        if isinstance(other, Exception):
            continue
        assert isinstance(one, _native.NodeValue), (case, rho, one)
        compared += 1
        if other.scale == 0.0:  # a height on a `pec` plane
            assert one == _native.NodeValue(0.0, 0.0, 0.0), (case, rho, one)
            continue
        value = max(value, abs(one.value - other.value) / (one.error + other.error))
        scale = max(scale, abs(one.scale - other.scale) / other.scale)
    log(test, case=case, compared=compared, value=value, scale=scale)
    assert value <= 1.0 and scale <= SCALE_REL, (case, value, scale)
    return compared


# ------------------------------------------------------------------- the kernel at one k_rho


def native_spectral(stack, omega, kernel, heights, krho):
    """`spectral` of the C++; the settings of the driver do not matter."""
    module = _native._module()
    every = {"z": 0.0, "z_source": 0.0, "z_g": 0.0, "z_p": 0.0, **heights}
    data, integrand, _ = _native._driver_arguments(module, stack, omega, kernel, 1.0, **every,
                                                   zeta=0.0, c_s=None, retry=False)
    return module.test_spectral(data, integrand, krho)


@pytest.mark.parametrize("part", range(8))
def test_native_response(part):
    """The three kernels of the C++ on the 200 random stacks of `test_AA_062a_digits` (every end, 1
    to 8 finite layers, uniaxial and magnetic media, k_rho up to 1e4 times the end of the path)
    against 40 digits: D171."""
    worst = dict.fromkeys(("g_a_xx", "k_phi", "p_phi"), 0.0)
    compared = 0
    for stack, omega, (krho, z, zp, z_g, z_p, source), values in digit_references(part):
        two, span = {"z": z, "z_source": zp}, {"z_g": z_g, "z_p": z_p, "z_source": source}
        for name, (value, size) in zip(worst, values[2:]):
            got = native_spectral(stack, omega, name, span if name == "p_phi" else two, krho)
            worst[name] = max(worst[name], of_limit(got, value, size))
            compared += of_limit(0.0, value, size) > 0.0
    log("test_native_response", part=part, compared=compared, **worst)
    assert compared > 300
    assert max(worst.values()) <= REL


def test_native_response_planes():
    """V_i = 0 on a `pec` plane, exactly; not on a metal plane; a height on an interface belongs to
    the layer above, the top `pec` plane to the last layer (D4, D65)."""
    for krho in (0.3 * K0 + 0.2j * K0, 40.0 * K0):
        for z in (0.0, UPPER + 20.0 * MM):
            for kernel in ("g_a_xx", "k_phi"):
                assert native_spectral(COVER, W0, kernel, {"z": z, "z_source": H}, krho) == 0
                assert native_spectral(COVER, W0, kernel, {"z": H, "z_source": z}, krho) == 0
        for stack, kernel, heights in (
                (METAL, "g_a_xx", {"z": 0.0, "z_source": H}),
                (METAL, "k_phi", {"z": 0.0, "z_source": 0.0}),
                (METAL, "p_phi", {"z_g": 0.0, "z_p": H, "z_source": H}),
                (COVER, "p_phi", {"z_g": 0.0, "z_p": UPPER + 20.0 * MM, "z_source": H}),
                (COVER, "k_phi", {"z": UPPER, "z_source": H})):
            got = native_spectral(stack, W0, kernel, heights, krho)
            want = spectral(stack, W0, kernel, heights)(krho)
            assert want != 0 and abs(got - want) <= 1.0e-11 * abs(want), (kernel, heights)


@pytest.mark.parametrize("way", ["python", "native"])
def test_native_response_difference(way):
    """V_i^h - V_i^e is formed before the division by k_rho^2: at small real k_rho, where the two
    agree in 9 to 13 digits, their difference is exact, a whole number of last digits of V_i, and
    K~^Phi k_rho^2/(-j omega eps_0) gives it back. After a division of each it would not be."""
    factor = W0 * tl.EPS_0
    heights = {"z": H, "z_source": H}
    checked = 0
    for number in range(1, 40):
        krho = 1.2e-5 * number * K0
        if way == "native":
            v_h = native_spectral(SP, W0, "g_a_xx", heights, krho) * 1j * W0 * tl.MU_0
            k_phi = native_spectral(SP, W0, "k_phi", heights, krho)
        else:
            v_h = tl.v_i("h", SP, W0, krho, H, H)
            k_phi = kernels.k_phi_spectral(SP, W0, krho, H, H)
        difference = 1j * k_phi * (krho * krho) / factor
        for part, of_v in ((difference.real, v_h.real), (difference.imag, v_h.imag)):
            digits = part / math.ulp(of_v)
            assert abs(digits) < 1.0e10  # so that the rounding of the products is far below 1
            assert abs(digits - round(digits)) <= 1.0e-4, (krho, digits)
            checked += abs(digits) > 10.0
    assert checked > 40


# ------------------------------------------------------------------- the integral


def fixed_cases():
    """(name, stack, kernel, heights, zeta, C_s, retry): one or two levels, with or without C_s."""
    out = []
    for name, stack, z, zp in (("SP", SP, H, None), ("COVER", COVER, H, UPPER),
                               ("THIN", THIN, H, H + 0.01 * MM), ("METAL", METAL, H, None)):
        for kernel in ("g_a_xx", "k_phi", "p_phi"):
            one = ({"z_g": 0.0, "z_p": z, "z_source": z} if kernel == "p_phi"
                   else {"z": z, "z_source": z})
            out.append((f"{name}-{kernel}-C_s", stack, kernel, one, 0.0, c_s_of(stack, kernel, z),
                        False))
            out.append((f"{name}-{kernel}-no-C_s", stack, kernel, one, 0.0, None, False))
            if zp is not None:
                two = {**one, "z_source": zp}
                out.append((f"{name}-{kernel}-two", stack, kernel, two, zp - z, None, True))
    return out


FIXED = fixed_cases()


@pytest.mark.parametrize("case", FIXED, ids=[case[0] for case in FIXED])
def test_native_integral(case):
    """The three kernels at rho = 0 (algebraic tail with C_s, direct tail between two levels) and
    1e-7 m to 0.5 m; D172. Without C_s the integral at rho = 0 of one level diverges (D26): both
    ways refuse it."""
    name, stack, kernel, heights, zeta, c_s, retry = case
    divergent = zeta == 0.0 and c_s is None
    rho = RHO[1:] if divergent else RHO
    compared = compare("test_native_integral", name, stack, W0, kernel, rho, heights, zeta=zeta,
                       c_s=c_s, retry=retry)
    assert compared == len(rho)
    if divergent:
        assert isinstance(python_values(stack, W0, kernel, [0.0], heights)[0], ValueError)
        assert native_values(stack, W0, kernel, [0.0], heights) == ["argument"]


@pytest.mark.parametrize("part", range(6))
def test_native_integral_random(part):
    """60 random stacks (1 to 8 finite layers, every end, isotropic, uniaxial and magnetic, 0.1 MHz
    to 40 GHz), each kernel in turn, four random distances of 1e-7 to 0.1 m and 0; D172."""
    rng = random.Random(SEED + part)
    total = 0
    for number in range(10):
        kernel = ("g_a_xx", "k_phi", "p_phi")[number % 3]
        stack, omega, _, heights = random_case(rng, 1 + (part + number) % 8)
        z, zp = rng.choice(heights), rng.choice(heights)
        if kernel == "p_phi":
            z_g, z_p = sorted(rng.sample(heights, 2))
            outside = [one for one in heights if not z_g <= one <= z_p]
            zp = z_p if not outside or rng.random() < 0.5 else rng.choice(outside)
            places = {"z_g": z_g, "z_p": z_p, "z_source": zp}
            zeta = max(z_g - zp, zp - z_p, 0.0)
        else:
            places, zeta = {"z": z, "z_source": zp}, abs(z - zp)
        rho = [math.exp(rng.uniform(math.log(1.0e-7), math.log(0.1))) for _ in range(4)]
        rho += [0.0] if zeta > 0.0 else []  # else it diverges (D26)
        total += compare("test_native_integral_random", f"{part}, {number}", stack, omega, kernel,
                         rho, places, zeta=zeta, retry=True)
    assert total >= 35


OPTIONS = (
    # (rho, the driver keywords): all on two levels with the retry, direct mode at the first rho
    (1.0e-6, {"tail_options": {"c_z": 1.0}}), (1.0e-6, {"tail_options": {"c_cut": 40.0}}),
    (1.0e-6, {"tail_options": {"c_cut": 20.0}, "c_retry": 1.0e4}),
    (3.0e-3, {"a": 400.0}), (3.0e-3, {"c_h": 0.05}),
    (3.0e-3, {"a": 300.0, "c_h": 0.02, "path_options": {"m_max": 512}}),
    (3.0e-3, {"path_options": {"tau": 1.0e-17, "tau_s": 1.0e-3}}),
    (3.0e-3, {"tail_options": {"tau": 1.0e-5, "k_max": 30}}),
)


@pytest.mark.parametrize("rho, driver", OPTIONS, ids=[str(one) for _, one in OPTIONS])
def test_native_integral_options(rho, driver):
    """The user's a, c_h, c_retry, path and tail options reach the C++: they change its value, and
    it follows the Python driver (D172; E_S as on the fixed cases)."""
    places, options = {"z": H, "z_source": UPPER}, {"zeta": UPPER - H, "retry": True}
    arguments = COVER, W0, "k_phi", [rho], places
    assert compare("test_native_integral_options", str(driver), *arguments, **options,
                   **driver) == 1
    want = python_values(*arguments, **options, **driver)[0]
    got = native_values(*arguments, **options, **driver)[0]
    assert 1.0 / ERROR_FACTOR <= got.error / want.error <= ERROR_FACTOR
    assert got != native_values(*arguments, **options)[0]


MEDIUM = tl.Layer(1.0 - 100.0j, 1.0 - 100.0j, 1.0, 1.0)
ERROR_CASES = {
    # name: (stack, omega, kernel, rho, heights, options, what holds in the Python driver)
    "no weights": (SP, W0, "g_a_xx", 1.0e-2, {"z": H, "z_source": H}, {"c_s": 0.5},
                   lambda r: r.g_p == r.g_t == 1.0 and r.tail.mode == "pe"),
    "stagnated": (SP, W0, "g_a_xx", 0.5, {"z": H, "z_source": H},
                  {"c_s": 0.5, "path_options": {"tau": 1.0e-17}},
                  lambda r: r.path.stagnated and r.g_p == 10.0
                  and r.g_p * r.path.error > 5.0 * r.tail.error),
    "retry": (tl.Stack([MEDIUM], []), OMEGA, "g_a_xx", 1.0e-2 / K0,
              {"z": 0.0, "z_source": 10.0 * MM}, {"zeta": 10.0 * MM, "retry": True},
              lambda r: r.retried and r.g_t == 4.0
              and r.g_t * r.tail.error > 3.0 * r.g_p * r.path.error),
    "separation": (stack_of(4.0 - 0.4j), OMEGA, "g_a_xx", 20.0 / K0,
                   {"z": 0.0, "z_source": 100.0 * MM}, {"zeta": 100.0 * MM, "retry": True},
                   lambda r: r.g_p == 10.0 and not r.path.stagnated
                   and r.g_p * r.path.error > 5.0 * r.tail.error),
    "algebraic": (SP, W0, "g_a_xx", 0.0, {"z": H, "z_source": H}, {"c_s": 0.5},
                  lambda r: r.tail.mode == "algebraic" and r.tail.error > 5.0 * r.path.error),
    # four ways out that the default settings hardly ever take: the path stagnates (the difference
    # before the last decides; the larger of the last two is the error), the algebraic tail
    # stagnates, its rounding term
    "path stagnates": (SP, W0, "g_a_xx", 0.03, {"z": H, "z_source": H},
                       {"c_s": 0.5, "c_h": 1.0e-3, "path_options": {"tau": 1.0e-17, "tau_s": 1.0}},
                       lambda r: r.path.stagnated),
    "path error": (SP, W0, "g_a_xx", 0.3, {"z": H, "z_source": H},
                   {"c_s": 0.5, "c_h": 1.0e-2, "path_options": {"tau": 1.0e-17, "tau_s": 1.0}},
                   lambda r: r.path.stagnated),
    "algebraic stagnates": (THIN, W0, "k_phi", 0.0, {"z": H, "z_source": H},
                            {"c_s": c_s_of(THIN, "k_phi", H),
                             "tail_options": {"tau": 1.0e-17, "c_r": 1.0e-6, "tau_s": 1.0}},
                            lambda r: r.tail.mode == "algebraic"),
    "algebraic rounding": (SP, W0, "k_phi", 0.0, {"z": H, "z_source": H},
                           {"c_s": c_s_of(SP, "k_phi", H),
                            "tail_options": {"tau": 1.0e-17, "c_r": 1.0e4}},
                           lambda r: r.tail.mode == "algebraic"),
    "direct": (COVER, W0, "k_phi", 1.0e-6, {"z": H, "z_source": UPPER},
               {"zeta": UPPER - H, "retry": True},
               lambda r: r.tail.mode == "direct" and r.tail.error > 5.0 * r.path.error),
}


@pytest.mark.parametrize("name", ERROR_CASES)
def test_native_integral_error(name):
    """E_S itself: no weights, the weight 10 of a path that stagnated and of a large separation, the
    weight 4 of the retry, the algebraic and the direct tail, each in a case where that part is most
    of E_S (checked in the Python result): ratio 0.5 to 2 (D172)."""
    stack, omega, kernel, rho, heights, options, holds = ERROR_CASES[name]
    want = python_values(stack, omega, kernel, [rho], heights, **options)[0]
    assert holds(want), want
    got = native_values(stack, omega, kernel, [rho], heights, **options)[0]
    ratio = got.error / want.error
    log("test_native_integral_error", case=name, ratio=ratio,
        value=abs(got.value - want.value) / want.error)
    assert 1.0 / ERROR_FACTOR <= ratio <= ERROR_FACTOR
    assert abs(got.value - want.value) <= got.error + want.error
    if name == "algebraic stagnates":  # the value before the last one, not the last
        assert abs(got.value - want.value) <= 1.0e-3 * (got.error + want.error)


def uniform(medium, z, rho, **options):
    """S_0 of the kernel of AB-055, e^{-j k_z |z|}/(j k_z), in C++: twice G~^A_vv of the medium."""
    found = native_values(stack_of(MEDIA.get(medium, medium)), OMEGA, "g_a_xx", [rho],
                          {"z": 0.0, "z_source": z}, zeta=z, **options)[0]
    return found if isinstance(found, str) else 2.0 * found.value


@pytest.mark.parametrize("medium, z, k0rho", CLOSED, ids=CLOSED_IDS)
def test_native_closed_form(medium, z, k0rho):
    """The cases of `test_AB_055_closed_form` against e^{-jkr}/(2 pi r), its tolerance (D23)."""
    got, want = uniform(medium, z, k0rho / K0), oracle(MEDIA[medium], k0rho / K0, z)
    assert abs(got - want) <= d23(run(medium, z, k0rho), want)


def test_native_closed_form_more():
    """The cases of `test_AB_055_rho_zero`, `test_AB_055_mpmath` and `test_AB_055_rho_zero_no_retry`
    with their tolerances."""
    for medium in MEDIA:
        for z in RHO0_ZS:
            got, want = uniform(medium, z, 0.0), oracle(MEDIA[medium], 0.0, z)
            assert abs(got - want) <= d23(rho0_run(medium, z), want), (medium, z)
    for medium in ("e1", "e4l"):
        got, want = uniform(medium, MM, 1.0 / K0), oracle(MEDIA[medium], 1.0 / K0, MM)
        assert abs(got - want) <= MPMATH_REL * abs(want), medium
    assert uniform(1.0 - 100.0j, 30.0 * MM, 0.0, retry=True) == "residual"


# ------------------------------------------------------------------- giving up


ONE = {"z": H, "z_source": H}
TWO = {"z": H, "z_source": UPPER}
HALF = tl.Stack([tl.Layer(4.0 - 0.4j, 4.0, 1.0, 1.0)], [])
"""A lossy uniaxial half-space in which Im(k_t^2 - nu^e k_rho^2) > 0 near the end of the path."""
GIVES_UP = {
    # name of the `Failure`: (stack, omega, kernel, heights, options)
    "residual": (COVER, W0, "k_phi", TWO, {"zeta": 30.0 * MM}),
    "residual, no retry": (COVER, W0, "k_phi", TWO, {"zeta": UPPER - H, "retry": True,
                                                     "c_retry": 1.0e3,
                                                     "tail_options": {"c_cut": 20.0}}),
    "branch": (HALF, W0, "k_phi", ONE, {}),
    "not_finite": (SP, W0, "k_phi", ONE, {"c_s": 1.0e307}),
    "panels": (COVER, W0, "k_phi", TWO, {"zeta": UPPER - H, "retry": True,
                                         "tail_options": {"c_z": 1.0e-30}}),
    "panels, too many": (COVER, W0, "k_phi", TWO, {"zeta": UPPER - H, "retry": True,
                                                   "tail_options": {"c_z": 4.0e-5}}),
    "algebraic": (SP, W0, "k_phi", ONE, {"c_s": 0.3, "tail_options": {"j_max": 5}}),
    "tail": (SP, W0, "k_phi", ONE, {"tail_options": {"k_max": 13}}),
    "small_node": (SP, 1.0e-145, "g_a_xx", ONE, {}),
    "path": (SP, W0, "k_phi", ONE, {"path_options": {"m_max": 64}}),
}


@pytest.mark.parametrize("name", GIVES_UP)
def test_native_gives_up(name):
    """Every `Failure`: the C++ gives up at the distances at which Python raises, and only there."""
    stack, omega, kernel, heights, options = GIVES_UP[name]
    rho = [1.0e-6, 1.0e-3, 1.0e-2, 0.1, 0.3, 1.0, 3.0]
    if name == "panels, too many":  # Python lists a million panels
        name, rho = "panels", [1.0e-6]
    elif name == "residual, no retry":  # it would cost more than c_retry allows
        name, rho = "residual", [1.0e-6]
    elif "c_s" in options or "zeta" in options:
        rho.append(0.0)
    want = python_values(stack, omega, kernel, rho, heights, **options)
    got = native_values(stack, omega, kernel, rho, heights, **options)
    failed = [isinstance(one, Exception) for one in want]
    assert any(failed) and [isinstance(one, str) for one in got] == failed, list(zip(got, want))
    names = {one for one in got if isinstance(one, str)}
    assert name in names and names <= {name, "tail"}  # "tail": beyond the direct mode of "residual"


@pytest.mark.parametrize("which, numbers", [("m_max", (2, 4, 7, 8, 9, 16, 31, 32, 33, 63, 64)),
                                            ("k_max", range(6, 22)), ("j_max", range(3, 16))])
def test_native_gives_up_limits(which, numbers):
    """The numbers of path panels, tail integrals and doublings at which a distance fails are those
    of Python: the same distances at every limit."""
    if which == "j_max":
        rho = [0.0]
    else:
        rho = [1.0e-5, 1.0e-3, 5.0e-3, 2.0e-2, 0.1, 0.3]
    seen = set()
    for number in numbers:
        of = "path_options" if which == "m_max" else "tail_options"
        options = {"c_s": c_s_of(SP, "k_phi", H), of: {which: number}}
        want = [isinstance(one, Exception)
                for one in python_values(SP, W0, "k_phi", rho, ONE, **options)]
        got = [isinstance(one, str) for one in native_values(SP, W0, "k_phi", rho, ONE, **options)]
        assert got == want, number
        seen.update(want)
    assert seen == {True, False}


def test_native_gives_up_panels(monkeypatch):
    """The largest number of panels of a tail interval at which a distance fails is that of Python,
    also where the last panel is halved."""
    options = {"zeta": UPPER - H, "retry": True, "tail_options": {"c_z": 0.5}}
    rho = [0.0, 1.0e-6, 3.0e-3, 4.0e-3, 5.0e-3, 7.0e-3, 1.0e-2, 2.0e-2]
    changes = set()
    for number in range(1, 90):
        monkeypatch.setattr(sommerfeld, "MAX_PANELS", number)
        want = [isinstance(one, Exception)
                for one in python_values(COVER, W0, "k_phi", rho, TWO, **options)]
        got = [isinstance(one, str)
               for one in native_values(COVER, W0, "k_phi", rho, TWO, **options)]
        assert got == want, number
        changes.add(tuple(want))
    assert len(changes) >= 4


def test_native_gives_up_port_plane():
    """(k_z^e)^2 = 0 in the port kernel (Q200): not a number, so that Python raises its message."""
    air = tl.Stack([tl.Layer(1.0, 1.0, 1.0, 1.0)], [], "pec", "halfspace", z_bottom=0.0)
    span = {"z_g": 0.0, "z_p": MM, "z_source": MM}
    k0 = OMEGA * math.sqrt(tl.MU_0 * tl.EPS_0)
    with pytest.raises(ValueError):
        spectral(air, OMEGA, "p_phi", span)(k0)
    got = native_spectral(air, OMEGA, "p_phi", span, k0)
    assert math.isnan(got.real) and math.isnan(got.imag)


def test_native_arguments():
    """No distances: nothing. A keyword that Python refuses or a number that does not fit the C++:
    all distances given up, as "argument"."""
    assert native_values(SP, W0, "k_phi", [], ONE, c_s=0.3) == []
    for driver in ({"path_options": {"m_max": 0}}, {"path_options": {"m_max": 2**60}},
                   {"path_options": {"other": 1}}, {"tail_options": {"k_max": 2**40}}, {"a": 1.0e-3},
                   {"c_h": -1.0}, {"c_retry": math.nan}, {"tail_options": 3}):
        assert native_values(SP, W0, "k_phi", [1.0e-3, 0.0], ONE, c_s=0.3,
                             **driver) == ["argument"] * 2, driver


def layered(count):
    """`count` layers of two media, 0.1 mm each, on `pec`, air on top."""
    media = [tl.Layer(3.0 + n % 2, 3.0 + n % 2, 1.0, 1.0) for n in range(count - 1)]
    return tl.Stack([*media, tl.Layer(1.0, 1.0, 1.0, 1.0)],
                    [0.1 * MM * (n + 1) for n in range(count - 1)], "pec", "halfspace",
                    z_bottom=0.0)


def test_native_most_layers():
    """32 layers fit, 33 do not: "auto" takes Python with the reason, "native" raises it."""
    stack, top = layered(32), 3.1 * MM
    assert _native.why_no_values(stack) is None
    for kernel, heights in (("k_phi", {"z": 0.1 * MM, "z_source": top}),
                            ("p_phi", {"z_g": 0.0, "z_p": 3.0 * MM, "z_source": top})):
        assert compare("test_native_most_layers", kernel, stack, W0, kernel, [0.0, 1.0e-3], heights,
                       zeta=(3.0 if kernel == "k_phi" else 0.1) * MM, retry=True) == 2
    more = layered(33)
    with pytest.raises(ValueError, match="kernel table k_phi .*at most 32 layers.* 33"):
        tables.kernel_table("k_phi", more, W0, H, H, MM, engine="native")


THREAD_RHO = tuple(np.geomspace(1.0e-6, 1.0, 45).tolist()) + (0.0,)


def test_native_integral_threads():
    """The values of 46 distances, some given up, are the same to the last bit with 1, 2, 7 and 28
    threads, and with the list in parts or turned round."""
    def values(rho, threads):
        return native_values(COVER, W0, "k_phi", rho, TWO, zeta=UPPER - H, retry=True,
                             threads=threads, path_options={"m_max": 64})

    expected = values(THREAD_RHO, 1)
    names = [one for one in expected if isinstance(one, str)]
    assert 0 < len(names) < 20 and set(names) == {"path"}
    for threads in (1, 2, 7, 28):
        assert values(THREAD_RHO, threads) == expected
        assert values(THREAD_RHO[::-1], threads) == expected[::-1]
        assert values(THREAD_RHO[:5], threads) + values(THREAD_RHO[5:6], threads) + values(
            THREAD_RHO[6:], threads) == expected


def test_native_integral_two_callers():
    """Two Python threads that make tables at once get those of one."""
    def make(out, place, z, zp):
        out[place] = [tables._kernel_tables(COVER, W0, z, zp, 5.0 * MM, tau_tab=1.0e-4,
                                            engine="native") for _ in range(3)]

    pairs = ((H, H), (H, UPPER))
    found = [None, None]
    threads = [threading.Thread(target=make, args=(found, n, *pair))
               for n, pair in enumerate(pairs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for made, pair in zip(found, pairs):
        expected = [None]
        make(expected, 0, *pair)
        assert made == expected[0]


CAPSULES = """
import ctypes
import scipy.special.cython_special as special
if {change!r} == "missing":
    del special.__pyx_capi__[{name!r}]
else:
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    get = ctypes.pythonapi.PyCapsule_GetName
    get.restype, get.argtypes = ctypes.c_char_p, [ctypes.py_object]
    keep = ctypes.create_string_buffer(
        get(special.__pyx_capi__[{name!r}]).replace(b"(double", b"(float"))
    special.__pyx_capi__[{name!r}] = new(1, keep, None)
from pymom import _native, mom, tables, tl
usable, why = _native.integral_available()
assert not usable and {name!r} in why, why
assert _native.solve_available() == (True, "")
H = 0.762e-3
stack = tl.Stack([tl.Layer(3.66, 3.66, 1, 1), tl.Layer(1, 1, 1, 1)], [H], bottom="pec",
                 top="halfspace", z_bottom=0.0)
mesh = mom.Mesh(((0.0, 0.0, 1e-3, 1e-3, H), (1e-3, 0.0, 2e-3, 1e-3, H)))
kernels = mom.mesh_kernels(mesh, stack, 1e10, tau_tab=1e-4)
for (kind, z_m, z_n), table in kernels.items():
    assert table.engine == "python"
    assert table.engine_reason == f"kernel table {{kind}} ({{z_m!r}} | {{z_n!r}}): {{why}}"
filled = mom.z_matrix(mesh, kernels, stack, 1e10, engine="native")    # the fill stays
assert (filled.engine, filled.matrix.shape) == ("native", (1, 1))
try:
    tables.kernel_table("k_phi", stack, 1e10, H, H, 1e-3, engine="native")
except ValueError as error:
    assert why in str(error)
else:
    raise AssertionError("no ValueError")
"""


@pytest.mark.parametrize("name, change", [("j0", "missing"), ("j1", "missing"),
                                          ("__pyx_fuse_0jv", "missing"), ("j0", "signature"),
                                          ("__pyx_fuse_0jv", "signature")])
def test_native_bessel(name, change):
    """A Bessel function of SciPy that is missing or has another signature: the reason names it, the
    tables come from Python, the fill and the solve stay."""
    assert _native.integral_available() == (True, "")
    done = subprocess.run([sys.executable, "-c", CAPSULES.format(name=name, change=change)],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


# ------------------------------------------------------------------- the tables


def fail(what):
    def call(*args, **kwargs):
        raise AssertionError(f"{what} was called")
    return call


TABLE_CASES = {
    # name: (stack, z, z', rho_max)
    "SP": (SP, H, H, 30.0 * MM),
    "two levels": (COVER, H, UPPER, 30.0 * MM),
    "thin layer": (THIN, H, H, 30.0 * MM),
    "thin layer, two levels": (THIN, H, H + 0.01 * MM, 30.0 * MM),
    "cover": (COVER, UPPER, UPPER, 12.0 * MM),
}
COMPARED = 40
"""Random distances per table (Sec. 6 of WP-10d-1)."""


def against_direct(test, case, table, direct):
    """The table against `direct` (rho -> `S0Result` of the regular part or of the whole kernel) at
    COMPARED random distances: its stated accuracy."""
    assert (table.engine, table.engine_reason) == ("native", "")
    assert "engine" not in table.settings and table.driver_calls > 0
    assert math.isfinite(table.accuracy) and table.accuracy < 1.0e-3
    rng = random.Random(f"{SEED} {case}")
    worst = 0.0
    for _ in range(COMPARED):
        rho = table.rho_max * (1.0 - rng.random())
        static = table.c_s / (2.0 * math.pi * rho) if table.same_level else 0.0
        found = direct(rho)
        want = static + found.value
        tolerance = table.accuracy * abs(want) + found.error
        worst = max(worst, abs(table.value(rho) - want) / tolerance)
    log(test, case=case, worst=worst, accuracy=table.accuracy, nodes=table.driver_calls)
    assert worst <= 1.0


@pytest.mark.parametrize("kind", tables.KINDS)
@pytest.mark.parametrize("name", TABLE_CASES)
def test_AD_145a_engines(name, kind, monkeypatch):
    """Tables of the C++ on SP, two levels, a layer of 10 um, a covered board: no driver value of
    Python, the stated accuracy at 40 random distances against the Python driver."""
    stack, z, zp, rho_max = TABLE_CASES[name]
    with monkeypatch.context() as patch:
        patch.setattr(sommerfeld, "s0", fail("sommerfeld.s0"))
        table = tables.kernel_table(kind, stack, W0, z, zp, rho_max)
    if z == zp:
        assert table.c_s == c_s_of(stack, kind, z) and table.f_zero is not None
        regular = greens.regular_g_a_xx if kind == "g_a_xx" else greens.regular_k_phi

        def direct(rho):
            return regular(stack, W0, rho, z)
    else:
        whole = greens.g_a_xx if kind == "g_a_xx" else greens.k_phi

        def direct(rho):
            return whole(stack, W0, rho, z, zp)
    against_direct("test_AD_145a_engines", f"{name} {kind}", table, direct)


@pytest.mark.parametrize("name", TABLE_CASES)
def test_AA_028a_engines(name, monkeypatch):
    """Port tables of the C++, the source on the level of the port or on another one: the stated
    accuracy at 40 random distances against the Python driver."""
    stack, z_p, level, rho_max = TABLE_CASES[name]
    zeta = level - z_p
    with monkeypatch.context() as patch:
        patch.setattr(sommerfeld, "s0", fail("sommerfeld.s0"))
        k_table = (tables.kernel_table("k_phi", stack, W0, z_p, z_p, rho_max) if zeta == 0.0
                   else None)
        table = ports.voltage_kernel_table(stack, W0, 0.0, z_p, level, rho_max, k_table=k_table)

    def direct(rho):
        if zeta == 0.0:
            return ports._same_level_value(stack, W0, rho, 0.0, z_p, table.c_s, {})
        return ports._voltage_value(stack, W0, rho, 0.0, z_p, level, zeta, {})

    against_direct("test_AA_028a_engines", name, table, direct)


COARSE = {"tau_tab": 1.0e-4}


def one_table(kind="k_phi", rho_max=3.0 * MM, **options):
    return tables.kernel_table(kind, SP, W0, H, H, rho_max, **{**COARSE, **options})


def port_table(k_table=None, **options):
    options = options if k_table is not None else {**COARSE, **options}
    level = H if k_table is not None else H + 0.5 * MM
    return ports.voltage_kernel_table(SP, W0, 0.0, H, level, 3.0 * MM, k_table=k_table, **options)


WORDS = ("Native", "", None, 1, True, b"auto", ("auto",), "c++")
STRIP = mom.Mesh(tuple((n * MM, 0.0, (n + 1) * MM, MM, H) for n in range(3)))
STUB = [([(0.0, 0.0), (6.0 * MM, 0.0), (6.0 * MM, 1.6 * MM), (0.0, 1.6 * MM)], H)]
END = LineEnd(0.0, 0.8 * MM, H, 0.0)


@functools.lru_cache(maxsize=None)
def small_circuit():
    """A stub with its feed line: mesh, ports, feed line."""
    meshed = mesh_circuit(STUB, (END,), SP, 5.0e9, 1.6 * MM, 0)
    return meshed.mesh, meshed.ports, meshed.feeds[0]


def swept(engine="auto", freqs=(2.0e9, 3.0e9), **options):
    mesh, port_list, _ = small_circuit()
    return sweep.frequency_sweep(mesh, port_list, SP, freqs,
                                 **{"method": "all", "table_options": COARSE, "engine": engine,
                                    **options})


def calibrated(engine="auto", **options):
    return deembed.calibrate(small_circuit()[2], SP, (2.0e9,), **{
        "f_max": 5.0e9, "table_options": COARSE, "engine": engine, **options})


def refined(engine="auto", **options):
    return refine.refine_circuit(STUB, (END,), SP, (2.0e9,), **{
        "h": 1.6 * MM, "step": 0, "tol": 0.9, "max_unknowns": 1000, "table_options": COARSE,
        "engine": engine, **options})


def test_AD_145a_engine_choice(monkeypatch):
    """`engine` of `kernel_table`, `voltage_kernel_table`, `mesh_kernels` and `port_kernels`: "auto"
    takes the C++, or Python with the reason; "native" raises the reason; "python" never touches the
    module; a K^Phi table of one way goes with a port table of the other; `settings` holds the
    port table's own `engine`, and only if it is not "auto"."""
    mesh, port_list, _ = small_circuit()
    of_ports = mom.mesh_kernels(mesh, SP, W0, **COARSE)
    above = H + 0.5 * MM
    two = mom.Mesh((*mesh.cells, (0.0, 0.0, MM, MM, above), (MM, 0.0, 2.0 * MM, MM, above)))
    of_two = mom.mesh_kernels(two, SP, W0, **COARSE)
    makers = {
        "kernel table k_phi": lambda **options: [one_table(**options)],
        "port table p_phi": lambda **options: [port_table(**options)],
        "kernel table g_a_xx": lambda **options: list(
            mom.mesh_kernels(STRIP, SP, W0, **COARSE, **options).values()),
        "port table p_phi (": lambda **options: list(
            ports.port_kernels(mesh, port_list, of_ports, SP, W0, **options).values()),
        "port table p_phi (0": lambda **options: list(  # the source on the level and above it
            ports.port_kernels(two, port_list, of_two, SP, W0, **options).values()),
    }
    assert len(makers["port table p_phi (0"]()) == 2
    # both ways at hand
    for make in makers.values():
        for options, way in (({}, "native"), ({"engine": "auto"}, "native"),
                             ({"engine": "native"}, "native"), ({"engine": "python"}, "python")):
            for table in make(**options):
                assert (table.engine, table.engine_reason) == (way, "")
                assert table.settings.get("engine", "auto") == options.get("engine", "auto")
                assert ("engine" in table.settings) == (options.get("engine", "auto") != "auto")
        for word in WORDS:
            with pytest.raises(ValueError, match="engine must be one of"):
                make(engine=word)
    # the K^Phi table by one way, the port table by the other
    found = {}
    for of_k in ("python", "native", "auto"):
        k_table = one_table(engine=of_k)
        for of_p in ("python", "native", "auto"):
            table = found[of_k, of_p] = port_table(k_table, engine=of_p)
            assert table.engine == ("python" if of_p == "python" else "native")
            assert table.engine_reason == ""
            assert table.settings.get("engine", "auto") == of_p
            assert table.settings["tau_tab"] == 1.0e-4
    other = found["python", "python"]
    for table in found.values():
        assert table.starts == other.starts
        assert abs(table.value(MM) - other.value(MM)) <= 2.0 * other.accuracy * abs(other.value(MM))
    # the C++ cannot be used
    def absent():
        raise RuntimeError("no module here")

    with monkeypatch.context() as patch:
        patch.setattr(_native, "_module", absent)
        for what, make in makers.items():
            made = make()
            assert made[0].engine_reason.startswith(what)
            for table in made:
                assert table.engine == "python" and "engine" not in table.settings
                assert table.engine_reason.endswith("): no module here")
                assert repr(H) in table.engine_reason
            with pytest.raises(ValueError, match=r"table .*\): no module here"):
                make(engine="native")
        assert swept().engine_reason.startswith("kernel table g_a_xx")
    # "python" leaves the module alone
    with monkeypatch.context() as patch:
        patch.setattr(_native, "_module", fail("_native._module"))
        patch.setattr(_native, "driver_values", fail("_native.driver_values"))
        patch.setitem(sys.modules, "pymom_native", types.ModuleType("pymom_native"))
        for make in makers.values():
            for table in make(engine="python"):
                assert (table.engine, table.engine_reason) == ("python", "")


def test_AD_145a_engine_options(monkeypatch):
    """`engine` among the table options of the sweep, the calibrations and `refine_circuit`: a
    ValueError before any table is made; in their own argument the usual check of the word."""
    band = functools.partial(deembed.calibrate_band, small_circuit()[2], SP, (2.0e9,), f_max=5.0e9)
    calls = (swept, calibrated, refined, lambda **options: band(**options))
    for call in calls:
        for word in ("auto", "native", "python"):
            with pytest.raises(ValueError, match="engine"):
                call(table_options={**COARSE, "engine": word})
        with pytest.raises(ValueError, match="engine must be one of"):
            call(engine="c++")
    monkeypatch.setattr(refine.circuit, "mesh_circuit", fail("mesh_circuit"))
    with pytest.raises(ValueError, match="engine"):  # before anything is meshed
        refined(table_options={"engine": "auto"})


def given_up_at(monkeypatch, wanted):
    """`_native.driver_values` gives up ("tail") at the places `wanted` of all distances asked for,
    counted from 0; returns the list of those distances."""
    original, count, given = _native.driver_values, [0], []

    def driver_values(stack, omega, kernel, rho, **options):
        out = original(stack, omega, kernel, rho, **options)
        for n, one in enumerate(rho):
            if count[0] in wanted:
                out[n] = "tail"
                given.append(one)
            count[0] += 1
        return out

    monkeypatch.setattr(_native, "driver_values", driver_values)
    return given


@pytest.mark.parametrize("engine", ["auto", "native"])
def test_AD_145a_engine_gives_up(monkeypatch, engine):
    """Where the C++ gives up, the value is Python's, to the last bit, and the others stay;
    `engine` "python" with the number, the first distance and the name of the `Failure`, also with
    "native". If Python fails too, its message."""
    plain = one_table(engine=engine)
    with monkeypatch.context() as patch:
        given, asked = given_up_at(patch, (3, 5)), []
        regular = greens.regular_k_phi

        def recorded(stack, omega, rho, z, **driver):
            asked.append(rho)
            return regular(stack, omega, rho, z, **driver)

        patch.setattr(greens, "regular_k_phi", recorded)
        table = one_table(engine=engine)
    assert asked == given and len(given) == 2
    assert table.engine == "python" and table.engine_reason == (
        f"kernel table k_phi ({H!r} | {H!r}): the C++ gave up at 2 of {plain.driver_calls} "
        f"distances, first at rho = {given[0]!r} m (tail)")
    assert table.driver_calls == plain.driver_calls and table.starts == plain.starts
    assert table.value(MM) == pytest.approx(plain.value(MM), rel=1.0e-12)
    with monkeypatch.context() as patch:  # rho = 0 has its own request
        given_up_at(patch, (0,))
        table = one_table(engine=engine)
    assert table.f_zero == greens.regular_k_phi(SP, W0, 0.0, H).value
    assert "first at rho = 0.0 m (tail)" in table.engine_reason
    with monkeypatch.context() as patch:  # a port table
        given = given_up_at(patch, (7,))
        table = port_table(engine=engine)
    assert table.engine_reason == (
        f"port table p_phi (0.0, {H!r} | {H + 0.5 * MM!r}): the C++ gave up at 1 of "
        f"{table.driver_calls} distances, first at rho = {given[0]!r} m (tail)")
    # Python fails too
    few = {"path_options": {"m_max": 2}}
    inherits = dataclasses.replace(plain, settings={**plain.settings, **few})
    for make in (functools.partial(one_table, **few), functools.partial(port_table, **few),
                 functools.partial(port_table, inherits),
                 functools.partial(one_table, path_options={"m_max": 2**60, "tau": 0.0})):
        with pytest.raises(ValueError) as expected:
            make(engine="python")
        with pytest.raises(ValueError) as found:
            make(engine=engine)
        assert str(found.value) == str(expected.value)


def test_AD_145a_engine_retry(monkeypatch):
    """The tables ask the C++ for the retry (D25) between two levels only, as Python does. (Where a
    value needs it, rho = 0, which has no retry, fails too, so no finished table shows it.)"""
    asked, values = [], _native.driver_values

    def recorded(stack, omega, kernel, rhos, **options):
        asked.append((kernel, options["zeta"], options["retry"]))
        return values(stack, omega, kernel, rhos, **options)

    monkeypatch.setattr(_native, "driver_values", recorded)
    far = {"rho_max": 2.0 * MM, **COARSE}
    for level, zeta in ((H, 0.0), (UPPER, UPPER - H)):
        asked.clear()
        _, k_phi = tables._kernel_tables(COVER, W0, H, level, **far)
        if level == H:
            ports.voltage_kernel_table(COVER, W0, 0.0, H, level, 2.0 * MM, k_table=k_phi)
        else:
            ports.voltage_kernel_table(COVER, W0, 0.0, H, level, **far)
        assert {one[0] for one in asked} == {"g_a_xx", "k_phi", "p_phi"}
        assert {one[1:] for one in asked} == {(zeta, zeta > 0.0)}


def reasons_of(monkeypatch, *numbers):
    """`_native.why_no_values` gives "reason n" at its calls n of `numbers` (from 1) only; returns
    the list of the calls."""
    calls = []

    def why_no_values(stack):
        calls.append(None)
        return f"reason {len(calls)}" if len(calls) in numbers else None

    monkeypatch.setattr(_native, "why_no_values", why_no_values)
    return calls


def test_AD_145a_engine_reason(monkeypatch):
    """The reason of a table reaches the sweep and the calibration, from every table of it, whose
    matrices are all of the C++; "native" raises it."""
    calls = reasons_of(monkeypatch)
    assert swept().engine == "native"
    tables_each = len(calls) // 2
    assert tables_each == 3  # G^A and K^Phi, one port table; two frequencies
    for number in range(1, 7):
        reasons_of(monkeypatch, number)
        result = swept()
        assert result.engine == "python" and result.engine_reason.endswith(f": reason {number}")
        assert result.engine_reason.startswith(("kernel table", "port table"))
    for number in (3, 5):  # a port table, a kernel table
        reasons_of(monkeypatch, number)
        smart = swept(method="smart", freqs=tuple(np.linspace(2.0e9, 3.0e9, 12)))
        assert smart.method_used == "smart" and smart.engine == "python"
        assert smart.engine_reason.endswith(f": reason {number}")
        assert smart.engine_reason.startswith("port table" if number == 3 else "kernel table")
    calls = reasons_of(monkeypatch)
    assert calibrated().engine == "native"
    assert len(calls) == 2 * tables_each  # the scale check, the frequency
    for number in range(1, 7):
        reasons_of(monkeypatch, number)
        result = calibrated()
        assert result.engine == "python" and result.engine_reason.endswith(f": reason {number}")
    for call in (swept, calibrated, refined):
        reasons_of(monkeypatch, 2)
        with pytest.raises(ValueError, match="table .*: reason 2"):
            call(engine="native")


def test_AD_145a_engine_refined(monkeypatch):
    """A calibration in which the C++ gives up at a distance says so in `reported` of the
    refinement, the sweep of the step stays "native"; without that no report names the C++."""
    def said(result):
        return [text for text in result.reported if "the C++" in text]

    assert said(refined()) == []
    band = deembed.calibrate_band

    def calibrate_band(*args, **options):
        with monkeypatch.context() as patch:
            given_up_at(patch, (3,))
            return band(*args, **options)

    monkeypatch.setattr(deembed, "calibrate_band", calibrate_band)
    result = refined()
    assert {one.sweep.engine for one in result.steps} == {"native"}
    texts = said(result)
    assert len(texts) == len(result.steps)
    for number, text in enumerate(texts, 1):
        assert text.startswith(f"step {number}: calibration: kernel table ")
        assert "the C++ gave up at 1 of " in text


def test_AD_145a_engine_large_board(monkeypatch):
    """The sweep of a large board passes `engine` on to its tables and reports theirs; its matrices
    stay in the C++."""
    monkeypatch.setattr(sweep, "LARGE_FROM", 2)
    assert (swept().engine, swept().engine_reason, swept().matrices > 0) == ("native", "", True)
    calls = reasons_of(monkeypatch)
    swept()
    count = len(calls)
    kinds = set()
    for number in range(1, count + 1):
        reasons_of(monkeypatch, number)
        result = swept()
        assert result.matrices > 0 and result.engine == "python"
        assert result.engine_reason.endswith(f": reason {number}")
        kinds.add(result.engine_reason[:10])
        reasons_of(monkeypatch, number)
        with pytest.raises(ValueError, match=f"table .*: reason {number}$"):
            swept(engine="native")
    assert kinds == {"kernel tab", "port table"}


def test_AD_153a_table_engines():
    """S by tables of both ways within 1e-9: a hairpin resonator at 2.45 GHz, and a line below a
    patch on a second level under a `pec` cover, also at 1 MHz, where the tables between the two
    levels did not converge before WP-10d-1."""
    hairpin = [(0.0, 0.0, 1.6, 14.0), (1.6, 12.4, 1.6, 1.6), (3.2, 0.0, 1.6, 14.0)]
    ends = [LineEnd(x * MM, 0.0, H, 0.0) for x in (0.8, 4.0)]
    line = [(0.0, 0.0, 9.6, 1.6)]
    patch = [(3.2, 0.0, 3.2, 3.2)]
    line_ends = [LineEnd(x * MM, 0.8 * MM, H, 0.0) for x in (0.0, 9.6)]
    circuits = {
        "hairpin": (SP, [(hairpin, H)], ends, (2.0e9, 2.45e9)),
        "covered": (COVER, [(line, H), (patch, UPPER)], line_ends, (1.0e6, 2.45e9)),
    }
    for name, (stack, levels, ports_of, freqs) in circuits.items():
        metal = [([(x * MM, y * MM), ((x + w) * MM, y * MM), ((x + w) * MM, (y + h) * MM),
                   (x * MM, (y + h) * MM)], z) for rects, z in levels for x, y, w, h in rects]
        meshed = mesh_circuit(metal, ports_of, stack, 5.0e9, 1.6 * MM, 0)
        assert len({cell[4] for cell in meshed.mesh.cells}) == len(levels)
        found = [sweep.frequency_sweep(meshed.mesh, meshed.ports, stack, freqs, method="all",
                                       engine=engine) for engine in ("python", "auto")]
        assert [(one.engine, one.engine_reason) for one in found] == [("python", ""),
                                                                      ("native", "")]
        difference = float(np.max(np.abs(found[0].s - found[1].s)))
        log("test_AD_153a_table_engines", case=name, N=len(meshed.mesh.rooftops),
            difference=difference, transmission=abs(found[1].s[:, 1, 0]).tolist())
        assert np.all(np.isfinite(found[1].s)) and difference <= S_LIMIT
