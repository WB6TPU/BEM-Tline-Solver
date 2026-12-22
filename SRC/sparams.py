# sparams.py
# 2026-11-28  Version 1.12.0
#
# Developed by Ray Anderson WB6TPU with assistance from Claude.ai
# wb6tpu@gmail.com
#
#
#     Copyright (C) 2026  Raymond E. Anderson
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
sparams.py
==========

RLGC(f) -> S-parameters for a uniform transmission line, with Touchstone
file output. This is the generalization, to an arbitrary number of signal
conductors, of the well-known single-line result

    Z(w) = R + jwL                series impedance per unit length
    Y(w) = G + jwC                shunt admittance per unit length
    gamma = sqrt(Z*Y)             propagation constant  [1/m]  (Re >= 0)
    Zc    = sqrt(Z/Y)             characteristic impedance [ohm]
    S11 = S22 = q*(1-e^-2gl)/D,  S21 = S12 = 2*e^-gl/D        (uniform line
    D = (1+p)+(1-p)*e^-2gl,  p=(Zc/Z0+Z0/Zc)/2,  q=(Zc/Z0-Z0/Zc)/2   of length l)

For one signal conductor (plus its ground/shield return) R, L, G, C are
plain numbers and the formulas above apply directly, giving a standard
2-port. The BEM solver here also produces *matrix* R, L, G, C for coupled
(differential) presets with n signal conductors -- in that case Z and Y are
n x n matrices and the line is a uniform 2n-port (n "near end" + n "far
end" terminals, each referenced to the shared ground/shield). The exact
matrix generalization used below:

    Z(w) = R(w) + jwL,  Y(w) = G(w) + jwC          (n x n)
    M = [[0, -Z], [-Y, 0]]                          (2n x 2n)
    ABCD = expm(-M * length)                        (2n x 2n chain matrix)

is the direct telegrapher's-equation state-space solution (d/dz [V;I] =
M[V;I]); for n=1 it reduces -- provably, see validate_sparams.py -- to
exactly the scalar cosh/sinh ABCD matrix [[cosh(gl), Zc sinh(gl)],
[sinh(gl)/Zc, cosh(gl)]] used above, just computed via a different (but
algebraically identical) route. The chain matrix is then converted to a
2n-port impedance matrix and from there to S-parameters by the standard
network-theory formulas (see _abcd_blocks_to_z / _z_to_s below).

Port numbering: for n signal conductors, the resulting 2n-port has ports
1..n = each conductor's near end (z=0) and ports n+1..2n = each conductor's
far end (z=length), in the same conductor order both times (so port k and
port n+k are the two ends of the same physical conductor). This is recorded
in the Touchstone file's header comments. For n=1 this is an ordinary 2-port
line (.s2p); for n=2 (a coupled/differential pair) it is a 4-port (.s4p).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from bem_core import APP_NAME, APP_VERSION, APP_DATE
import scipy.linalg as sla

LENGTH_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "in": 0.0254, "mils": 2.54e-5}
FREQ_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
TOUCHSTONE_FREQ_UNITS = {"Hz": "HZ", "kHz": "KHZ", "MHz": "MHZ", "GHz": "GHZ"}


def make_frequencies(f_start, f_stop, n_points, log=False):
    """Build a sweep vector [Hz]."""
    f_start, f_stop = float(f_start), float(f_stop)
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError("Number of points must be at least 1.")
    if f_start <= 0:
        raise ValueError("Start frequency must be greater than zero.")
    if f_stop < f_start:
        raise ValueError("Stop frequency must be >= start frequency.")
    if n_points == 1 or f_stop == f_start:
        return np.array([f_start])
    if log:
        return np.logspace(np.log10(f_start), np.log10(f_stop), n_points)
    return np.linspace(f_start, f_stop, n_points)


# --------------------------------------------------------------------------
# Core model: RLGC(f) [+ length] -> S-parameters
# --------------------------------------------------------------------------
def _abcd_blocks_to_s(A, B, C, D, z0):
    """n-port-pair ABCD blocks (each n x n, standard "I2 flows out of the
    network" convention) -> the 2n-port scattering matrix at a single real
    reference impedance z0, via a direct wave-variable derivation (see the
    module docstring and validate_sparams.py).

    This intentionally does NOT go through an intermediate Z-parameter
    matrix: that route requires inverting the ABCD "C" block, which is
    exactly singular at every half-wavelength resonance of a (near-)
    lossless line (sin(beta*l) = 0) -- a condition any real frequency
    sweep will often cross. The formula here inverts
        Q = z0*A + z0^2*C + B + z0*D
    instead, which stays well-conditioned there (validated numerically in
    validate_sparams.py against both the closed-form scalar formula, at
    and away from such resonances, and against passivity/reciprocity).
    """
    n = A.shape[0]
    P = z0 * A + (z0 ** 2) * C - B - z0 * D
    Q = z0 * A + (z0 ** 2) * C + B + z0 * D
    R1 = z0 * A - (z0 ** 2) * C - B + z0 * D
    R2 = z0 * A - (z0 ** 2) * C + B - z0 * D
    Qinv = np.linalg.inv(Q)

    S11 = R2 @ Qinv
    S12 = (R1 - R2 @ Qinv @ P) / (2.0 * z0)
    S21 = 2.0 * z0 * Qinv
    S22 = -Qinv @ P

    S = np.zeros((2 * n, 2 * n), dtype=complex)
    S[:n, :n] = S11
    S[:n, n:] = S12
    S[n:, :n] = S21
    S[n:, n:] = S22
    return S


def line_sparameters(freqs_hz, R, L, G, C, length_m, z0=50.0, L_int=None):
    """Exact 2n-port S-parameters of a uniform length of transmission line.

    R, G may be either (n, n) [frequency-independent] or (nf, n, n) arrays
    aligned with freqs_hz (e.g. from bem_core.compute_rlgc_vs_freq, which
    captures skin-effect/dielectric-loss dispersion). L, C are (n, n) --
    the external inductance and the capacitance, frequency-independent in
    this solver's quasi-TEM model; L_int (optional, (n, n) or (nf, n, n))
    is the conductors' internal (skin-effect) inductance, added to L.

    Returns an (nf, 2n, 2n) complex array.
    """
    freqs_hz = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    L = np.asarray(L, dtype=float)
    C = np.asarray(C, dtype=float)
    n = L.shape[0]
    nf = freqs_hz.size
    if length_m <= 0:
        raise ValueError("Line length must be greater than zero.")
    if z0 <= 0:
        raise ValueError("Reference impedance must be greater than zero.")

    R_arr = np.broadcast_to(np.asarray(R, dtype=float), (nf, n, n))
    G_arr = np.broadcast_to(np.asarray(G, dtype=float), (nf, n, n))
    L_arr = L[None, :, :] + (0.0 if L_int is None else
                             np.broadcast_to(np.asarray(L_int, dtype=float), (nf, n, n)))
    L_arr = np.broadcast_to(L_arr, (nf, n, n))

    s = np.empty((nf, 2 * n, 2 * n), dtype=complex)
    zeros_n = np.zeros((n, n))
    for k in range(nf):
        omega = 2.0 * np.pi * freqs_hz[k]
        Z = R_arr[k] + 1j * omega * L_arr[k]
        Y = G_arr[k] + 1j * omega * C
        M = np.block([[zeros_n, -Z], [-Y, zeros_n]])
        ABCD = sla.expm(-M * length_m)
        A, B = ABCD[:n, :n], ABCD[:n, n:]
        Cb, D = ABCD[n:, :n], ABCD[n:, n:]
        s[k] = _abcd_blocks_to_s(A, B, Cb, D, z0)
    return s


@dataclass
class SParamResult:
    freq_hz: np.ndarray       # (nf,)
    s: np.ndarray             # (nf, n_ports, n_ports) complex
    n_ports: int
    n_conductors: int
    names: List[str]          # per-conductor names (length n_conductors)
    length_m: float
    z0: float


def compute_sparams_from_rlgc(freqs_hz, R, L, G, C, names, length_m, z0=50.0,
                              L_int=None) -> SParamResult:
    s = line_sparameters(freqs_hz, R, L, G, C, length_m, z0=z0, L_int=L_int)
    n = L.shape[0]
    return SParamResult(freq_hz=np.atleast_1d(np.asarray(freqs_hz, dtype=float)), s=s,
                         n_ports=2 * n, n_conductors=n, names=list(names),
                         length_m=length_m, z0=z0)


# --------------------------------------------------------------------------
# Touchstone output
# --------------------------------------------------------------------------
def format_touchstone(f_hz, s, z0=50.0, freq_unit="GHz", fmt="MA", comments=()):
    """Render a Touchstone v1.x file as a string for an N-port S array of
    shape (nf, N, N). N=2 uses the historical 2-port column order
    (S11 S21 S12 S22); N>=3 (incl. N=4 for a coupled-pair 4-port) uses the
    standard row-major format with one line per source port per frequency
    (continuation lines, matching the Touchstone >=3-port convention)."""
    if freq_unit not in TOUCHSTONE_FREQ_UNITS:
        raise ValueError("Unknown frequency unit: %r" % (freq_unit,))
    fmt = fmt.upper()
    if fmt not in ("MA", "DB", "RI"):
        raise ValueError("Format must be MA, DB or RI.")

    s = np.asarray(s)
    nf, N, N2 = s.shape
    if N != N2:
        raise ValueError("S array must be square per frequency point.")
    scale = FREQ_UNITS[freq_unit]
    lines = []
    for c in comments:
        for sub in str(c).splitlines():
            lines.append("! " + sub)
    lines.append("# %s S %s R %g" % (TOUCHSTONE_FREQ_UNITS[freq_unit], fmt, z0))

    def one_value(v):
        if fmt == "RI":
            return "%18.11g %18.11g" % (v.real, v.imag)
        mag = abs(v)
        if fmt == "DB":
            a = 20.0 * math.log10(mag) if mag > 0 else -999.0
        else:
            a = mag
        b = math.degrees(math.atan2(v.imag, v.real))
        return "%18.11g %16.9f" % (a, b)

    if N == 2:
        head = {"MA": "mag ang(deg)", "DB": "dB ang(deg)", "RI": "real imag"}[fmt]
        lines.append("! freq[%s]  S11(%s)  S21(%s)  S12(%s)  S22(%s)"
                      % (freq_unit, head, head, head, head))
        order = ((0, 0), (1, 0), (0, 1), (1, 1))     # S11 S21 S12 S22
        for k, f in enumerate(f_hz):
            parts = ["%-18.10g" % (f / scale)]
            for (i, j) in order:
                parts.append(one_value(s[k, i, j]))
            lines.append(" ".join(parts))
    else:
        for k, f in enumerate(f_hz):
            for i in range(N):
                row_vals = [one_value(s[k, i, j]) for j in range(N)]
                if i == 0:
                    lines.append(" ".join(["%-18.10g" % (f / scale)] + row_vals))
                else:
                    lines.append(" ".join([" " * 18] + row_vals))
    return "\n".join(lines) + "\n"


def model_comments(result: SParamResult, model_label, sweep_kind):
    n = result.n_conductors
    lines = [
        "Touchstone S-parameters generated by the %s v%s (%s)" % (APP_NAME, APP_VERSION,
                                                                     APP_DATE),
        "Uniform %d-conductor transmission line, %d-port" % (n, result.n_ports),
        "",
        "Source: %s" % model_label,
        "Length = %.6g m   Reference impedance Z0 = %g ohm" % (result.length_m, result.z0),
        "",
    ]
    if n == 1:
        lines.append("Conductor: %s" % result.names[0])
        lines.append("Port 1 = near end, port 2 = far end")
    else:
        lines.append("Conductors (near end = ports 1..%d, far end = ports %d..%d, "
                      "same order both times):" % (n, n + 1, 2 * n))
        for i, nm in enumerate(result.names):
            lines.append("  conductor %d (%s): near-end port %d, far-end port %d"
                          % (i + 1, nm, i + 1, n + i + 1))
    lines.append("")
    lines.append("Sweep: %.6g Hz to %.6g Hz, %d points, %s"
                  % (result.freq_hz[0], result.freq_hz[-1], len(result.freq_hz), sweep_kind))
    return lines


def write_touchstone(path, f_hz, s, z0=50.0, freq_unit="GHz", fmt="MA", comments=()):
    text = format_touchstone(f_hz, s, z0, freq_unit, fmt, comments)
    with open(path, "w") as fh:
        fh.write(text)
    return path


def touchstone_extension(n_ports):
    return ".s%dp" % n_ports


# --------------------------------------------------------------------------
# Derived-quantity summary (single-conductor case: classical alpha/beta/Zc;
# multi-conductor case: per-mode propagation constants, which are always
# well defined even though a single scalar Zc is not).
# --------------------------------------------------------------------------
def line_quantities_at(R, L, G, C, f_hz, L_int=None):
    """R, L, G, C (and the optional internal inductance L_int, added to L):
    (n, n) arrays at frequency f_hz [Hz]. Returns a dict of
    per-mode propagation constants (gamma_k = sqrt(eig(Z Y))) plus, for the
    n=1 case only, the classical Zc/alpha/beta/vp/eps_eff/wavelength."""
    n = L.shape[0]
    omega = 2.0 * np.pi * f_hz
    if L_int is not None:
        L = np.asarray(L, dtype=float) + np.asarray(L_int, dtype=float)
    Z = np.asarray(R, dtype=float) + 1j * omega * L
    Y = np.asarray(G, dtype=float) + 1j * omega * C
    eigvals = np.linalg.eigvals(Z @ Y)
    gammas = np.sqrt(eigvals)
    gammas = np.where(gammas.real < 0, -gammas, gammas)
    out = {"f": f_hz, "n_conductors": n, "modal_gamma": gammas}
    if n == 1:
        z, y = Z[0, 0], Y[0, 0]
        gamma = np.sqrt(z * y)
        if gamma.real < 0:
            gamma = -gamma
        Zc = np.sqrt(z / y)
        if Zc.real < 0:
            Zc = -Zc
        alpha, beta = gamma.real, gamma.imag
        vp = omega / beta if beta > 0 else float("inf")
        lam = 2.0 * np.pi / beta if beta > 0 else float("inf")
        out.update({
            "Zc": Zc, "gamma": gamma,
            "alpha_np_m": alpha, "alpha_db_m": alpha * 8.685889638065035,
            "beta_rad_m": beta, "vp": vp,
            "eps_eff": (1.0 / (vp * np.sqrt(1.25663706212e-6 * 8.8541878128e-12))) ** 2
                       if vp > 0 and np.isfinite(vp) else float("nan"),
            "wavelength": lam,
        })
    return out


def derived_summary(R, L, G, C, f_hz, length_m, L_int=None):
    d = line_quantities_at(R, L, G, C, f_hz, L_int=L_int)
    lines = ["Derived line quantities at %.6g Hz:" % f_hz]
    if d["n_conductors"] == 1:
        lines.append("  Zc (R + jX)        %.4f %+.4fj ohm" % (d["Zc"].real, d["Zc"].imag))
        lines.append("  alpha              %.6g dB/m  (%.6g Np/m)" % (d["alpha_db_m"], d["alpha_np_m"]))
        lines.append("  beta               %.6g rad/m" % d["beta_rad_m"])
        lines.append("  phase velocity     %.6g m/s" % d["vp"])
        lines.append("  eps_eff            %.5f" % d["eps_eff"])
        lines.append("  wavelength         %.6g m" % d["wavelength"])
        if np.isfinite(d["wavelength"]) and d["wavelength"] > 0:
            lines.append("  electrical length  %.4f deg  (%.4f lambda)"
                         % (math.degrees(d["beta_rad_m"] * length_m), length_m / d["wavelength"]))
        lines.append("  total loss         %.6g dB" % (d["alpha_db_m"] * length_m))
    else:
        modal = None
        if d["n_conductors"] == 2:
            modal = modal_quantities(R, L, G, C, f_hz, L_int=L_int)
        if modal is not None and modal.valid:
            lines.append(format_modal_summary(modal, indent="  "))
        else:
            lines.append("  (multiconductor line -- per-mode propagation constants shown;")
            lines.append("   a single scalar Zc is not well defined for this coupled line)")
            for k, g in enumerate(d["modal_gamma"]):
                alpha_db = g.real * 8.685889638065035
                lines.append("  mode %d:  gamma = %.6g %+.6gj /m   (alpha = %.6g dB/m, total %.6g dB)"
                             % (k + 1, g.real, g.imag, alpha_db, alpha_db * length_m))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Even/odd-mode (common/differential) quantities for a mirror-symmetric
# 2-conductor coupled pair.
#
# Any 2x2 matrix built from a mirror-symmetric coupled-line cross-section
# (the two signal conductors are geometrically identical and related by a
# reflection, e.g. this solver's Coupled Microstrip/CPW/Stripline presets)
# has the pattern [[a, b], [b, a]] -- equal self terms, equal (symmetric)
# mutual terms. Such a matrix is exactly diagonalized by the frequency-
# independent, geometry-independent eigenbasis common=[1,1]/differential=
# [1,-1], with eigenvalues a+b (common/even mode) and a-b (odd/differential
# mode). Since R, L, G, C each individually have this pattern, so do
# Z=R+jwL and Y=G+jwC, and the even/odd decomposition below is therefore
# *exact* (not an approximation), for both the lossless nominal impedance
# (from L, C alone) and the full complex, frequency-dependent Zc (from R,
# L, G, C) -- validated against the matrix-exponential S-parameters via
# the mixed-mode transform in validate_sparams.py.
# --------------------------------------------------------------------------
_MU0 = 4.0e-7 * math.pi
_EPS0 = 8.8541878128e-12
_C_LIGHT = 1.0 / math.sqrt(_MU0 * _EPS0)


def _is_symmetric_pair(L, C, R, G, tol=1e-6):
    """True if R, L, G, C (each (2,2), or (nf,2,2) for R/G) have the
    mirror-symmetric coupled-line pattern [[a,b],[b,a]] (equal self terms)
    needed for the even/odd decomposition below to be exact. Only the first
    frequency slice of R/G is checked -- any asymmetry is purely geometric
    (different conductor sizes/positions) and does not vary with frequency."""
    if L.shape != (2, 2) or C.shape != (2, 2):
        return False

    def diag_ok(M):
        M0 = M[0] if M.ndim == 3 else M
        if M0.shape != (2, 2):
            return False
        denom = max(abs(M0[0, 0]), abs(M0[1, 1]), 1e-30)
        return abs(M0[0, 0] - M0[1, 1]) <= tol * denom

    return all(diag_ok(M) for M in (L, C, R, G))


def _even_odd(mat):
    """mat: (..., 2, 2) array with the symmetric pattern [[a,b],[b,a]].
    Returns (even, odd) = (a + b, a - b)."""
    a = mat[..., 0, 0]
    b = mat[..., 0, 1]
    return a + b, a - b


def _fix_principal_sign(v):
    """Flip the branch of a sqrt() result so Re >= 0 (the physical root for
    a passive line's gamma/Zc), elementwise over a complex array."""
    v = np.array(v, dtype=complex)
    neg = v.real < 0
    v[neg] = -v[neg]
    return v


@dataclass
class ModalResult:
    """Even/odd-mode (common/differential) quantities for a mirror-
    symmetric 2-conductor coupled line, over a frequency array.

    Z0_odd/Z0_even (the lossless nominal impedance, from L and C alone) and
    eps_eff_odd/eps_eff_even come out frequency-independent in this
    solver's quasi-TEM model (L, C don't depend on frequency); Zc_odd/
    Zc_even/gamma_odd/gamma_even vary across the sweep through R(f)/G(f)
    (skin effect / dielectric loss), exactly like the n=1 Zc.
    """
    valid: bool
    freq_hz: np.ndarray = None
    Z0_odd: float = float("nan")
    Z0_even: float = float("nan")
    eps_eff_odd: np.ndarray = None
    eps_eff_even: np.ndarray = None
    gamma_odd: np.ndarray = None
    gamma_even: np.ndarray = None
    Zc_odd: np.ndarray = None
    Zc_even: np.ndarray = None
    Z_diff: np.ndarray = None       # 2 * Zc_odd
    Z_common: np.ndarray = None     # Zc_even / 2


def modal_quantities(R, L, G, C, freqs_hz, L_int=None) -> ModalResult:
    """Even/odd-mode (common/differential) impedances and eps_eff for a
    mirror-symmetric 2-conductor coupled line, at one frequency or across a
    frequency array. R, G may be (2,2) [frequency-independent] or (nf,2,2)
    [e.g. bem_core.compute_rlgc_vs_freq's R/G, which capture skin-effect/
    dielectric-loss dispersion]; L, C are always (2,2); the optional
    internal inductance L_int ((2,2) or (nf,2,2)) is added to L in the lossy
    quantities (Zc, gamma), not in the lossless Z0_odd / Z0_even. Returns
    ModalResult(valid=False) if the pair isn't mirror-symmetric (e.g. two
    differently-sized signal conductors), where even/odd mode isn't exactly
    defined by this simple decomposition."""
    freqs_hz = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    nf = freqs_hz.size
    L = np.asarray(L, dtype=float)
    C = np.asarray(C, dtype=float)
    if L.shape != (2, 2) or C.shape != (2, 2):
        return ModalResult(valid=False)
    R_arr = np.broadcast_to(np.asarray(R, dtype=float), (nf, 2, 2))
    G_arr = np.broadcast_to(np.asarray(G, dtype=float), (nf, 2, 2))
    if not _is_symmetric_pair(L, C, R_arr, G_arr):
        return ModalResult(valid=False)

    L_even, L_odd = _even_odd(L)
    C_even, C_odd = _even_odd(C)
    Z0_odd = float(np.sqrt(L_odd / max(C_odd, 1e-30)))
    Z0_even = float(np.sqrt(L_even / max(C_even, 1e-30)))

    omega = 2.0 * np.pi * freqs_hz                                  # (nf,)
    L_arr = L[None, :, :] + (0.0 if L_int is None else
                             np.broadcast_to(np.asarray(L_int, dtype=float), (nf, 2, 2)))
    Z = R_arr + 1j * omega[:, None, None] * L_arr                    # (nf,2,2)
    Y = G_arr + 1j * omega[:, None, None] * C[None, :, :]
    Z_even, Z_odd = _even_odd(Z)                                     # (nf,)
    Y_even, Y_odd = _even_odd(Y)

    gamma_odd = _fix_principal_sign(np.sqrt(Z_odd * Y_odd))
    gamma_even = _fix_principal_sign(np.sqrt(Z_even * Y_even))
    Zc_odd = _fix_principal_sign(np.sqrt(Z_odd / Y_odd))
    Zc_even = _fix_principal_sign(np.sqrt(Z_even / Y_even))

    def eps_eff_from_beta(beta):
        with np.errstate(divide='ignore', invalid='ignore'):
            vp = np.where(beta > 0, omega / np.where(beta > 0, beta, 1.0), np.inf)
        return np.where((beta > 0) & np.isfinite(vp), (_C_LIGHT / np.maximum(vp, 1e-300)) ** 2,
                         np.nan)

    eps_eff_odd = eps_eff_from_beta(gamma_odd.imag)
    eps_eff_even = eps_eff_from_beta(gamma_even.imag)

    return ModalResult(valid=True, freq_hz=freqs_hz, Z0_odd=Z0_odd, Z0_even=Z0_even,
                        eps_eff_odd=eps_eff_odd, eps_eff_even=eps_eff_even,
                        gamma_odd=gamma_odd, gamma_even=gamma_even,
                        Zc_odd=Zc_odd, Zc_even=Zc_even,
                        Z_diff=2.0 * Zc_odd, Z_common=Zc_even / 2.0)


def _fmt_complex_ohm(v):
    return "%.4f %+.4fj" % (v.real, v.imag)


def format_modal_summary(modal: ModalResult, indent="") -> str:
    """Human-readable differential/common-mode and odd/even-mode impedance
    report, in the spirit of the sample output from another RLGC-to-S
    tool: single values for the frequency-independent lossless Z0/eps_eff,
    and a "value at f_start -- value at f_stop" range for the
    frequency-dependent complex Zc (over whatever frequency array `modal`
    was evaluated at; a single frequency collapses the range to one value)."""
    if not modal.valid:
        return ""
    nf = modal.freq_hz.size

    def rng_c(vals):
        if nf == 1:
            return _fmt_complex_ohm(vals[0]) + " ohm"
        return "%s  -  %s ohm" % (_fmt_complex_ohm(vals[0]), _fmt_complex_ohm(vals[-1]))

    def rng_r(vals, fmt="%.5g"):
        v0, v1 = float(vals[0]), float(vals[-1])
        if nf == 1 or v0 == v1:
            return fmt % v0
        return (fmt + "  -  " + fmt) % (v0, v1)

    lines = []
    lines.append(indent + "Differential/common-mode and odd/even modal impedances "
                          "(exact for this mirror-symmetric pair):")
    lines.append(indent + "  Differential impedance Z_diff   = %s   (2 x Zc_odd)"
                 % rng_c(modal.Z_diff))
    lines.append(indent + "  Common-mode impedance  Z_common = %s   (Zc_even / 2)"
                 % rng_c(modal.Z_common))
    lines.append(indent + "  Odd-mode  (differential) Z0 = %.4f ohm   (lossless, sqrt(L_odd/C_odd))"
                 % modal.Z0_odd)
    lines.append(indent + "  Even-mode (common)       Z0 = %.4f ohm   (lossless, sqrt(L_even/C_even))"
                 % modal.Z0_even)
    lines.append(indent + "  Odd-mode  Zc (R + jX) = %s" % rng_c(modal.Zc_odd))
    lines.append(indent + "  Even-mode Zc (R + jX) = %s" % rng_c(modal.Zc_even))
    lines.append(indent + "  eps_eff odd  = %s" % rng_r(modal.eps_eff_odd))
    lines.append(indent + "  eps_eff even = %s" % rng_r(modal.eps_eff_even))
    if nf > 1:
        lines.append(indent + "  (ranges show value at %.6g Hz -- value at %.6g Hz; eps_eff/Z0 are "
                               "frequency-independent in this solver's quasi-TEM model)"
                     % (modal.freq_hz[0], modal.freq_hz[-1]))
    return "\n".join(lines)
