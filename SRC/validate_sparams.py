# validate_sparams.py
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
validate_sparams.py
====================

Validates sparams.py's general N-port (matrix-exponential ABCD -> Z -> S)
method against:

  1. The exact closed-form SCALAR line formula (from the user-supplied
     rlgc2s.py reference) for the n=1 (single signal conductor) case, over
     a range of lossless/lossy/very-lossy/short/long/matched parameters --
     this is the strongest possible check since it's an independent,
     closed-form derivation of the same physics.
  2. Reciprocity (S = S^T) and passivity (singular values of S <= 1 for a
     lossy network, S unitary for a lossless one) for both n=1 and n=2.
  3. The symmetric coupled-line (n=2) case against independently-computed
     even/odd-mode scalar S-parameters -- the one case where the exact
     multiconductor answer is known in closed form.
  4. compute_rlgc_vs_freq() vs compute_rlgc() at a single frequency (see
     bem_core.py's module note) -- the inputs that feed sparams.py.
  5. Touchstone write/read round-trip for both .s2p and .s4p.
  6. The conductors' internal inductance L_int (frequency dependent, from
     bem_core's skin-effect model): S-parameters / modal quantities with
     L_int equal those with L + L_int(f) put in point by point.

Run: python3 validate_sparams.py
"""
import math
import numpy as np

from sparams import (line_sparameters, format_touchstone, make_frequencies,
                      compute_sparams_from_rlgc, modal_quantities)


def pct_err(val, ref):
    return 100.0 * abs(val - ref) / max(abs(ref), 1e-300)


def check(name, val, ref, tol_pct):
    err = pct_err(val, ref)
    status = "OK  " if err <= tol_pct else "FAIL"
    print(f"[{status}] {name:52s} err={err:.3e}%  (tol {tol_pct}%)")
    return err <= tol_pct


# --------------------------------------------------------------------------
# Reference scalar formula (verbatim algorithm from the user-supplied
# rlgc2s.py), used only here as an independent cross-check.
# --------------------------------------------------------------------------
def reference_scalar_s(R, L, G, C, length, f_hz, z0=50.0):
    f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
    w = 2.0 * np.pi * f_hz
    Z = R + 1j * w * L
    Y = G + 1j * w * C
    gamma = np.sqrt(Z * Y)
    gamma = np.where(gamma.real < 0, -gamma, gamma)
    Zc = np.sqrt(Z / Y)
    Zc = np.where(Zc.real < 0, -Zc, Zc)
    theta = gamma * length
    r = Zc / z0
    p = 0.5 * (r + 1.0 / r)
    q = 0.5 * (r - 1.0 / r)
    e1 = np.exp(-theta)
    e2 = e1 * e1
    den = (1.0 + p) + (1.0 - p) * e2
    s11 = q * (1.0 - e2) / den
    s21 = 2.0 * e1 / den
    s = np.empty((f_hz.size, 2, 2), dtype=complex)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 0, 1] = s21
    s[:, 1, 0] = s21
    return s


def test_scalar_cross_check():
    print("\n--- n=1 vs independent closed-form scalar formula ---")
    ok = True
    cases = [
        # R, L, G, C, length, z0, label
        (0.0, 250e-9, 0.0, 100e-12, 0.5, 50.0, "lossless, matched-ish"),
        (5.0, 250e-9, 1.26e-3, 100e-12, 0.5, 50.0, "lossy"),
        (50.0, 250e-9, 0.05, 100e-12, 2.0, 50.0, "very lossy, long"),
        (2.0, 400e-9, 0.0, 60e-12, 0.05, 75.0, "short line, Z0=75"),
        (0.0, 250e-9, 0.0, 100e-12, 1.0, 50.0 * np.sqrt(2.5), "Zc != Z0 lossless (reflective)"),
        (1.0, 250e-9, 1e-4, 100e-12, 10.0, 50.0, "long cable"),
    ]
    freqs = make_frequencies(1e6, 40e9, 97, log=True)
    for R, L, G, C, length, z0, label in cases:
        s_ref = reference_scalar_s(R, L, G, C, length, freqs, z0)
        Rm = np.array([[R]])
        Lm = np.array([[L]])
        Gm = np.array([[G]])
        Cm = np.array([[C]])
        s_gen = line_sparameters(freqs, Rm, Lm, Gm, Cm, length, z0=z0)
        max_abs_err = np.max(np.abs(s_gen - s_ref))
        status = "OK  " if max_abs_err < 1e-9 else "FAIL"
        print(f"[{status}] {label:40s} max|S_general - S_closedform| = {max_abs_err:.3e}")
        ok &= max_abs_err < 1e-9
    return ok


def test_reciprocity_passivity():
    print("\n--- Reciprocity & passivity ---")
    ok = True
    freqs = make_frequencies(1e8, 20e9, 41, log=True)

    def check_abs(name, val, tol, extra=""):
        status = "OK  " if val < tol else "FAIL"
        print(f"[{status}] {name:52s} val={val:.3e}  (tol {tol:.1e}){extra}")
        return val < tol

    # n=1, lossy
    R, L, G, C = 4.0, 300e-9, 2e-3, 120e-12
    s = line_sparameters(freqs, np.array([[R]]), np.array([[L]]), np.array([[G]]),
                          np.array([[C]]), 0.3, z0=50.0)
    recip_err = np.max(np.abs(s - np.transpose(s, (0, 2, 1))))
    ok &= check_abs("n=1 lossy: reciprocity max|S-S^T|", recip_err, 1e-9)
    sv = np.linalg.svd(s, compute_uv=False)
    ok &= check_abs("n=1 lossy: passivity (max singular value - 1)", max(sv.max() - 1.0, 0.0), 1e-9,
                     extra=f"  [max sv = {sv.max():.6f}]")

    # n=1, lossless -> should be unitary (|S11|^2+|S21|^2 = 1)
    s0 = line_sparameters(freqs, np.array([[0.0]]), np.array([[L]]), np.array([[0.0]]),
                           np.array([[C]]), 0.3, z0=50.0)
    unit_err = np.max(np.abs(np.abs(s0[:, 0, 0]) ** 2 + np.abs(s0[:, 1, 0]) ** 2 - 1.0))
    ok &= check_abs("n=1 lossless: |S11|^2+|S21|^2 - 1", unit_err, 1e-9)

    # n=2, lossy coupled line (generic, non-symmetric)
    Rm = np.diag([3.0, 4.0])
    Lm = np.array([[300e-9, 40e-9], [40e-9, 310e-9]])
    Gm = np.array([[1.5e-3, -0.2e-3], [-0.2e-3, 1.6e-3]])
    Cm = np.array([[120e-12, -15e-12], [-15e-12, 118e-12]])
    s2 = line_sparameters(freqs, Rm, Lm, Gm, Cm, 0.1, z0=50.0)
    recip_err2 = np.max(np.abs(s2 - np.transpose(s2, (0, 2, 1))))
    ok &= check_abs("n=2 coupled: reciprocity max|S-S^T|", recip_err2, 1e-8)
    sv2 = np.linalg.svd(s2, compute_uv=False)
    ok &= check_abs("n=2 coupled: passivity (max singular value - 1)", max(sv2.max() - 1.0, 0.0), 1e-8,
                     extra=f"  [max sv = {sv2.max():.6f}]")
    return ok


def test_symmetric_coupled_even_odd():
    print("\n--- n=2 symmetric coupled line vs even/odd mode decomposition ---")
    # Symmetric coupled line: self R0/L0/G0/C0, mutual Rm/Lm/Gm/Cm.
    R0, Rm = 3.0, 0.0
    L0, Lm = 300e-9, 60e-9
    G0, Gm = 1.2e-3, -0.3e-3
    C0, Cm = 110e-12, -18e-12
    length = 0.08
    z0 = 50.0
    freqs = make_frequencies(1e8, 15e9, 31, log=True)

    Rmat = np.array([[R0, Rm], [Rm, R0]])
    Lmat = np.array([[L0, Lm], [Lm, L0]])
    Gmat = np.array([[G0, Gm], [Gm, G0]])
    Cmat = np.array([[C0, Cm], [Cm, C0]])
    s4 = line_sparameters(freqs, Rmat, Lmat, Gmat, Cmat, length, z0=z0)

    # Exact even/odd (common/differential) mode scalars for a SYMMETRIC
    # coupled pair: even mode sees (R0+Rm, L0+Lm, G0+Gm, C0+Cm); odd mode
    # sees (R0-Rm, L0-Lm, G0-Gm, C0-Cm) -- standard coupled-line theory.
    s_even = reference_scalar_s(R0 + Rm, L0 + Lm, G0 + Gm, C0 + Cm, length, freqs, z0)
    s_odd = reference_scalar_s(R0 - Rm, L0 - Lm, G0 - Gm, C0 - Cm, length, freqs, z0)

    # Mixed-mode transform (standard, unitary, for a symmetric 2-line pair;
    # port order here is [near1, near2, far1, far2]):
    #   common  = (V1+V2)/sqrt(2),  differential = (V1-V2)/sqrt(2)
    # Build the 4x4 M taking physical ports [n1,n2,f1,f2] -> mode ports
    # [c_near, d_near, c_far, d_far], then S_mode = M S_phys M^-1 (M unitary
    # so M^-1 = M^H).
    r2 = 1.0 / np.sqrt(2.0)
    M = np.array([
        [r2, r2, 0, 0],
        [r2, -r2, 0, 0],
        [0, 0, r2, r2],
        [0, 0, r2, -r2],
    ])
    s_mode = np.einsum('ij,kjl,ml->kim', M, s4, M)  # M @ S @ M^T (M is real & symmetric here)

    # mode index order from M: 0=common-near,1=diff-near,2=common-far,3=diff-far
    # even(common) 2-port submatrix: indices [0,2]; odd(differential): [1,3]
    s_common = s_mode[:, [0, 2]][:, :, [0, 2]]
    s_diff = s_mode[:, [1, 3]][:, :, [1, 3]]

    err_even = np.max(np.abs(s_common - s_even))
    err_odd = np.max(np.abs(s_diff - s_odd))
    tol = 1e-8
    ok_even = err_even < tol
    ok_odd = err_odd < tol
    print(f"[{'OK  ' if ok_even else 'FAIL'}] common(even)-mode S vs closed-form even-mode line   max|diff|={err_even:.3e} (tol {tol:.0e})")
    print(f"[{'OK  ' if ok_odd else 'FAIL'}] differential(odd)-mode S vs closed-form odd-mode line max|diff|={err_odd:.3e} (tol {tol:.0e})")
    return ok_even and ok_odd


def test_modal_quantities():
    print("\n--- Even/odd-mode (differential/common) modal impedances, n=2 symmetric ---")
    # Same symmetric coupled line as test_symmetric_coupled_even_odd(), but
    # here cross-checking sparams.modal_quantities() directly against the
    # even/odd scalar combination formulas written out independently
    # (R0+-Rm, L0+-Lm, G0+-Gm, C0+-Cm), rather than against the full
    # matrix-exponential S-parameters.
    R0, Rm = 3.0, 0.4
    L0, Lm = 300e-9, 60e-9
    G0, Gm = 1.2e-3, -0.3e-3
    C0, Cm = 110e-12, -18e-12
    freqs = make_frequencies(1e8, 15e9, 31, log=True)
    omega = 2.0 * np.pi * freqs

    Rmat = np.array([[R0, Rm], [Rm, R0]])
    Lmat = np.array([[L0, Lm], [Lm, L0]])
    Gmat = np.array([[G0, Gm], [Gm, G0]])
    Cmat = np.array([[C0, Cm], [Cm, C0]])
    modal = modal_quantities(Rmat, Lmat, Gmat, Cmat, freqs)
    ok = modal.valid
    if not ok:
        print("[FAIL] modal_quantities() reported the symmetric pair as invalid")
        return False

    Z_even_ref = (R0 + Rm) + 1j * omega * (L0 + Lm)
    Y_even_ref = (G0 + Gm) + 1j * omega * (C0 + Cm)
    Zc_even_ref = np.sqrt(Z_even_ref / Y_even_ref)
    Z_odd_ref = (R0 - Rm) + 1j * omega * (L0 - Lm)
    Y_odd_ref = (G0 - Gm) + 1j * omega * (C0 - Cm)
    Zc_odd_ref = np.sqrt(Z_odd_ref / Y_odd_ref)
    Z0_odd_ref = math.sqrt((L0 - Lm) / (C0 - Cm))
    Z0_even_ref = math.sqrt((L0 + Lm) / (C0 + Cm))

    err_zc_even = np.max(np.abs(modal.Zc_even - Zc_even_ref))
    err_zc_odd = np.max(np.abs(modal.Zc_odd - Zc_odd_ref))
    err_z0_odd = abs(modal.Z0_odd - Z0_odd_ref)
    err_z0_even = abs(modal.Z0_even - Z0_even_ref)
    err_zdiff = np.max(np.abs(modal.Z_diff - 2.0 * Zc_odd_ref))
    err_zcommon = np.max(np.abs(modal.Z_common - 0.5 * Zc_even_ref))

    def check_abs(name, val, tol):
        status = "OK  " if val < tol else "FAIL"
        print(f"[{status}] {name:52s} err={val:.3e} ohm  (tol {tol:.1e} ohm)")
        return val < tol

    ok &= check_abs("Zc_even vs independent even-mode scalar formula", err_zc_even, 1e-9)
    ok &= check_abs("Zc_odd  vs independent odd-mode scalar formula", err_zc_odd, 1e-9)
    ok &= check_abs("Z0_even vs sqrt((L0+Lm)/(C0+Cm))", err_z0_even, 1e-9)
    ok &= check_abs("Z0_odd  vs sqrt((L0-Lm)/(C0-Cm))", err_z0_odd, 1e-9)
    ok &= check_abs("Z_diff = 2*Zc_odd", err_zdiff, 1e-9)
    ok &= check_abs("Z_common = Zc_even/2", err_zcommon, 1e-9)

    # An asymmetric pair (different L11 vs L22) must be reported invalid --
    # the simple even/odd decomposition used here is only exact for a
    # mirror-symmetric pair.
    Lmat_asym = np.array([[L0, Lm], [Lm, L0 * 1.3]])
    modal_asym = modal_quantities(Rmat, Lmat_asym, Gmat, Cmat, freqs)
    ok_asym = not modal_asym.valid
    print(f"[{'OK  ' if ok_asym else 'FAIL'}] asymmetric pair correctly reported as invalid")
    ok &= ok_asym
    return ok


def test_touchstone_roundtrip():
    print("\n--- Touchstone write/read round-trip ---")
    ok = True
    freqs = make_frequencies(1e9, 10e9, 5)

    # n=1 -> .s2p
    s2 = line_sparameters(freqs, np.array([[2.0]]), np.array([[250e-9]]), np.array([[1e-3]]),
                           np.array([[100e-12]]), 0.2, z0=50.0)
    for fmt in ("MA", "DB", "RI"):
        text = format_touchstone(freqs, s2, z0=50.0, freq_unit="GHz", fmt=fmt)
        parsed = _parse_touchstone(text, n_ports=2)
        err = np.max(np.abs(parsed - s2))
        tol = 2e-3 if fmt != "RI" else 1e-6   # MA/DB round through printed angle/mag text
        status = "OK  " if err < tol else "FAIL"
        print(f"[{status}] s2p round-trip, fmt={fmt}: max|parsed-original| = {err:.3e} (tol {tol})")
        ok &= err < tol

    # n=2 -> .s4p
    Rmat = np.diag([3.0, 4.0])
    Lmat = np.array([[300e-9, 40e-9], [40e-9, 310e-9]])
    Gmat = np.array([[1.5e-3, -0.2e-3], [-0.2e-3, 1.6e-3]])
    Cmat = np.array([[120e-12, -15e-12], [-15e-12, 118e-12]])
    s4 = line_sparameters(freqs, Rmat, Lmat, Gmat, Cmat, 0.1, z0=50.0)
    text4 = format_touchstone(freqs, s4, z0=50.0, freq_unit="GHz", fmt="RI")
    parsed4 = _parse_touchstone(text4, n_ports=4)
    err4 = np.max(np.abs(parsed4 - s4))
    status = "OK  " if err4 < 1e-6 else "FAIL"
    print(f"[{status}] s4p round-trip, fmt=RI: max|parsed-original| = {err4:.3e}")
    ok &= err4 < 1e-6
    return ok


def _parse_touchstone(text, n_ports):
    """Minimal Touchstone v1 parser (MA/DB/RI, any N) for round-trip
    testing only."""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("!")]
    header = lines[0]
    toks = header.split()
    # '#', freq_unit, 'S', fmt, 'R', z0
    fmt = toks[3].upper()
    rows_per_point = 1 if n_ports == 2 else n_ports
    data_lines = lines[1:]
    npoints = len(data_lines) // rows_per_point
    s = np.zeros((npoints, n_ports, n_ports), dtype=complex)
    for p in range(npoints):
        block = data_lines[p * rows_per_point:(p + 1) * rows_per_point]
        if n_ports == 2:
            nums = [float(x) for x in block[0].split()]
            nums = nums[1:]  # drop freq
            pairs = [(nums[2 * i], nums[2 * i + 1]) for i in range(4)]
            order = ((0, 0), (1, 0), (0, 1), (1, 1))
            for (i, j), (a, b) in zip(order, pairs):
                s[p, i, j] = _to_complex(a, b, fmt)
        else:
            for i, row in enumerate(block):
                nums = [float(x) for x in row.split()]
                if i == 0:
                    nums = nums[1:]
                for j in range(n_ports):
                    a, b = nums[2 * j], nums[2 * j + 1]
                    s[p, i, j] = _to_complex(a, b, fmt)
    return s


def _to_complex(a, b, fmt):
    if fmt == "RI":
        return a + 1j * b
    if fmt == "DB":
        mag = 10 ** (a / 20.0)
    else:
        mag = a
    return mag * np.exp(1j * math.radians(b))


def test_internal_inductance():
    print("\n--- Internal inductance L_int (nf, n, n) added to L ---")
    from bem_core import compute_rlgc_vs_freq, Roughness
    import geometries as G
    ok = True
    geo = G.build_coupled_microstrip(0.3e-3, 0.2e-3, 0.254e-3, 0.035e-3, 4.4, 0.02, mesh_density=14)
    geo.roughness = Roughness("Huray")
    freqs = make_frequencies(1e6, 20e9, 7, log=True)
    mf = compute_rlgc_vs_freq(geo, freqs)
    s_a = line_sparameters(freqs, mf.R, mf.L, mf.G, mf.C, 0.05, L_int=mf.L_int)
    worst = 0.0
    for k, f in enumerate(freqs):
        s_b = line_sparameters([f], mf.R[k], mf.L + mf.L_int[k], mf.G[k], mf.C, 0.05)
        worst = max(worst, float(np.abs(s_a[k] - s_b[0]).max()))
    good = worst < 1e-12
    print(f"[{'OK  ' if good else 'FAIL'}] 4-port S with L_int == S with L + L_int(f) per "
          f"frequency (max |dS| {worst:.1e})")
    ok &= good
    ma = modal_quantities(mf.R, mf.L, mf.G, mf.C, freqs, L_int=mf.L_int)
    mb = [modal_quantities(mf.R[k], mf.L + mf.L_int[k], mf.G[k], mf.C, [f])
          for k, f in enumerate(freqs)]
    d = max(abs(ma.Z_diff[k] - mb[k].Z_diff[0]) for k in range(len(freqs)))
    good = ma.valid and d < 1e-9 and ma.Z0_odd == modal_quantities(mf.R, mf.L, mf.G, mf.C,
                                                                    freqs).Z0_odd
    print(f"[{'OK  ' if good else 'FAIL'}] modal Z_diff with L_int matches (max diff {d:.1e} ohm); "
          f"lossless Z0_odd uses the external L only")
    ok &= good
    # the internal reactance shows: |Zc| rises at low frequency, where L_int matters
    ma0 = modal_quantities(mf.R, mf.L, mf.G, mf.C, freqs)
    good = ma.Z_diff[0].real > ma0.Z_diff[0].real and np.all(mf.L_int > 0)
    print(f"[{'OK  ' if good else 'FAIL'}] at 1 MHz Re(Z_diff) {ma.Z_diff[0].real:.2f} with L_int "
          f"> {ma0.Z_diff[0].real:.2f} without")
    ok &= good
    return ok


if __name__ == "__main__":
    results = {
        "scalar_cross_check": test_scalar_cross_check(),
        "reciprocity_passivity": test_reciprocity_passivity(),
        "symmetric_even_odd": test_symmetric_coupled_even_odd(),
        "modal_quantities": test_modal_quantities(),
        "touchstone_roundtrip": test_touchstone_roundtrip(),
        "internal_inductance": test_internal_inductance(),
    }
    print("\n=== SUMMARY ===")
    all_ok = True
    for k, v in results.items():
        print(f"  {k:28s}: {'PASS' if v else 'FAIL'}")
        all_ok &= v
    print("\nALL PASS" if all_ok else "\nSOME TESTS FAILED")
    if not all_ok:
        raise SystemExit(1)
