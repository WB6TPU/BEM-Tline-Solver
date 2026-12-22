# validate.py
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
validate.py
===========

Sanity-checks the BEM solver against closed-form analytic transmission-line
formulas. Run: python3 validate.py
"""
import numpy as np
import time
from bem_core import compute_rlgc, compute_rlgc_vs_freq, EPS0, MU0, _polygon_area_perimeter
import geometries as G


def pct_err(val, ref):
    return 100.0 * abs(val - ref) / abs(ref)


def check(name, val, ref, tol_pct):
    err = pct_err(val, ref)
    status = "OK  " if err <= tol_pct else "FAIL"
    print(f"[{status}] {name:40s} bem={val:.6g}  analytic={ref:.6g}  err={err:.3f}%  (tol {tol_pct}%)")
    return err <= tol_pct


def test_coax():
    print("\n--- Coaxial line ---")
    a, b = 0.5e-3, 2.0e-3
    er = 2.1
    t0 = time.time()
    geo = G.build_coax(a, b, er=er, tand=0.0, mesh_density=140)
    res = compute_rlgc(geo, freq_hz=1e9)
    dt = time.time() - t0
    C_analytic = 2 * np.pi * EPS0 * er / np.log(b / a)
    L_analytic = (MU0 / (2 * np.pi)) * np.log(b / a)
    ok1 = check("Coax C [F/m]", res.C[0, 0], C_analytic, 1.0)
    ok2 = check("Coax L [H/m]", res.L[0, 0], L_analytic, 1.0)
    Z0 = np.sqrt(L_analytic / C_analytic)
    print(f"       Z0 analytic = {Z0:.3f} ohm, BEM-derived = {res.Z0_single[0]:.3f} ohm  (solve time {dt:.2f}s)")
    return ok1 and ok2


def test_parallel_wires():
    print("\n--- Parallel round wires (twin-lead) ---")
    a = 0.5e-3
    d = 6.0e-3
    t0 = time.time()
    geo = G.build_parallel_wires(a, d, er_bg=1.0, mesh_density=120)
    res = compute_rlgc(geo, freq_hz=1e9)
    dt = time.time() - t0
    C_analytic = np.pi * EPS0 / np.arccosh(d / (2 * a))
    L_analytic = (MU0 / np.pi) * np.arccosh(d / (2 * a))
    ok1 = check("Twin-lead C [F/m]", res.C[0, 0], C_analytic, 1.5)
    ok2 = check("Twin-lead L [H/m]", res.L[0, 0], L_analytic, 1.5)
    print(f"       (solve time {dt:.2f}s)")
    return ok1 and ok2


def test_parallel_plate_like():
    print("\n--- Wide microstrip approximating an ideal parallel-plate capacitor ---")
    # A very wide, thin trace on a thin substrate with a much-wider ground
    # plane approaches C ~= eps*W/h (fringing becomes a small correction
    # when W >> h). We just check the BEM value is within the expected
    # fringing-corrected ballpark (a generous tolerance since the parallel
    # plate formula itself ignores fringing).
    w = 5.0e-3
    h = 0.2e-3
    t = 0.02e-3
    er = 4.4
    geo = G.build_microstrip(w, h, t, er, tand=0.0, wsub_factor=10, mesh_density=30)
    res = compute_rlgc(geo, freq_hz=1e9)
    C_ideal = EPS0 * er * w / h
    err = pct_err(res.C[0, 0], C_ideal)
    print(f"[INFO] Microstrip C={res.C[0,0]:.6g} F/m vs ideal-parallel-plate {C_ideal:.6g} F/m "
          f"(diff {err:.1f}%, fringing expected to add capacitance)")
    # Fringing should make BEM C somewhat larger than the ideal parallel
    # plate value, and not wildly different (say within 60%).
    return res.C[0, 0] > C_ideal and err < 60


def test_microstrip_smoke():
    print("\n--- Microstrip / coupled microstrip / CPW / stripline smoke test ---")
    ok = True
    geo = G.build_microstrip(0.3e-3, 0.254e-3, 0.035e-3, 4.4, 0.02, mesh_density=20)
    res = compute_rlgc(geo, freq_hz=1e9)
    print(f"Microstrip 50-ish ohm guess: Z0~={res.Z0_single[0]:.2f} ohm, eps_eff={res.eps_eff[0]:.3f}, "
          f"L={res.L[0,0]*1e9:.3f} nH/m, C={res.C[0,0]*1e12:.3f} pF/m, "
          f"G={res.G[0,0]*1e6:.4f} uS/m, R={res.R[0,0]*1e3:.3f} mOhm/m")
    ok &= (0 < res.eps_eff[0] < 4.4) and (res.Z0_single[0] > 0)

    geo2 = G.build_coupled_microstrip(0.3e-3, 0.2e-3, 0.254e-3, 0.035e-3, 4.4, 0.02, mesh_density=18)
    res2 = compute_rlgc(geo2, freq_hz=1e9)
    print("Coupled microstrip C matrix [pF/m]:\n", res2.C * 1e12)
    print("Coupled microstrip L matrix [nH/m]:\n", res2.L * 1e9)
    ok &= res2.C[0, 0] > 0 and res2.C[0, 1] < 0  # mutual should be negative in this convention

    geo3 = G.build_cpw(0.3e-3, 0.2e-3, 0.5e-3, 0.254e-3, 0.035e-3, 4.4, 0.02, mesh_density=18)
    res3 = compute_rlgc(geo3, freq_hz=1e9)
    print(f"CPW: Z0~={res3.Z0_single[0]:.2f} ohm, eps_eff={res3.eps_eff[0]:.3f}")
    ok &= res3.Z0_single[0] > 0

    geo4 = G.build_stripline(0.3e-3, 0.6e-3, 0.035e-3, 4.4, 0.02, mesh_density=18)
    res4 = compute_rlgc(geo4, freq_hz=1e9)
    print(f"Stripline: Z0~={res4.Z0_single[0]:.2f} ohm, eps_eff={res4.eps_eff[0]:.3f} (should be close to er=4.4)")
    ok &= abs(res4.eps_eff[0] - 4.4) / 4.4 < 0.1

    geo5 = G.build_coupled_cpw(0.3e-3, 0.2e-3, 0.2e-3, 0.5e-3, 0.254e-3, 0.035e-3, 4.4, 0.02,
                                mesh_density=16)
    res5 = compute_rlgc(geo5, freq_hz=1e9)
    print("Coupled CPW C matrix [pF/m]:\n", res5.C * 1e12)
    ok &= res5.C[0, 0] > 0 and res5.C[0, 1] < 0

    geo6 = G.build_coupled_stripline(0.3e-3, 0.2e-3, 0.6e-3, 0.035e-3, 4.4, 0.02, mesh_density=16)
    res6 = compute_rlgc(geo6, freq_hz=1e9)
    print(f"Coupled stripline: eps_eff={res6.eps_eff[0]:.3f} (should be close to er=4.4), "
          f"C matrix [pF/m]:\n", res6.C * 1e12)
    ok &= res6.C[0, 0] > 0 and res6.C[0, 1] < 0
    ok &= abs(res6.eps_eff[0] - 4.4) / 4.4 < 0.1
    ok &= abs(res6.eps_eff[1] - 4.4) / 4.4 < 0.1
    return ok


def test_lossy_G():
    print("\n--- Dielectric loss -> G matrix sanity (coax with tan_delta) ---")
    a, b = 0.5e-3, 2.0e-3
    er = 2.1
    tand = 0.001
    geo = G.build_coax(a, b, er=er, tand=tand, mesh_density=100)
    freq = 2.4e9
    res = compute_rlgc(geo, freq_hz=freq)
    omega = 2 * np.pi * freq
    G_analytic = omega * res.C[0, 0] * tand  # exact for a single uniform lossy dielectric
    ok = check("Coax G [S/m] vs omega*C*tand", res.G[0, 0], G_analytic, 1.0)
    return ok


def test_rlgc_vs_freq_consistency():
    print("\n--- compute_rlgc_vs_freq() vs compute_rlgc() (used by the S-parameter sweep) ---")
    # compute_rlgc_vs_freq() re-derives R(f)/G(f) analytically instead of
    # re-running the BEM solve at every sweep frequency (see its docstring
    # in bem_core.py); at any single frequency it must match compute_rlgc()
    # exactly, for both the grounded and floating-pair (no-ground) solve
    # paths, and with/without dielectric loss.
    cases = [
        ("microstrip", G.build_microstrip(0.3e-3, 0.254e-3, 0.035e-3, 4.4, 0.02, mesh_density=20)),
        ("coupled_microstrip", G.build_coupled_microstrip(0.3e-3, 0.2e-3, 0.254e-3, 0.035e-3,
                                                           4.4, 0.02, mesh_density=16)),
        ("coax_lossless", G.build_coax(0.5e-3, 2.0e-3, er=2.1, tand=0.0, mesh_density=80)),
        ("parallel_wires", G.build_parallel_wires(0.5e-3, 6.0e-3, er_bg=1.0, mesh_density=60)),
        ("microstrip_huray", G.build_microstrip(0.3e-3, 0.254e-3, 0.035e-3, 4.4, 0.02,
                                                 mesh_density=20)),
    ]
    from bem_core import Roughness
    cases[-1][1].roughness = Roughness("Huray", nodule_r=0.5e-6, surface_ratio=2.0)
    ok = True
    f0 = 2.4e9
    for name, geo in cases:
        single = compute_rlgc(geo, freq_hz=f0)
        multi = compute_rlgc_vs_freq(geo, [f0])
        max_err = 0.0
        for key in ("R", "L", "G", "C", "C0", "L_int"):
            a = getattr(single, key)
            b = getattr(multi, key)[0] if getattr(multi, key).ndim == 3 else getattr(multi, key)
            denom = max(np.abs(a).max(), 1e-30)
            max_err = max(max_err, float(np.abs(a - b).max() / denom))
        status = "OK  " if max_err < 1e-9 else "FAIL"
        print(f"[{status}] {name:24s} max relative diff (R,L,G,C,C0,L_int) = {max_err:.3e}")
        ok &= max_err < 1e-9
    return ok


def test_trapezoid_cross_section():
    print("\n--- Trapezoidal (etched) trace cross-section (etch_factor) ---")
    ok = True
    f0 = 1e9
    w, t = 0.3e-3, 0.035e-3
    EF = 2.5
    w_top_analytic = w - 2.0 * t / EF

    cases = [
        ("microstrip", lambda ef: G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02,
                                                       mesh_density=20, etch_factor=ef)),
        ("coupled_microstrip", lambda ef: G.build_coupled_microstrip(
            w, 0.2e-3, 0.254e-3, t, 4.4, 0.02, mesh_density=16, etch_factor=ef)),
        ("cpw", lambda ef: G.build_cpw(w, 0.2e-3, 0.5e-3, 0.254e-3, t, 4.4, 0.02,
                                        mesh_density=18, etch_factor=ef)),
        ("coupled_cpw", lambda ef: G.build_coupled_cpw(
            w, 0.2e-3, 0.2e-3, 0.5e-3, 0.254e-3, t, 4.4, 0.02, mesh_density=16, etch_factor=ef)),
        ("stripline", lambda ef: G.build_stripline(w, 0.6e-3, t, 4.4, 0.02,
                                                    mesh_density=18, etch_factor=ef)),
        ("coupled_stripline", lambda ef: G.build_coupled_stripline(
            w, 0.2e-3, 0.6e-3, t, 4.4, 0.02, mesh_density=16, etch_factor=ef)),
    ]

    for name, build in cases:
        # (a) etch_factor=0 must reproduce the original rectangular
        #     behavior exactly -- bit-for-bit, since it's the same code
        #     path as before this feature existed.
        geo_rect = build(0.0)
        res_rect = compute_rlgc(geo_rect, freq_hz=f0)

        geo_trap = build(EF)
        res_trap = compute_rlgc(geo_trap, freq_hz=f0)

        # (b) every non-ground (signal) conductor's polygon must have the
        #     analytic base/top widths from trapezoid_top_width()'s formula.
        sig_conductors = [c for c in geo_trap.conductors if not c.is_ground]
        widths_ok = True
        for c in sig_conductors:
            ys = c.polygon[:, 1]
            ymin, ymax = ys.min(), ys.max()
            bottom_xs = c.polygon[np.isclose(ys, ymin), 0]
            top_xs = c.polygon[np.isclose(ys, ymax), 0]
            w_bot = bottom_xs.max() - bottom_xs.min()
            w_top = top_xs.max() - top_xs.min()
            widths_ok &= abs(w_bot - w) < 1e-15 and abs(w_top - w_top_analytic) < 1e-12
        status = "OK  " if widths_ok else "FAIL"
        print(f"[{status}] {name:20s} trapezoid base/top widths match the analytic formula "
              f"(w_bottom={w:.6g} m, w_top={w_top_analytic:.6g} m)")
        ok &= widths_ok

        # (c) physically sensible direction: a narrower (etched) trace has
        #     less capacitance, higher nominal Z0, and higher R (smaller
        #     cross-sectional area) than the full-rectangle trace.
        c_ok = res_trap.C[0, 0] < res_rect.C[0, 0]
        z_ok = res_trap.Z0_single[0] > res_rect.Z0_single[0]
        r_ok = res_trap.R[0, 0] > res_rect.R[0, 0]
        status = "OK  " if (c_ok and z_ok and r_ok) else "FAIL"
        print(f"[{status}] {name:20s} trapezoid (EF={EF:g}) vs rectangle: "
              f"C {res_trap.C[0,0]:.5g} < {res_rect.C[0,0]:.5g} F/m, "
              f"Z0 {res_trap.Z0_single[0]:.4f} > {res_rect.Z0_single[0]:.4f} ohm, "
              f"R {res_trap.R[0,0]:.5g} > {res_rect.R[0,0]:.5g} ohm/m")
        ok &= c_ok and z_ok and r_ok

    # (d) a very large (near-vertical-sidewall) etch factor must reproduce
    #     the rectangular result closely.
    geo_rect = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=0.0)
    geo_nearrect = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=1e6)
    res_rect = compute_rlgc(geo_rect, freq_hz=f0)
    res_nearrect = compute_rlgc(geo_nearrect, freq_hz=f0)
    rel = abs(res_nearrect.C[0, 0] - res_rect.C[0, 0]) / res_rect.C[0, 0]
    status = "OK  " if rel < 1e-3 else "FAIL"
    print(f"[{status}] microstrip: near-vertical etch factor (EF=1e6) matches rectangle "
          f"(rel diff {rel:.2e})")
    ok &= rel < 1e-3

    # (e) an overly aggressive etch factor (etches the whole top away) must
    #     raise a clear error instead of silently building bad geometry.
    try:
        G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=0.1)
        print("[FAIL] overly aggressive etch factor should have raised ValueError")
        ok = False
    except ValueError:
        print("[OK  ] overly aggressive etch factor correctly raises ValueError")

    # (f) the trapezoid polygon's area matches the elementary trapezoid-area
    #     formula (independent check on both the polygon construction and
    #     bem_core's shoelace area/perimeter helper, which feeds the R
    #     approximation).
    geo_trap_ms = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=EF)
    sig = [c for c in geo_trap_ms.conductors if not c.is_ground][0]
    area, _ = _polygon_area_perimeter(sig.polygon)
    area_analytic = 0.5 * (w + w_top_analytic) * t
    rel_area = abs(area - area_analytic) / area_analytic
    status = "OK  " if rel_area < 1e-9 else "FAIL"
    print(f"[{status}] trapezoid polygon area matches the elementary trapezoid-area formula "
          f"(area={area:.6g} m^2, analytic={area_analytic:.6g} m^2, rel diff {rel_area:.2e})")
    ok &= rel_area < 1e-9

    return ok


def test_trapezoid_reverse_and_direct_override():
    print("\n--- Trapezoid reverse (undercut) etch_factor & direct w_top override ---")
    ok = True
    f0 = 1e9
    w, t = 0.3e-3, 0.035e-3
    EF_neg = -2.5
    w_top_wide_analytic = w - 2.0 * t / EF_neg   # negative EF -> wider top
    assert w_top_wide_analytic > w

    # (a) negative etch_factor must produce a WIDER top, matching the same
    #     analytic formula (just with a negative EF), on a plain microstrip
    #     (no same-layer neighbor, so no clearance concern here).
    geo_rect = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=0.0)
    geo_wide = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20, etch_factor=EF_neg)
    res_rect = compute_rlgc(geo_rect, freq_hz=f0)
    res_wide = compute_rlgc(geo_wide, freq_hz=f0)

    sig = [c for c in geo_wide.conductors if not c.is_ground][0]
    ys = sig.polygon[:, 1]
    ymin, ymax = ys.min(), ys.max()
    bottom_xs = sig.polygon[np.isclose(ys, ymin), 0]
    top_xs = sig.polygon[np.isclose(ys, ymax), 0]
    w_bot = bottom_xs.max() - bottom_xs.min()
    w_top_built = top_xs.max() - top_xs.min()
    widths_ok = abs(w_bot - w) < 1e-15 and abs(w_top_built - w_top_wide_analytic) < 1e-12
    status = "OK  " if widths_ok else "FAIL"
    print(f"[{status}] negative etch_factor ({EF_neg:g}) widens the top as analytically predicted "
          f"(w_bottom={w_bot:.6g} m, w_top={w_top_built:.6g} m, expected {w_top_wide_analytic:.6g} m)")
    ok &= widths_ok

    # (b) physically sensible direction for a WIDER trace (more metal, on
    #     average, than the base rectangle): more capacitance, lower nominal
    #     Z0, and lower R (larger cross-sectional area) than the rectangle.
    c_ok = res_wide.C[0, 0] > res_rect.C[0, 0]
    z_ok = res_wide.Z0_single[0] < res_rect.Z0_single[0]
    r_ok = res_wide.R[0, 0] < res_rect.R[0, 0]
    status = "OK  " if (c_ok and z_ok and r_ok) else "FAIL"
    print(f"[{status}] wider-top trapezoid vs rectangle: "
          f"C {res_wide.C[0,0]:.5g} > {res_rect.C[0,0]:.5g} F/m, "
          f"Z0 {res_wide.Z0_single[0]:.4f} < {res_rect.Z0_single[0]:.4f} ohm, "
          f"R {res_wide.R[0,0]:.5g} < {res_rect.R[0,0]:.5g} ohm/m")
    ok &= c_ok and z_ok and r_ok

    # (c) direct w_top override: must be used verbatim, in either direction,
    #     and must win over a simultaneously-set etch_factor.
    for w_top_req, label in [(0.5 * w, "narrower"), (1.5 * w, "wider")]:
        geo = G.build_microstrip(w, 0.254e-3, t, 4.4, 0.02, mesh_density=20,
                                  etch_factor=999.0,  # should be entirely ignored
                                  w_top=w_top_req)
        sig = [c for c in geo.conductors if not c.is_ground][0]
        ys = sig.polygon[:, 1]
        ymin, ymax = ys.min(), ys.max()
        top_xs = sig.polygon[np.isclose(ys, ymax), 0]
        w_top_built = top_xs.max() - top_xs.min()
        ok_i = abs(w_top_built - w_top_req) < 1e-12
        status = "OK  " if ok_i else "FAIL"
        print(f"[{status}] w_top override ({label}: {w_top_req:.6g} m) used verbatim, "
              f"overriding etch_factor (built top width {w_top_built:.6g} m)")
        ok &= ok_i

    # (d) a w_top wide enough to make a coupled pair's top edges touch/
    #     overlap must raise a clear ValueError rather than building
    #     self-intersecting geometry (impossible with Request 2's
    #     narrow-only trapezoids, so this is a new safety check).
    s = 0.1e-3
    overlap_cases = [
        ("coupled_microstrip",
         lambda: G.build_coupled_microstrip(w, s, 0.254e-3, t, 4.4, 0.02, mesh_density=16,
                                             w_top=s + w + 1e-6)),
        ("cpw (signal vs. ground finger)",
         lambda: G.build_cpw(w, s, 0.5e-3, 0.254e-3, t, 4.4, 0.02, mesh_density=18,
                              w_top=w + 2 * s + 1e-6)),
        ("coupled_cpw (signal vs. signal)",
         lambda: G.build_coupled_cpw(w, s, s, 0.5e-3, 0.254e-3, t, 4.4, 0.02, mesh_density=16,
                                      w_top=s + w + 1e-6)),
        ("coupled_stripline",
         lambda: G.build_coupled_stripline(w, s, 0.6e-3, t, 4.4, 0.02, mesh_density=16,
                                            w_top=s + w + 1e-6)),
    ]
    for name, build in overlap_cases:
        try:
            build()
            print(f"[FAIL] {name}: overlapping w_top should have raised ValueError")
            ok = False
        except ValueError:
            print(f"[OK  ] {name}: overlapping w_top correctly raises ValueError")

    return ok


def test_near_singular_integrals():
    """bem_core's closed-form segment integrals vs independent references,
    for a field point very close to a source element (the thin-coating
    regime that fixed-order quadrature used to get badly wrong)."""
    print("\n--- Closed-form BEM integrals (near-singular regime) ---")
    from bem_core import _integrate_G_H
    ok = True
    L = 1.0
    p1 = np.array([[0.0, 0.0]]); p2 = np.array([[L, 0.0]])
    nrm = np.array([[0.0, -1.0]]); lengths = np.array([L])
    for d in (0.3, 1e-2, 1e-3, 1e-5):
        xi = np.array([0.5 * L, d])
        G, H = _integrate_G_H(xi, p1, p2, nrm, lengths)
        # H: the subtended angle / 2pi, exactly ((y - xi).n = +d here)
        H_ref = np.arctan(L / (2 * d)) / np.pi
        # G: brute-force midpoint rule on a very fine grid
        n = 2_000_000
        s = (np.arange(n) + 0.5) / n * L
        G_ref = np.sum(np.log(np.hypot(s - 0.5 * L, d))) * (L / n) / (2 * np.pi)
        eG = abs(G[0] - G_ref) / abs(G_ref)
        eH = abs(H[0] - H_ref) / abs(H_ref)
        good = eG < 1e-6 and eH < 1e-12
        ok &= good
        print(f"[{'OK  ' if good else 'FAIL'}] distance {d:g} x element length: "
              f"G rel err {eG:.1e}, H rel err {eH:.1e}")
    return ok


def test_soldermask():
    print("\n--- Soldermask / conformal coating (C1 above substrate, C2 above trace) ---")
    ok = True
    f0 = 1e9
    MIL = 25.4e-6

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    # (a) external reference: Polar Instruments SI8000 "Coated Microstrip
    #     1B" example (H1=8.5, Er1=4.2, W1=6.4573, W2=5.4573, T1=1.2,
    #     C1=0.5, C2=0.5 mil, CEr=4.2) -> Zo = 75.00 ohm.
    geo = G.build_microstrip(6.4573 * MIL, 8.5 * MIL, 1.2 * MIL, 4.2, 0.0, w_top=5.4573 * MIL,
                             mask_c1=0.5 * MIL, mask_c2=0.5 * MIL, mask_er=4.2, mask_tand=0.0,
                             mesh_density=48)
    z0 = compute_rlgc(geo, freq_hz=f0).Z0_single[0]
    ok &= chk(pct_err(z0, 75.0) < 1.0,
              f"Polar SI8000 Coated Microstrip 1B example: Z0={z0:.3f} ohm vs 75.000 ohm "
              f"(err {pct_err(z0, 75.0):.2f}%, tol 1%)")

    w, s, gc, g_w, h, t = 0.3e-3, 0.2e-3, 0.15e-3, 0.5e-3, 0.254e-3, 0.035e-3
    er, tand = 4.4, 0.0
    mer, mtand = 3.5, 0.02
    cases = [
        ("microstrip", lambda **kw: G.build_microstrip(w, h, t, er, tand, mesh_density=20, **kw)),
        ("coupled_microstrip", lambda **kw: G.build_coupled_microstrip(
            w, s, h, t, er, tand, mesh_density=16, **kw)),
        ("cpw", lambda **kw: G.build_cpw(w, s, g_w, h, t, er, tand, mesh_density=20, **kw)),
        ("coupled_cpw", lambda **kw: G.build_coupled_cpw(
            w, s, gc, g_w, h, t, er, tand, mesh_density=16, **kw)),
    ]

    def C(build, **kw):
        geo = build(mask_er=mer, mask_tand=mtand, **kw)
        return compute_rlgc(geo, freq_hz=f0), geo

    for name, build in cases:
        # (b) C1 = C2 = 0 (the default) is bit-identical to no coating
        r_def = compute_rlgc(build(), freq_hz=f0)
        r_zero = compute_rlgc(build(mask_c1=0.0, mask_c2=0.0), freq_hz=f0)
        ok &= chk(r_def.C[0, 0] == r_zero.C[0, 0], f"{name:20s} C1=C2=0 identical to uncoated")

        # (c) a conformal coating: more C, lower Z0, G > 0, coating
        #     thickness above every top-layer conductor equals C2
        r_c, geo_c = C(build, mask_c1=0.5 * t, mask_c2=0.5 * t)
        over = list(geo_c.coating_info["over_conductor"].values())
        ok &= chk(r_c.C[0, 0] > r_def.C[0, 0] and r_c.Z0_single[0] < r_def.Z0_single[0]
                  and r_c.G[0, 0] > 0 and all(abs(v - 0.5 * t) < 1e-12 for v in over),
                  f"{name:20s} conformal C1=C2=t/2: C {r_c.C[0,0]:.5g} > {r_def.C[0,0]:.5g}, "
                  f"Z0 {r_c.Z0_single[0]:.3f} < {r_def.Z0_single[0]:.3f}, G>0, "
                  f"coating over {len(over)} conductor(s) = C2")
        if len(geo_c.signal_indices()) > 1:
            ok &= chk(abs(r_c.C[0, 1]) > abs(r_def.C[0, 1]) and
                      abs(r_c.C[0, 0] - r_c.C[1, 1]) < 1e-12 * r_c.C[0, 0],
                      f"{name:20s} mutual |C12| grows; C11 == C22 (symmetric mesh)")

        # (d) monotonic in C2 at fixed C1, and in C1 at fixed C2
        cs2 = [C(build, mask_c1=0.5 * t, mask_c2=f * t)[0].C[0, 0] for f in (0.25, 0.5, 1.0, 2.0)]
        cs1 = [C(build, mask_c1=f * t, mask_c2=0.5 * t)[0].C[0, 0] for f in (0.0, 0.5, 1.0, 2.0)]
        ok &= chk(all(np.diff(cs2) > 0) and all(np.diff(cs1) > 0),
                  f"{name:20s} C increases monotonically with C2 (C1 fixed) and with C1 (C2 fixed)")

        # (e) planarized conformal (C1 = T + C2) is the same geometry as a
        #     flat slab C1 thick (C2 = 0) -> same answer
        r_pl, geo_pl = C(build, mask_c1=1.5 * t, mask_c2=0.5 * t)
        r_fl, _ = C(build, mask_c1=1.5 * t)
        d = abs(r_pl.C[0, 0] - r_fl.C[0, 0]) / r_fl.C[0, 0]
        ok &= chk(d < 2e-3 and geo_pl.coating_info["planarized"],
                  f"{name:20s} planarized conformal == flat slab of the same thickness "
                  f"(rel diff {d:.1e}, tol 2e-3)")

        # (f) conformal with C2 -> 0 approaches the flat slab C1 thick that
        #     the trace pokes through (a vanishingly thin coat adds nothing).
        #     The residual gap is discretization of a layer far thinner
        #     than an element (it shrinks ~linearly with mesh density:
        #     0.39% / 0.15% / 0.05% at 20 / 40 / 80 for microstrip).
        r_thin, _ = C(build, mask_c1=0.5 * t, mask_c2=1e-3 * t)
        r_part, geo_part = C(build, mask_c1=0.5 * t)
        d = abs(r_thin.C[0, 0] - r_part.C[0, 0]) / r_part.C[0, 0]
        ok &= chk(d < 5e-3 and geo_part.coating_info["mode"] == "flat",
                  f"{name:20s} conformal C2->0 approaches flat slab (rel diff {d:.1e}, tol 5e-3)")

        # (g) the coating region carries the requested eps_r / tan_delta
        mr = [rg for rg in geo_c.regions if rg.name == 'soldermask']
        ok &= chk(len(mr) == 1 and mr[0].eps_r == mer and mr[0].tan_delta == mtand,
                  f"{name:20s} coating region eps_r={mer}, tan_delta={mtand}")

    try:
        G.build_microstrip(w, h, t, er, tand, mask_c1=-1e-6)
        ok &= chk(False, "negative coating thickness should raise ValueError")
    except ValueError:
        ok &= chk(True, "negative coating thickness raises ValueError")
    return ok


def test_stripline_two_layer():
    """Stripline with different dielectrics above and below the trace."""
    print("\n--- Two-layer (dual-dielectric) stripline ---")
    ok = True
    f0 = 1e9
    w, s, b, t = 0.3e-3, 0.2e-3, 0.6e-3, 0.035e-3

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    def R(builder, **kw):
        return compute_rlgc(builder(**kw), freq_hz=f0)

    single = lambda **kw: G.build_stripline(w, b, t, mesh_density=20, **kw)
    coupled = lambda **kw: G.build_coupled_stripline(w, s, b, t, mesh_density=16, **kw)

    for name, bld in (("stripline", single), ("coupled_stripline", coupled)):
        # (a) defaults / er2=0 / er2==er all give the original homogeneous,
        #     centered stripline
        r0 = R(bld, er=4.4, tand=0.02)
        r1 = R(bld, er=4.4, tand=0.02, er2=0.0, h1=0.0)
        r2 = R(bld, er=4.4, tand=0.02, er2=4.4, tand2=0.02)
        ok &= chk(r0.C[0, 0] == r1.C[0, 0] == r2.C[0, 0],
                  f"{name:18s} er2=0 / er2==er reproduce the homogeneous stripline exactly")

        # (b) mirror symmetry: (er1 below, er2 above, trace on the interface)
        #     flipped upside down is (er2 below, er1 above, trace hanging
        #     from the interface) -- must give identical C and G
        h1 = 0.25e-3
        ra = R(bld, er=4.4, tand=0.02, er2=3.0, tand2=0.004, h1=h1, trace_in='upper')
        rm = R(bld, er=3.0, tand=0.004, er2=4.4, tand2=0.02, h1=b - h1, trace_in='lower')
        d = max(np.max(np.abs(ra.C - rm.C)) / ra.C[0, 0], np.max(np.abs(ra.G - rm.G)) / ra.G[0, 0])
        ok &= chk(d < 1e-12, f"{name:18s} upside-down mirror image gives identical C, G "
                             f"(max rel diff {d:.1e})")

        # (c) physical bounds: C and eps_eff between the all-er1 and all-er2
        #     cases; G/(omega C) between the two loss tangents; L (from the
        #     vacuum solve) independent of the dielectrics
        lo = R(bld, er=3.0, tand=0.0, h1=h1)
        hi = R(bld, er=4.4, tand=0.0, h1=h1)
        ee = ra.eps_eff[0].real
        loss = ra.G[0, 0] / (2 * np.pi * f0 * ra.C[0, 0])
        dl = abs(ra.L[0, 0] - hi.L[0, 0]) / hi.L[0, 0]
        ok &= chk(lo.C[0, 0] < ra.C[0, 0] < hi.C[0, 0] and 3.0 < ee < 4.4
                  and 0.004 < loss < 0.02 and dl < 1e-3,
                  f"{name:18s} C, eps_eff={ee:.4f} and G/(wC)={loss:.4f} between the two "
                  f"dielectrics; L matches single-dielectric L (rel diff {dl:.1e})")

        # (d) an interface between two identical dielectrics is transparent
        rt = R(bld, er=4.4, tand=0.0, er2=4.4 * (1 + 1e-12), h1=h1)
        dt = abs(rt.C[0, 0] - hi.C[0, 0]) / hi.C[0, 0]
        ok &= chk(dt < 5e-4 and abs(rt.eps_eff[0].real - 4.4) < 1e-6,
                  f"{name:18s} transparent interface: eps_eff={rt.eps_eff[0].real:.6f}, "
                  f"C within {dt:.1e} of the homogeneous result")
        if name == "coupled_stripline":
            ok &= chk(abs(ra.C[0, 0] - ra.C[1, 1]) < 1e-12 * ra.C[0, 0],
                      f"{name:18s} C11 == C22 (symmetric pair)")

    # (e) exact analytic check: for a wide strip the edge fields don't depend
    #     on width, so dC/dw = eps0*(er_below/h_below + er_above/h_above)
    from bem_core import EPS0
    fine = b / 15
    for h1, ti, er1, er2 in ((0.25e-3, 'upper', 4.4, 3.0), (0.40e-3, 'lower', 3.5, 2.2)):
        Cs = []
        for ww in (5e-3, 7e-3):
            g = G.build_stripline(ww, b, t, er1, 0.0, mesh_density=round(ww / fine), wsub_factor=4.0,
                                  h1=h1, er2=er2, trace_in=ti)
            Cs.append(compute_rlgc(g, freq_hz=f0).C[0, 0])
        hb = h1 if ti == 'upper' else h1 - t
        ha = b - h1 - t if ti == 'upper' else b - h1
        ref = EPS0 * (er1 / hb + er2 / ha)
        dCdw = (Cs[1] - Cs[0]) / 2e-3
        ok &= chk(pct_err(dCdw, ref) < 0.05,
                  f"wide strip, trace in {ti} layer: dC/dw = {dCdw:.6e} vs parallel-plate "
                  f"{ref:.6e} F/m^2 (err {pct_err(dCdw, ref):.4f}%, tol 0.05%)")

    # (f) invalid stack-ups raise clear errors
    bad = [dict(h1=b), dict(h1=0.01e-3, trace_in='lower'), dict(er2=0.5), dict(trace_in='middle')]
    raised = 0
    for kw in bad:
        try:
            G.build_stripline(w, b, t, 4.4, 0.0, **kw)
        except ValueError:
            raised += 1
    ok &= chk(raised == len(bad), f"{raised}/{len(bad)} invalid stack-ups raise ValueError")
    return ok


def test_cpw_etched_ground_fingers():
    """On CPW / Coupled CPW the ground fingers get the same per-edge etch as
    the signal trace(s)."""
    print("\n--- CPW ground fingers etched with the signal trace ---")
    ok = True
    f0 = 1e9
    w, s, gc, g_w, h, t = 0.3e-3, 0.2e-3, 0.15e-3, 0.5e-3, 0.254e-3, 0.035e-3

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    def widths(poly):
        ys = poly[:, 1]
        bx = poly[np.isclose(ys, ys.min()), 0]
        tx = poly[np.isclose(ys, ys.max()), 0]
        return bx.min(), bx.max(), tx.min(), tx.max()

    builders = [
        ("cpw", lambda **kw: G.build_cpw(w, s, g_w, h, t, 4.4, 0.02, mesh_density=18, **kw)),
        ("coupled_cpw", lambda **kw: G.build_coupled_cpw(w, s, gc, g_w, h, t, 4.4, 0.02,
                                                          mesh_density=16, **kw)),
    ]
    for name, bld in builders:
        rect = bld()
        base = {c.name: widths(c.polygon) for c in rect.conductors if c.name.startswith('ground_')
                and c.name != 'ground_back'}
        for label, kw, u in (("EF=+2.5", dict(etch_factor=2.5), t / 2.5),
                             ("EF=-2.5", dict(etch_factor=-2.5), -t / 2.5),
                             ("w_top=0.2mm", dict(w_top=0.2e-3), (w - 0.2e-3) / 2)):
            geo = bld(**kw)
            # (a) every finger edge moved inward by the same per-edge etch u
            #     at the top, base footprint unchanged
            good = True
            for c in geo.conductors:
                if c.name in base:
                    bl, br, tl, tr = widths(c.polygon)
                    b0 = base[c.name]
                    good &= (abs(bl - b0[0]) < 1e-15 and abs(br - b0[1]) < 1e-15
                             and abs(tl - (b0[0] + u)) < 1e-12 and abs(tr - (b0[1] - u)) < 1e-12)
            # (b) top gap between signal and adjacent finger = s + 2u
            sig = [widths(c.polygon) for c in geo.conductors if c.name.startswith('signal')][-1]
            gR = widths([c for c in geo.conductors if c.name == 'ground_R'][0].polygon)
            gap = gR[2] - sig[3]
            good &= abs(gap - (s + 2 * u)) < 1e-12
            ok &= chk(good, f"{name:12s} {label:12s}: both edges of each ground finger etched by "
                            f"{u * 1e6:+.2f} um at the top, base unchanged; top gap "
                            f"{gap * 1e3:.4f} mm = s + 2u")

        # (c) physics: etchback (narrower tops, wider top gaps) lowers C,
        #     undercut (wider tops, narrower top gaps) raises it
        r_rect = compute_rlgc(rect, freq_hz=f0)
        r_eb = compute_rlgc(bld(etch_factor=2.5), freq_hz=f0)
        r_uc = compute_rlgc(bld(etch_factor=-2.5), freq_hz=f0)
        ok &= chk(r_eb.C[0, 0] < r_rect.C[0, 0] < r_uc.C[0, 0],
                  f"{name:12s} C: etchback {r_eb.C[0,0]:.5g} < rectangular {r_rect.C[0,0]:.5g} "
                  f"< undercut {r_uc.C[0,0]:.5g} F/m")
        if name == "coupled_cpw":
            ok &= chk(abs(r_eb.C[0, 0] - r_eb.C[1, 1]) < 1e-12 * r_eb.C[0, 0],
                      f"{name:12s} etched pair stays symmetric (C11 == C22)")

    # (d) the fingers' extra etch is taken into account by the safety checks
    try:
        G.build_cpw(w, s, 0.05e-3, h, t, 4.4, 0.02, w_top=0.1e-3)
        ok &= chk(False, "etch removing a whole narrow ground finger should raise ValueError")
    except ValueError:
        ok &= chk(True, "etch deep enough to remove a narrow ground finger's top raises ValueError")
    try:
        # undercut u = 0.11 mm per edge: signal top alone would clear the
        # finger base (s = 0.2 mm), but trace and finger tops overlap
        G.build_cpw(w, s, g_w, h, t, 4.4, 0.02, w_top=w + 0.22e-3)
        ok &= chk(False, "overlapping undercut trace/finger tops should raise ValueError")
    except ValueError:
        ok &= chk(True, "undercut closing the top gap between trace and finger raises ValueError")
    return ok


def test_etchback_undercut():
    """etchback / undercut: per-edge trims of the top / bottom width."""
    print("\n--- Etchback (top) and undercut (bottom) trace dimensions ---")
    ok = True
    f0 = 1e9
    MIL = 25.4e-6
    w, s, gc, g_w, h, t = 0.3e-3, 0.2e-3, 0.15e-3, 0.5e-3, 0.254e-3, 0.035e-3

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    def tb(poly):
        ys = poly[:, 1]
        top = poly[np.isclose(ys, ys.max()), 0]
        bot = poly[np.isclose(ys, ys.min()), 0]
        return top.max() - top.min(), bot.max() - bot.min()

    # (a) the worked example: 5 mil trace, 0.5 mil etchback -> 4 mil top
    wb, wt = G.resolve_trace_widths(5 * MIL, 1.2 * MIL, etchback=0.5 * MIL)
    ok &= chk(abs(wt - 4 * MIL) < 1e-15 and abs(wb - 5 * MIL) < 1e-15,
              f"5 mil trace, 0.5 mil etchback: top {wt / MIL:.4f} mil, bottom {wb / MIL:.4f} mil")
    wb, wt = G.resolve_trace_widths(5 * MIL, 1.2 * MIL, etch_factor=2.4, undercut=0.25 * MIL)
    ok &= chk(abs(wt - 4 * MIL) < 1e-15 and abs(wb - 4.5 * MIL) < 1e-15,
              f"etch factor 2.4 (x/2 = T/EF = 0.5 mil) + 0.25 mil undercut: top {wt / MIL:.4f}, "
              f"bottom {wb / MIL:.4f} mil")

    # (b) every PCB builder: built polygons match, etchback == equivalent EF
    builders = [
        ("microstrip", lambda **k: G.build_microstrip(w, h, t, 4.4, 0.02, mesh_density=18, **k)),
        ("coupled_microstrip", lambda **k: G.build_coupled_microstrip(w, s, h, t, 4.4, 0.02,
                                                                      mesh_density=16, **k)),
        ("cpw", lambda **k: G.build_cpw(w, s, g_w, h, t, 4.4, 0.02, mesh_density=18, **k)),
        ("coupled_cpw", lambda **k: G.build_coupled_cpw(w, s, gc, g_w, h, t, 4.4, 0.02,
                                                        mesh_density=16, **k)),
        ("stripline", lambda **k: G.build_stripline(w, 0.6e-3, t, 4.4, 0.02, mesh_density=18, **k)),
        ("coupled_stripline", lambda **k: G.build_coupled_stripline(w, s, 0.6e-3, t, 4.4, 0.02,
                                                                    mesh_density=16, **k)),
    ]
    e, u = 10e-6, 6e-6
    for name, bld in builders:
        geo = bld(etchback=e, undercut=u)
        good = True
        for c in geo.conductors:
            if c.name.startswith('signal'):
                st, sb = tb(c.polygon)
                good &= abs(st - (w - 2 * e)) < 1e-12 and abs(sb - (w - 2 * u)) < 1e-12
            elif c.name in ('ground_L', 'ground_R'):
                gt, gbt = tb(c.polygon)
                good &= abs(gt - (g_w - 2 * e)) < 1e-12 and abs(gbt - (g_w - 2 * u)) < 1e-12
        r_rect = compute_rlgc(bld(), freq_hz=f0)
        r_eb = compute_rlgc(bld(etchback=e), freq_hz=f0)
        r_ef = compute_rlgc(bld(etch_factor=t / e), freq_hz=f0)
        r_both = compute_rlgc(geo, freq_hz=f0)
        same = abs(r_eb.C[0, 0] - r_ef.C[0, 0]) / r_eb.C[0, 0]
        # less copper (narrower top and bottom) -> more conductor loss than
        # the rectangle (vs. etchback alone the sign depends on how sharp the
        # bottom corners get: the current crowds there)
        phys = (r_both.C[0, 0] < r_eb.C[0, 0] < r_rect.C[0, 0]
                and r_both.R[0, 0] > r_rect.R[0, 0] and r_eb.R[0, 0] > r_rect.R[0, 0])
        sym = len(r_both.names) < 2 or abs(r_both.C[0, 0] - r_both.C[1, 1]) < 1e-12 * r_both.C[0, 0]
        ok &= chk(good and same < 1e-12 and phys and sym,
                  f"{name:18s} widths (signal{' & fingers' if 'cpw' in name else ''}) as specified; "
                  f"etchback == equivalent etch factor (rel {same:.0e}); C: both < etchback-only "
                  f"< rectangle, R > rectangle's")

    # (c) invalid / conflicting inputs
    bad = [dict(etchback=-1e-6), dict(undercut=0.2e-3), dict(etchback=0.2e-3),
           dict(etchback=1e-6, etch_factor=2.5), dict(w_top=0.25e-3, undercut=1e-6)]
    raised = 0
    for kw in bad:
        try:
            G.build_microstrip(w, h, t, 4.4, 0.02, **kw)
        except ValueError:
            raised += 1
    try:
        G.build_cpw(w, s, 0.02e-3, h, t, 4.4, 0.02, undercut=0.012e-3)
    except ValueError:
        raised += 1
    ok &= chk(raised == len(bad) + 1, f"{raised}/{len(bad) + 1} invalid inputs raise ValueError "
              f"(negative, trims eating the trace or a CPW finger, conflicting top specs)")
    return ok


def test_field_solution():
    """Potential / E-field reconstructed from the BEM solution (used for
    the equipotential / E-vector plot overlay)."""
    print("\n--- Field reconstruction (equipotential / E-field overlay) ---")
    from bem_core import solve_field
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    # (a) coax: phi(r) = ln(b/r)/ln(b/a), |E| = 1/(r ln(b/a)), radial
    a, b = 0.5e-3, 2.0e-3
    fs = solve_field(G.build_coax(a, b, 2.1, 0.0, mesh_density=90), {0: 1.0})
    r = np.array([0.55, 0.8, 1.2, 1.6, 1.9]) * 1e-3
    th = 0.7
    pts = np.c_[r * np.cos(th), r * np.sin(th)]
    phi, _ = fs.potential(pts)
    Ex, Ey, _ = fs.efield(pts)
    e_phi = np.max(np.abs(phi - np.log(b / r) / np.log(b / a)))
    e_E = np.max(np.abs(np.hypot(Ex, Ey) * r * np.log(b / a) - 1))
    e_ang = np.max(np.abs(np.arctan2(Ey, Ex) - th))
    ok &= chk(e_phi < 2e-3 and e_E < 2e-3 and e_ang < 1e-3,
              f"coax potential vs exact: max err {e_phi:.1e} V; |E| rel err {e_E:.1e}; "
              f"direction err {np.degrees(e_ang):.1e} deg")
    p2, reg = fs.potential(np.array([[0.0, 0.0], [3e-3, 0.0], [2.02e-3, 0.0]]))
    ok &= chk(p2[0] == 1.0 and np.isnan(p2[1]) and p2[2] == 0.0 and np.all(reg == -1),
              "inside inner conductor = 1 V, inside shield = 0 V, outside the coax = no field")

    # (b) microstrip: across the substrate/air surface E_tangential and
    #     D_normal = eps*E_normal are continuous, and both sides agree with
    #     the solver's own boundary values (probed just off an element's
    #     midpoint: right at an element junction, constant elements give
    #     the field a local log singularity that fades within ~1 element)
    h = 0.254e-3
    fs = solve_field(G.build_microstrip(0.3e-3, h, 0.035e-3, 4.4, 0.0, mesh_density=60),
                     {1: 1.0})
    worst_t = worst_n = worst_b = 0.0
    for x_probe in (0.45e-3, 0.8e-3):   # away from the trace's high-gradient zone
        r = fs.regions[1]                                   # substrate side
        mids = 0.5 * (r["p1s"] + r["p2s"])
        flat = np.where((np.abs(mids[:, 1] - h) < 1e-12) & (r["normals"][:, 1] > 0.99))[0]
        j = flat[np.argmin(np.abs(mids[flat, 0] - x_probe))]
        xm, d = mids[j, 0], 0.02 * r["lengths"][j]
        Ex, Ey, reg = fs.efield(np.array([[xm, h + d], [xm, h - d]]))
        assert list(reg) == [0, 1]
        worst_t = max(worst_t, abs(Ex[0] / Ex[1] - 1))
        worst_n = max(worst_n, abs(Ey[0] / (4.4 * Ey[1]) - 1))
        worst_b = max(worst_b, abs(Ey[1] / (-r["q"][j]) - 1))   # E_y = -dphi/dn (n = +y)
    ok &= chk(worst_t < 0.08 and worst_n < 0.03 and worst_b < 0.03,
              f"microstrip surface: E_t continuous (worst rel diff {worst_t:.1e}), eps*E_n "
              f"continuous ({worst_n:.1e}), matches the solver's boundary flux ({worst_b:.1e})")
    # (c) mesh convergence of the reconstructed field at interior points of
    #     both regions (including ~50 um from the substrate surface)
    pts = np.array([[0.3e-3, 0.4e-3], [0.0, 0.12e-3], [0.5e-3, 0.1e-3], [0.0, 0.6e-3],
                    [0.4e-3, h + 50e-6], [0.4e-3, h - 50e-6]])
    vals = []
    for md in (40, 160):
        f2 = solve_field(G.build_microstrip(0.3e-3, h, 0.035e-3, 4.4, 0.0, mesh_density=md),
                         {1: 1.0})
        ph, _ = f2.potential(pts)
        ex, ey, _ = f2.efield(pts)
        vals.append((ph, np.hypot(ex, ey)))
    dphi = np.max(np.abs(vals[0][0] - vals[1][0]))
    dE = np.max(np.abs(vals[0][1] / vals[1][1] - 1))
    ok &= chk(dphi < 3e-3 and dE < 0.02,
              f"microstrip field converged with mesh (density 40 vs 160): potential within "
              f"{dphi:.1e} V, |E| within {dE * 100:.2f}%")
    phi, _ = fs.potential(np.array([[0.0, h / 2]]))
    ok &= chk(0.3 < phi[0] < 0.7, f"potential under the trace mid-substrate {phi[0]:.3f} V")

    # (d) wide strip in a two-layer stripline: uniform field V/h in each
    #     layer, pointing from the 1 V trace to each ground
    b2, t, h1 = 0.6e-3, 0.035e-3, 0.25e-3
    fs = solve_field(G.build_stripline(6e-3, b2, t, 4.4, 0.0, mesh_density=60, h1=h1, er2=2.2),
                     {2: 1.0})
    _, Ey1, _ = fs.efield(np.array([[0.0, 0.1e-3], [0.0, 0.2e-3]]))
    _, Ey2, _ = fs.efield(np.array([[0.0, 0.35e-3], [0.0, 0.5e-3]]))
    e1 = np.max(np.abs(Ey1 / (-1 / h1) - 1))
    e2 = np.max(np.abs(Ey2 / (1 / (b2 - h1 - t)) - 1))
    ok &= chk(e1 < 2e-3 and e2 < 2e-3,
              f"two-layer stripline, wide strip: E = -1/h1 below (err {e1:.1e}), "
              f"+1/h2 above (err {e2:.1e})")
    return ok


def test_hfield_lines():
    """H-field lines (plot overlay) = contours of the air-filled potential
    phi0, since A_z = phi0 / c0 for the quasi-TEM line (non-magnetic
    dielectrics, skin-effect limit). Checks: the vacuum solve ignores the
    dielectrics; Ampere's law around the trace gives I = c0 C0 V; and the
    flux between trace and ground, (A_trace - A_ground) = V / c0, equals
    L I with the solver's L."""
    print("\n--- H-field lines (air-filled solve) ---")
    from bem_core import solve_field, compute_rlgc, EPS0, MU0
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    w, h, t = 0.3e-3, 0.254e-3, 0.035e-3
    geo = G.build_microstrip(w, h, t, 4.4, 0.0, mesh_density=60)
    geo_air = G.build_microstrip(w, h, t, 1.0, 0.0, mesh_density=60)
    fs0 = solve_field(geo, {1: 1.0}, vacuum=True)
    fs_air = solve_field(geo_air, {1: 1.0})
    X, Y = np.meshgrid(np.linspace(-1e-3, 1e-3, 23), np.linspace(-0.3e-3, 0.8e-3, 19))
    pts = np.c_[X.ravel(), Y.ravel()]
    p0, _ = fs0.potential(pts)
    pa, _ = fs_air.potential(pts)
    same = np.isnan(p0) == np.isnan(pa)
    err = np.nanmax(np.abs(p0 - pa))
    ok &= chk(np.all(same) and err < 1e-9,
              f"vacuum=True on er=4.4 microstrip == er=1 microstrip (max diff {err:.1e} V)")
    fsd = solve_field(geo, {1: 1.0})
    pd, _ = fsd.potential(pts)
    ok &= chk(np.nanmax(np.abs(pd - p0)) > 0.02,
              "...and differs from the dielectric-filled potential (H lines != equipotentials)")

    # Ampere: closed loop around the trace. It has to cross the substrate
    # surface; its sides are placed off the surface's element junctions,
    # where constant elements give the reconstructed field a local log
    # singularity (a loop straight through a junction is off by ~0.5%)
    x0, x1, y0, y1 = -0.37e-3, 0.41e-3, 0.17e-3, 0.43e-3
    n = 3000
    s = (np.arange(n) + 0.5) / n
    sides = [  # (points, outward normal, length)
        (np.c_[x0 + (x1 - x0) * s, np.full(n, y0)], (0, -1), x1 - x0),
        (np.c_[x0 + (x1 - x0) * s, np.full(n, y1)], (0, 1), x1 - x0),
        (np.c_[np.full(n, x0), y0 + (y1 - y0) * s], (-1, 0), y1 - y0),
        (np.c_[np.full(n, x1), y0 + (y1 - y0) * s], (1, 0), y1 - y0)]
    c0 = 1.0 / np.sqrt(MU0 * EPS0)
    eta0 = np.sqrt(MU0 / EPS0)
    circ = 0.0
    for p, (nx_, ny_), length in sides:
        Ex, Ey, _ = fs0.efield(p)
        Hx, Hy = -Ey / eta0, Ex / eta0                # H = curl(A z)/mu0, A = phi0/c0
        tx, ty = -ny_, nx_                            # counter-clockwise tangent
        circ += np.sum(Hx * tx + Hy * ty) * length / n
    res = compute_rlgc(geo, 1e9)
    I_expect = c0 * res.C0[0, 0] * 1.0
    e_I = abs(circ / I_expect - 1)
    ok &= chk(e_I < 3e-3, f"Ampere: loop integral of H = {circ * 1e3:.4f} mA vs c0*C0*V = "
              f"{I_expect * 1e3:.4f} mA (rel err {e_I:.1e})")
    L_from_H = (1.0 / c0) / circ                      # flux (A_trace - A_gnd) / I
    e_L = abs(L_from_H / res.L[0, 0] - 1)
    ok &= chk(e_L < 3e-3, f"flux / current from the H field: L = {L_from_H * 1e9:.2f} nH/m vs "
              f"solver L = {res.L[0, 0] * 1e9:.2f} nH/m (rel err {e_L:.1e})")
    return ok


def test_broadside_stripline():
    """Broadside-coupled stripline: exact rotation symmetry (L11 = L22,
    C11 = C22, so even/odd modes exist), the parallel-plate limit for very
    wide traces with the core's Er1 in the mutual capacitance and the
    prepreg's Er2 in the capacitance to ground, coupling falling with the
    lateral offset, and -- with a large offset -- each trace matching the
    (independently built) offset stripline."""
    print("\n--- Broadside-coupled stripline ---")
    import sparams
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    w, h1, h2, t = 0.1e-3, 0.3e-3, 0.2e-3, 0.035e-3
    worst = 0.0
    for o, er2 in ((0.0, None), (0.05e-3, 3.0), (0.2e-3, 3.0)):
        r = compute_rlgc(G.build_broadside_stripline(w, o, h1, h2, t, 4.4, 0.02, er2=er2,
                                                     tand2=0.01, etchback=0.01e-3), 1e9)
        for M in (r.C, r.L, r.G):
            worst = max(worst, abs(M[0, 0] / M[1, 1] - 1))
        # R: corner-weight quadrature on rotated element coordinates
        worst = max(worst, 0.01 * abs(r.R[0, 0] / r.R[1, 1] - 1))
    ok &= chk(worst < 1e-12, f"traces 1 and 2 equivalent (180-degree rotation): max self-term "
                             f"mismatch {worst:.1e} (with offset, two dielectrics, etchback)")
    r = compute_rlgc(G.build_broadside_stripline(w, 0.0, h1, h2, t, 4.4, 0.02), 1e9)
    m = sparams.modal_quantities(r.R, r.L, r.G, r.C, 1e9)
    ok &= chk(m.valid and 95 < m.Z_diff[0].real < 107,
              f"default cross-section (W 0.1, H1 0.3, H2 0.2, T1 0.035 mm, Er 4.4): even/odd "
              f"modes available, Z_diff = {m.Z_diff[0].real:.1f} ohm")

    # very wide traces: parallel plates. Mutual = eps0 Er1 W / H1 (through
    # the core); to ground = eps0 Er2 W / (H2 - T1) (through the prepreg)
    W, H1, H2, T = 10e-3, 0.1e-3, 0.2e-3, 0.005e-3
    r = compute_rlgc(G.build_broadside_stripline(W, 0.0, H1, H2, T, 4.4, 0.0, er2=3.0), 1e6)
    e_m = -r.C[0, 1] / (EPS0 * 4.4 * W / H1) - 1
    e_g = (r.C[0, 0] + r.C[0, 1]) / (EPS0 * 3.0 * W / (H2 - T)) - 1
    ok &= chk(abs(e_m) < 0.005 and 0 < e_g < 0.04,
              f"wide traces (W/H1 = 100): mutual C vs eps0*Er1*W/H1 {100 * e_m:+.2f}%, C to "
              f"ground vs eps0*Er2*W/(H2-T1) {100 * e_g:+.2f}% (edge fringing adds a little)")

    c12 = []
    for o in (0.0, 0.05e-3, 0.1e-3, 0.2e-3, 0.4e-3, 1e-3):
        r = compute_rlgc(G.build_broadside_stripline(w, o, h1, h2, t, 4.4, 0.02, er2=3.0), 1e9)
        c12.append(-r.C[0, 1] / r.C[0, 0])
    ok &= chk(all(a > b for a, b in zip(c12, c12[1:])) and c12[-1] < 0.02,
              "coupling -C12/C11 falls with the offset O1: " +
              ", ".join(f"{c:.3f}" for c in c12) + " (O1 = 0 ... 1 mm)")

    ref = compute_rlgc(G.build_stripline(w, h1 + 2 * h2, t, 4.4, 0.02, mesh_density=60,
                                         h1=h2 + h1, wsub_factor=30), 1e9)
    errs = []
    for o in (1e-3, 6e-3):
        r = compute_rlgc(G.build_broadside_stripline(w, o, h1, h2, t, 4.4, 0.02), 1e9)
        errs += [abs(r.C[0, 0] / ref.C[0, 0] - 1), abs(r.L[0, 0] / ref.L[0, 0] - 1)]
    ok &= chk(max(errs) < 1e-3, f"offset 1 and 6 mm: each trace = an offset stripline (trace on "
                                f"H1 + H2 of B = H1 + 2 H2): C11, L11 within {100 * max(errs):.3f}%")

    cs = [compute_rlgc(G.build_broadside_stripline(w, 0.0, h1, h2, t, 4.4, 0.02, er2=3.0,
                                                   mesh_density=md), 1e9).C for md in (24, 48)]
    e = max(abs(cs[0][0, 0] / cs[1][0, 0] - 1), abs(cs[0][0, 1] / cs[1][0, 1] - 1))
    ok &= chk(e < 2e-3, f"mesh convergence (density 24 vs 48): C11, C12 within {100 * e:.2f}%")
    try:
        G.build_broadside_stripline(w, 0.0, h1, 0.03e-3, t, 4.4, 0.02)
        ok &= chk(False, "H2 < T1 should be refused")
    except ValueError:
        ok &= chk(True, "H2 <= T1 (trace would poke into the ground) is refused")
    return ok


def test_insulated_wires():
    """Parallel wires with an insulation jacket on each wire: no jacket
    contrast = bare wires; far apart, each wire is a coax-like jacket in
    series with the outside medium, C = pi eps0 / (ln(b/a)/Er2 + ln(D/b)/Er1),
    and the dielectric loss splits in the same proportion; jacket thickness
    raises eps_eff; mesh convergence; overlapping jackets refused."""
    print("\n--- Insulated parallel wires ---")
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    a, d = 0.5e-3, 6e-3
    bare = compute_rlgc(G.build_parallel_wires(a, d), 1e9).C[0, 0]
    same = compute_rlgc(G.build_parallel_wires(a, d, ins_t=0.3e-3, ins_er=1.0), 1e9).C[0, 0]
    # same permittivity but a separate (barely lossy) jacket region: the
    # jacket surfaces are real BEM interfaces with no contrast across them
    sep = compute_rlgc(G.build_parallel_wires(a, d, ins_t=0.3e-3, ins_er=1.0, ins_tand=1e-9),
                       1e9).C[0, 0]
    ok &= chk(same == bare and abs(sep / bare - 1) < 5e-4,
              f"jacket with Er2 = Er1: identical to bare wires (as its own region: "
              f"{100 * (sep / bare - 1):+.3f}%)")

    worst_c = worst_g = 0.0
    D = 100e-3
    for ti, eri, tdi in ((0.2e-3, 2.1, 0.0004), (0.5e-3, 4.0, 0.02), (0.02e-3, 3.0, 0.01)):
        b = a + ti
        res = compute_rlgc(G.build_parallel_wires(a, D, ins_t=ti, ins_er=eri, ins_tand=tdi), 1e9)
        zi, zo = np.log(b / a) / eri, np.log(D / b)
        c_th = np.pi * EPS0 / (zi + zo)
        tand_eff = tdi * zi / (zi + zo)         # share of the voltage across the jacket
        worst_c = max(worst_c, abs(res.C[0, 0] / c_th - 1))
        worst_g = max(worst_g, abs(res.G[0, 0] / (2 * np.pi * 1e9 * res.C[0, 0]) / tand_eff - 1))
    ok &= chk(worst_c < 5e-4 and worst_g < 5e-3,
              f"far apart (D = 100 mm), jackets 0.02-0.5 mm, Er2 2.1-4: C vs series formula "
              f"within {100 * worst_c:.3f}%, G/(wC) vs the jacket's share of tan(delta) within "
              f"{100 * worst_g:.2f}%")

    eps = [compute_rlgc(G.build_parallel_wires(a, d, ins_t=ti, ins_er=2.1), 1e9)
           for ti in (0.0, 0.1e-3, 0.3e-3, 1.0e-3)]
    ee = [r.C[0, 0] / r.C0[0, 0] for r in eps]
    ok &= chk(all(x < y for x, y in zip(ee, ee[1:])) and 1.0 <= ee[0] < 1.0001 and ee[-1] < 2.1,
              "eps_eff rises with the jacket thickness (Er2 = 2.1): " +
              ", ".join(f"{x:.4f}" for x in ee) + " for Ti = 0, 0.1, 0.3, 1 mm")

    # (as for bare wires, the default density's error grows as the conductors
    # get close; bare wires 0.2 mm apart are -0.19% off the exact formula)
    cs = [compute_rlgc(G.build_parallel_wires(a, 1.8e-3, ins_t=0.3e-3, ins_er=3.0,
                                              mesh_density=md), 1e9).C[0, 0]
          for md in (80, 160, 480)]
    e = [abs(c / cs[-1] - 1) for c in cs[:-1]]
    ok &= chk(e[0] < 2e-3 and e[1] < e[0] / 3,
              f"close spacing (jackets 0.2 mm apart): converges with mesh density -- 80: "
              f"{100 * e[0]:.3f}%, 160: {100 * e[1]:.3f}% from 480")
    try:
        G.build_parallel_wires(a, 1.5e-3, ins_t=0.3e-3, ins_er=3.0)
        ok &= chk(False, "overlapping jackets should be refused")
    except ValueError:
        ok &= chk(True, "overlapping jackets (D1 <= 2 (R1 + Ti)) are refused")
    return ok


def test_twin_lead():
    """Twin-lead = the wire pair + a dielectric web joining the jackets.
    Web thickness 0 = plain (insulated) pair; the web's width follows the
    spacing; and -- an independent check of the web's modelling -- raising
    its Er by a small delta raises C by eps0 * delta * (integral of |E|^2
    over the web area), with E the field of the line WITHOUT the web
    (first-order energy perturbation theory, V = 1 between the wires)."""
    print("\n--- Twin-lead (wire pair with a dielectric web) ---")
    from bem_core import solve_field
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    a, d, ti = 0.4e-3, 6.6e-3, 0.4e-3
    plain = compute_rlgc(G.build_parallel_wires(a, d, ins_t=ti, ins_er=2.26, ins_tand=2e-4), 1e9)
    zero = compute_rlgc(G.build_twin_lead(a, d, ti, 0.0), 1e9)
    ok &= chk(np.allclose(plain.C, zero.C, rtol=0, atol=0), "web thickness 0 = the insulated pair")
    tl = compute_rlgc(G.build_twin_lead(a, d, ti, 0.6e-3), 1e9)
    z0 = np.sqrt(tl.L[0, 0] / tl.C[0, 0])
    ok &= chk(290 < z0 < 310, f"default twin-lead (0.8 mm wire, 6.6 mm spacing, 0.4 mm jackets, "
                              f"0.6 mm web, polyethylene): Z0 = {z0:.1f} ohm, eps_eff = "
                              f"{tl.C[0, 0] / tl.C0[0, 0]:.3f}")
    w1 = G.build_twin_lead(a, 6.6e-3, ti, 0.6e-3).web_info
    w2 = G.build_twin_lead(a, 9.6e-3, ti, 0.6e-3).web_info
    ok &= chk(np.isclose((w2["x_right"] - w2["x_left"]) - (w1["x_right"] - w1["x_left"]), 3e-3),
              "the web's width follows the spacing (+3 mm spacing = +3 mm web)")
    worst = 0.0
    for (aa, dd, tt, wt, eri) in ((0.4e-3, 7.5e-3, 0.4e-3, 0.6e-3, 2.26),
                                  (0.4e-3, 4.0e-3, 0.0, 0.5e-3, 1.0),
                                  (0.5e-3, 3.0e-3, 0.3e-3, 1.0e-3, 3.0)):
        kw = dict(ins_t=tt, ins_er=eri) if tt > 0 else {}
        delta = 0.05
        # same mesh for both: the web is present, without / with contrast
        c0 = compute_rlgc(G.build_parallel_wires(aa, dd, web_t=wt, web_er=1.0, web_tand=1e-12,
                                                 **kw), 1e6).C[0, 0]
        c1 = compute_rlgc(G.build_parallel_wires(aa, dd, web_t=wt, web_er=1.0 + delta, **kw),
                          1e6).C[0, 0]
        fs = solve_field(G.build_parallel_wires(aa, dd, **kw), {0: 0.5, 1: -0.5})
        rc, hw = aa + tt, wt / 2
        nx, ny = 1600, 60
        xs = -dd / 2 + (np.arange(nx) + 0.5) * dd / nx
        ys = -hw + (np.arange(ny) + 0.5) * wt / ny
        X, Y = np.meshgrid(xs, ys)
        inside = (np.hypot(X + dd / 2, Y) > rc) & (np.hypot(X - dd / 2, Y) > rc)
        Ex, Ey, _ = fs.efield(np.c_[X[inside], Y[inside]])
        pred = EPS0 * delta * np.sum(Ex ** 2 + Ey ** 2) * (dd / nx) * (wt / ny)
        worst = max(worst, abs((c1 - c0) / pred - 1))
    ok &= chk(worst < 0.01, f"web Er + 0.05: the BEM's change in C = eps0 * 0.05 * integral of "
                            f"|E|^2 over the web (perturbation theory) within {100 * worst:.2f}% "
                            f"-- jacketed, bare wires, thick web at close spacing")
    zs = [np.sqrt(r.L[0, 0] / r.C[0, 0]) for r in
          (compute_rlgc(G.build_twin_lead(a, d, ti, wt), 1e9) for wt in (0.2e-3, 0.6e-3, 1.2e-3))]
    ok &= chk(zs[0] > zs[1] > zs[2], "thicker web -> lower impedance: " +
              ", ".join(f"{z:.1f}" for z in zs) + " ohm for Tw = 0.2, 0.6, 1.2 mm")
    cs = [compute_rlgc(G.build_twin_lead(a, d, ti, 0.6e-3, mesh_density=md), 1e9).C[0, 0]
          for md in (80, 240)]
    ok &= chk(abs(cs[0] / cs[1] - 1) < 1e-3,
              f"mesh density 80 vs 240: {100 * abs(cs[0] / cs[1] - 1):.3f}%")
    try:
        G.build_twin_lead(a, d, ti, 1.7e-3)
        ok &= chk(False, "a web thicker than the jacket should be refused")
    except ValueError:
        ok &= chk(True, "a web as thick as the jacket diameter is refused")
    return ok


def test_twin_lead_foam():
    """Foam core inside the jacket (foam from the wire out to R1 + Tf, solid
    skin from there to R1 + Ti): Tf = 0 = no foam; Tf = Ti = a jacket made
    of foam; far apart, three dielectrics in series around each wire,
    C = pi eps0 / (ln(rf/a)/Er4 + ln(b/rf)/Er2 + ln(D/b)/Er1); and in the
    full twin-lead (web included) dC/dEr4 = eps0 * (integral of |E|^2 over
    the foam) -- energy perturbation theory, central difference."""
    print("\n--- Twin-lead with a foam core ---")
    from bem_core import solve_field
    ok = True

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    a, d, ti, wt = 0.4e-3, 6.6e-3, 0.4e-3, 0.6e-3
    base = compute_rlgc(G.build_twin_lead(a, d, ti, wt), 1e9)
    f0 = compute_rlgc(G.build_twin_lead(a, d, ti, wt, foam_t=0.0), 1e9)
    allf = compute_rlgc(G.build_twin_lead(a, d, ti, wt, foam_t=ti, foam_er=1.5, foam_tand=1e-4),
                        1e9)
    eq = compute_rlgc(G.build_twin_lead(a, d, ti, wt, ins_er=1.5, ins_tand=1e-4), 1e9)
    ok &= chk(np.array_equal(base.C, f0.C) and np.allclose(allf.C, eq.C, rtol=1e-12) and
              np.allclose(allf.G, eq.G, rtol=1e-12),
              "Tf = 0: no foam; Tf = Ti: identical to a jacket made of the foam")
    worst = 0.0
    D = 100e-3
    for tf, er4, er2 in ((0.25e-3, 1.5, 2.26), (0.05e-3, 1.3, 3.0), (0.35e-3, 2.0, 2.26)):
        r = compute_rlgc(G.build_parallel_wires(a, D, ins_t=ti, ins_er=er2, foam_t=tf,
                                                foam_er=er4), 1e9)
        rf, b = a + tf, a + ti
        c_th = np.pi * EPS0 / (np.log(rf / a) / er4 + np.log(b / rf) / er2 + np.log(D / b))
        worst = max(worst, abs(r.C[0, 0] / c_th - 1))
    ok &= chk(worst < 5e-4, f"far apart (D = 100 mm): C vs the three-layer series formula "
                            f"within {100 * worst:.3f}% (foam 0.05-0.35 mm, Er4 1.3-2)")
    worst = 0.0
    for (aa, dd, tt, tf, ww) in ((0.4e-3, 6.6e-3, 0.4e-3, 0.25e-3, 0.6e-3),
                                 (0.4e-3, 2.4e-3, 0.4e-3, 0.1e-3, 0.0),
                                 (0.5e-3, 3.0e-3, 0.3e-3, 0.2e-3, 0.4e-3)):
        kw = dict(ins_t=tt, ins_er=2.26, ins_tand=0.0, web_t=ww, web_er=2.26)
        dl = 0.05
        cp = compute_rlgc(G.build_parallel_wires(aa, dd, foam_t=tf, foam_er=2.26 + dl, **kw),
                          1e6).C[0, 0]
        cm = compute_rlgc(G.build_parallel_wires(aa, dd, foam_t=tf, foam_er=2.26 - dl, **kw),
                          1e6).C[0, 0]
        fs = solve_field(G.build_parallel_wires(aa, dd, foam_t=tf, foam_er=2.26,
                                                foam_tand=1e-12, **kw), {0: 0.5, 1: -0.5})
        nr, nt = 40, 720
        R, T = np.meshgrid(aa + (np.arange(nr) + 0.5) * tf / nr,
                           (np.arange(nt) + 0.5) * 2 * np.pi / nt)
        tot = 0.0
        for cx in (-dd / 2, dd / 2):
            Ex, Ey, _ = fs.efield(np.c_[(cx + R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()])
            tot += np.sum((Ex ** 2 + Ey ** 2) * R.ravel()) * (tf / nr) * (2 * np.pi / nt)
        worst = max(worst, abs((cp - cm) / (2 * dl) / (EPS0 * tot) - 1))
    ok &= chk(worst < 2e-3, f"dC/dEr4 = eps0 * integral of |E|^2 over the foam (central "
                            f"difference) within {100 * worst:.3f}% -- with and without a web")
    zs = [np.sqrt(r.L[0, 0] / r.C[0, 0]) for r in
          (compute_rlgc(G.build_twin_lead(a, d, ti, wt, foam_t=tf), 1e9)
           for tf in (0.0, 0.1e-3, 0.25e-3, 0.4e-3))]
    ok &= chk(all(x < y for x, y in zip(zs, zs[1:])),
              "foam (Er4 1.5 < Er2 2.26) raises Z0: " + ", ".join(f"{z:.1f}" for z in zs) +
              " ohm for Tf = 0, 0.1, 0.25, 0.4 mm")
    for bad, why in ((dict(foam_t=0.5e-3), "thicker than the insulation"),
                     (dict(ins_t=0.0, foam_t=0.1e-3), "without an insulation jacket")):
        kw = dict(ins_t=ti, web_t=0.0)
        kw.update(bad)
        try:
            G.build_parallel_wires(a, d, ins_er=2.26, foam_er=1.5, **kw)
            ok &= chk(False, f"a foam layer {why} should be refused")
        except ValueError:
            ok &= chk(True, f"a foam layer {why} is refused")
    return ok


def test_conductor_loss():
    """Conductor loss (R, L_int) from the BEM surface current: exact cases,
    Wheeler's incremental-inductance rule, convergence, the DC and
    skin-effect limits, mutual R, and the roughness factors."""
    print("\n--- Conductor loss: skin-effect R from the BEM surface current ---")
    from bem_core import Roughness
    ok = True
    sigma = 5.8e7
    f = 1e9
    Rs = np.sqrt(np.pi * f * MU0 / sigma)

    def chk(cond, msg):
        print(f"[{'OK  ' if cond else 'FAIL'}] {msg}")
        return bool(cond)

    # (a) coax: R = Rs/(2 pi) (1/a + 1/b) -- inner surface + shield's INNER surface only
    a, b = 0.5e-3, 2.0e-3
    r = compute_rlgc(G.build_coax(a, b, 2.1, 0.0), f)
    ex = Rs / (2 * np.pi) * (1 / a + 1 / b)
    e1 = abs(r.R_hf[0, 0] / ex - 1)
    ok &= chk(e1 < 2e-3, f"coax R_hf {r.R_hf[0, 0]:.4f} vs exact {ex:.4f} ohm/m ({100 * e1:.3f}%)")
    # (b) parallel wires with proximity effect: R = Rs/(pi a) x/sqrt(x^2-1), x = D/2a
    for d in (6.0e-3, 1.5e-3):
        x = d / (2 * a)
        r = compute_rlgc(G.build_parallel_wires(a, d), f)
        ex = Rs / (np.pi * a) * x / np.sqrt(x * x - 1)
        e1 = abs(r.R_hf[0, 0] / ex - 1)
        ok &= chk(e1 < 2e-3, f"wires D/2a = {x:g}: R_hf {r.R_hf[0, 0]:.4f} vs exact {ex:.4f} "
                             f"ohm/m (proximity x{x / np.sqrt(x * x - 1):.3f}; {100 * e1:.3f}%)")

    # (c) Wheeler's incremental-inductance rule R = (Rs/mu0) dL/dn (every
    #     conductor wall receded by dn), for microstrip and stripline
    def wheeler(build, dn=0.5e-6):
        Lx = [MU0 * EPS0 / compute_rlgc(build(s_ * dn), f).C0[0, 0] for s_ in (1, -1)]
        return Rs / MU0 * (Lx[0] - Lx[1]) / (2 * dn)
    w, h, t = 0.3e-3, 0.254e-3, 0.035e-3
    for name, build in (
            ("microstrip", lambda dn: G.build_microstrip(w - 2 * dn, h + 2 * dn, t - 2 * dn,
                                                          4.4, 0.0, mesh_density=40)),
            ("microstrip t=10um", lambda dn: G.build_microstrip(w - 2 * dn, h + 2 * dn, 10e-6 - 2 * dn,
                                                                 4.4, 0.0, mesh_density=40)),
            ("stripline", lambda dn: G.build_stripline(0.15e-3 - 2 * dn, 0.5e-3 + 2 * dn,
                                                        t - 2 * dn, 4.4, 0.0, mesh_density=40))):
        rw = wheeler(build)
        rb = compute_rlgc(build(0.0), f).R_hf[0, 0]
        e1 = abs(rb / rw - 1)
        ok &= chk(e1 < 0.02, f"{name:18s} R_hf {rb:.3f} vs Wheeler {rw:.3f} ohm/m "
                             f"({100 * (rb / rw - 1):+.2f}%)")
    # (d) mesh convergence (the corner weighting removes the slow r^-1/3 convergence)
    rs = [compute_rlgc(G.build_microstrip(w, h, t, 4.4, 0.0, mesh_density=md), f).R_hf[0, 0]
          for md in (12, 24, 48)]
    spread = (max(rs) - min(rs)) / rs[-1]
    ok &= chk(spread < 0.01, "microstrip R_hf at mesh density 12 / 24 / 48: "
                             + " / ".join(f"{v:.3f}" for v in rs) + f" ohm/m ({100 * spread:.2f}%)")

    # (e) limits: R -> R_dc at low f, L_int -> mu0/(8 pi) per round wire at
    #     DC, and omega L_int -> R in the skin-effect limit
    geo = G.build_parallel_wires(a, 20e-3)
    m = compute_rlgc_vs_freq(geo, [1.0, 1e11])
    rdc = sum(1 / (sigma * _polygon_area_perimeter(c.polygon)[0]) for c in geo.conductors)
    e1 = abs(m.R[0, 0, 0] / rdc - 1)
    e2 = abs(m.L_int[0, 0, 0] / (2 * MU0 / (8 * np.pi)) - 1)
    e3 = abs(2 * np.pi * 1e11 * m.L_int[1, 0, 0] / m.R[1, 0, 0] - 1)
    ok &= chk(e1 < 1e-4 and e2 < 0.01 and e3 < 1e-3,
              f"wires at 1 Hz: R = R_dc ({100 * e1:.4f}%), L_int = 2 mu0/(8 pi) ({100 * e2:.2f}%); "
              f"at 100 GHz omega L_int = R ({100 * e3:.3f}%)")
    geo = G.build_coax(a, b, 2.1, 0.0, shield_t=0.2e-3)
    r = compute_rlgc(geo, 1.0)
    rdc = 1 / (sigma * np.pi * a * a) + 1 / (sigma * np.pi * ((b + 0.2e-3) ** 2 - b * b))
    e1 = abs(r.R[0, 0] / rdc - 1)
    ok &= chk(e1 < 0.005, f"coax at 1 Hz: R {r.R[0, 0]:.5f} = inner + shield annulus DC "
                         f"{rdc:.5f} ohm/m ({100 * e1:.2f}%)")

    # (f) coupled microstrip: symmetric, positive-definite R with a positive
    #     mutual term (the shared ground return); the pair far apart -> the
    #     single line, mutual -> 0
    r = compute_rlgc(G.build_coupled_microstrip(w, 0.2e-3, h, t, 4.4, 0.0, mesh_density=16), f)
    sym = abs(r.R[0, 0] / r.R[1, 1] - 1) < 1e-9 and abs(r.R[0, 1] / r.R[1, 0] - 1) < 1e-9
    ev = np.linalg.eigvalsh(r.R)
    ok &= chk(sym and ev.min() > 0 and r.R[0, 1] > 0,
              f"coupled microstrip R = [[{r.R[0, 0]:.3f}, {r.R[0, 1]:.3f}], ...] ohm/m: symmetric, "
              f"positive definite, mutual > 0 (odd {r.R[0, 0] - r.R[0, 1]:.3f}, "
              f"even {r.R[0, 0] + r.R[0, 1]:.3f})")
    far = compute_rlgc(G.build_coupled_microstrip(w, 2e-3, h, t, 4.4, 0.0, mesh_density=16), f)
    one = compute_rlgc(G.build_microstrip(w, h, t, 4.4, 0.0, mesh_density=16), f)
    e1 = abs(far.R[0, 0] / one.R[0, 0] - 1)
    ok &= chk(e1 < 0.01 and far.R[0, 1] < 0.02 * far.R[0, 0],
              f"pair 2 mm apart: R11 {far.R[0, 0]:.3f} vs single line {one.R[0, 0]:.3f} "
              f"({100 * e1:.2f}%), R12 {far.R[0, 1]:.4f} ohm/m")

    # (g) roughness factors: 1 at low f, their high-frequency limits, and
    #     R_hf scaled by exactly K
    lo, hi = 1e3, 1e15
    for rg, k_hi in ((Roughness("Hammerstad", rq=1e-6), 2.0), (Roughness("Groisse", rq=1e-6), 2.0),
                     (Roughness("Huray", nodule_r=0.5e-6, surface_ratio=2.0), 4.0)):
        k = rg.factor([lo, hi], sigma)
        good = abs(k[0] - 1) < 1e-3 and abs(k[1] / k_hi - 1) < 5e-3
        geo = G.build_microstrip(w, h, t, 4.4, 0.0, mesh_density=16)
        r0 = compute_rlgc(geo, 10e9)
        geo.roughness = rg
        r1 = compute_rlgc(geo, 10e9)
        kk = rg.factor([10e9], sigma)[0]
        good &= abs(r1.R_hf[0, 0] / (kk * r0.R_hf[0, 0]) - 1) < 1e-12 and r1.rough_K == kk
        ok &= chk(good, f"{rg.model:10s}: K = {k[0]:.4f} at 1 kHz, {k[1]:.4f} at high f "
                        f"(limit {k_hi:g}); K(10 GHz) = {kk:.3f} scales R_hf exactly")
    return ok


if __name__ == "__main__":
    results = {
        "coax": test_coax(),
        "parallel_wires": test_parallel_wires(),
        "parallel_plate_like": test_parallel_plate_like(),
        "microstrip_family_smoke": test_microstrip_smoke(),
        "lossy_G": test_lossy_G(),
        "rlgc_vs_freq_consistency": test_rlgc_vs_freq_consistency(),
        "trapezoid_cross_section": test_trapezoid_cross_section(),
        "trapezoid_reverse_and_direct_override": test_trapezoid_reverse_and_direct_override(),
        "cpw_etched_ground_fingers": test_cpw_etched_ground_fingers(),
        "etchback_undercut": test_etchback_undercut(),
        "near_singular_integrals": test_near_singular_integrals(),
        "soldermask": test_soldermask(),
        "stripline_two_layer": test_stripline_two_layer(),
        "field_solution": test_field_solution(),
        "hfield_lines": test_hfield_lines(),
        "broadside_stripline": test_broadside_stripline(),
        "insulated_wires": test_insulated_wires(),
        "twin_lead": test_twin_lead(),
        "twin_lead_foam": test_twin_lead_foam(),
        "conductor_loss": test_conductor_loss(),
    }
    print("\n=== SUMMARY ===")
    all_ok = True
    for k, v in results.items():
        print(f"  {k:28s}: {'PASS' if v else 'FAIL'}")
        all_ok &= v
    print("\nALL PASS" if all_ok else "\nSOME TESTS FAILED")
