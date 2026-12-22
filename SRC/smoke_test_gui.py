# smoke_test_gui.py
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

"""Headless smoke test: drive the Tkinter GUI programmatically (under Xvfb)
for every preset, exercising Preview, Solve, and the "Save results to file"
report generation (the file dialog itself is skipped since it needs a user,
but the exact same report-building/writing code path is exercised)."""
import re
import os
import sys
import tempfile
import tkinter as tk
import traceback
import numpy as np
from gui_app import App, GEOM_PARAMS, LEN, UNIT_SCALES, SParamDialog, build_geometry
import sparams


def _check_units_roundtrip(app):
    """Regression guard for mils/mm support: switching the global length-unit
    selector must convert every LEN-type field's displayed number so the
    underlying SI (meters) value is unchanged, and switching back must
    recover the original displayed numbers (round-trip)."""
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    assert app.length_unit_var.get() == "mm"
    before_si = app._collect_vals()

    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    app.update()
    after_mils_si = app._collect_vals()
    for key, (var, scale) in app.param_vars.items():
        if scale == LEN:
            rel_err = abs(after_mils_si[key] - before_si[key]) / max(abs(before_si[key]), 1e-30)
            assert rel_err < 1e-9, f"mils conversion changed SI value for {key}: {rel_err}"
    # label should now show "(mils)"
    lbl, label = app.param_label_widgets["w_t"]
    assert "(mils)" in lbl.cget("text")

    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.update()
    after_roundtrip = app._collect_vals()
    for key, (var, scale) in app.param_vars.items():
        if scale == LEN:
            rel_err = abs(after_roundtrip[key] - before_si[key]) / max(abs(before_si[key]), 1e-30)
            assert rel_err < 1e-9, f"mm round-trip changed SI value for {key}: {rel_err}"
    print(f"[OK] Length-unit mm<->mils round-trip preserves SI values "
          f"(checked {sum(1 for _, s in app.param_vars.values() if s == LEN)} LEN fields)")

    # A solve run entirely in mils should reproduce the mm-based result
    # (same physical geometry, different entry unit).
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.update()
    app.on_preview()
    app.on_solve()
    app.update()
    c_mm = app.last_result.C[0, 0]

    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    app.update()
    app.on_preview()
    app.on_solve()
    app.update()
    c_mils = app.last_result.C[0, 0]
    rel_err = abs(c_mils - c_mm) / abs(c_mm)
    assert rel_err < 1e-6, f"Solve result differs between mm and mils entry: {rel_err}"
    print(f"[OK] Microstrip solve gives identical C whether entered in mm or mils "
          f"(C={c_mm:.6g} F/m, rel diff {rel_err:.2e})")

    # reset to mm for the rest of the smoke test
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.update()


def _check_plot_axis_units(app):
    """Regression guard: the cross-section plot's axis labels must say
    whichever length unit is currently selected (not meters), and switching
    units must relabel an already-drawn plot immediately."""
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.update()
    app.on_preview()
    app.update()
    assert app.ax.get_xlabel() == "x (mm)", app.ax.get_xlabel()
    assert app.ax.get_ylabel() == "y (mm)", app.ax.get_ylabel()
    assert "(m)" not in app.ax.get_xlabel().replace("(mm)", "").replace("(mils)", "")

    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    app.update()
    assert app.ax.get_xlabel() == "x (mils)", app.ax.get_xlabel()
    assert app.ax.get_ylabel() == "y (mils)", app.ax.get_ylabel()

    # tick positions must be round numbers IN THE DISPLAYED UNIT -- not
    # round meters relabeled (which in mils gives 3.937, 7.874, ...) --
    # for several presets, both units, and a zoomed-in view
    import math

    def nice(unit):
        app.canvas.draw()
        s = UNIT_SCALES[unit]
        for axis in (app.ax.xaxis, app.ax.yaxis):
            vmin, vmax = axis.get_view_interval()
            ticks = [v / s for v in axis.get_majorticklocs() if vmin <= v <= vmax]
            assert len(ticks) >= 3, ticks
            step = ticks[1] - ticks[0]
            mant = step / 10 ** math.floor(math.log10(step))
            assert any(abs(mant - m) < 1e-6 for m in (1, 2, 2.5, 5, 10)), (unit, ticks)
            for v in ticks:
                assert abs(v / step - round(v / step)) < 1e-6, (unit, ticks)
            labels = [t.get_text() for t in axis.get_ticklabels() if t.get_text()]
            assert all(len(l.lstrip("-").replace(".", "")) <= 4 for l in labels), labels
        return True

    for preset in ("Microstrip", "Grounded Coplanar Waveguide (CPWG)", "Coupled Stripline", "Coaxial"):
        app.preset_var.set(preset)
        app._on_preset_change()
        app.update()
        for unit in ("mils", "mm"):
            app.length_unit_var.set(unit)
            app._on_length_unit_change()
            app.update()
            nice(unit)
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    x0, x1 = app.ax.get_xlim()
    y0, y1 = app.ax.get_ylim()
    app.ax.set_xlim(x0 / 13, x1 / 13)
    app.ax.set_ylim(y0 / 13 + (y1 - y0) * 0.25, y1 / 13 + (y1 - y0) * 0.25)
    nice("mils")
    assert "mils" in app.ax.format_coord(1e-4, 1e-4)

    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    # converting units must not leave float noise in the fields
    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    app.param_vars["t"][0].set(1.38)
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    shown = app.tk.globalgetvar(app.param_vars["t"][0]._name)
    assert str(shown) in ("0.035052", "0.035052000000000003") or float(shown) == 0.035052, shown
    assert len(str(app.param_vars["t"][0].get())) <= 10, app.param_vars["t"][0].get()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print("[OK] Cross-section plot axis labels follow the Length units selector; tick "
          "positions are round numbers in the displayed unit (mm and mils, zoomed too)")


def _check_trapezoid_etch_factor(app):
    """Regression guard for the trapezoidal (etched) trace cross-section
    feature: setting the GUI's "etch_factor" field should (a) actually
    change the solved result the same way calling geometries.py directly
    with the same etch_factor does, (b) leave etch_factor=0 (the default)
    exactly as before (checked elsewhere by every other preset's smoke
    test, which all run with etch_factor=0), and (c) show up in the
    results report only when the trace is actually trapezoidal. Also
    checks that round-conductor presets (Coaxial, Parallel Wires) don't
    even offer the field, since etching doesn't apply to round wires."""
    import geometries as G

    assert "etch_factor" not in dict((k, 0) for k, *_ in GEOM_PARAMS["Coaxial"])
    assert "etch_factor" not in dict((k, 0) for k, *_ in GEOM_PARAMS["Parallel Wires"])

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()

    var, _ = app.param_vars["etch_factor"]
    var.set(0.0)
    app.on_preview()
    app.on_solve()
    app.update()
    c_rect = app.last_result.C[0, 0]
    report_rect = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    assert "Trapezoidal (etched)" not in report_rect, "rectangular trace should not get a trapezoid note"

    var.set(2.5)
    app.on_preview()
    app.on_solve()
    app.update()
    c_trap = app.last_result.C[0, 0]
    report_trap = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    assert "Trapezoidal (etched)" in report_trap, "trapezoidal trace should get a trapezoid note in the report"
    assert c_trap < c_rect, f"trapezoid (etched) trace should have less capacitance: {c_trap} vs {c_rect}"

    # cross-check against calling geometries.py directly with the same
    # (SI-unit) parameters the GUI just used
    vals = app._collect_vals()
    geo_direct = G.build_microstrip(vals["w_b"], vals["h"], vals["t"], float(app.er_var.get()),
                                     float(app.tand_var.get()), mesh_density=int(vals["mesh_density"]),
                                     etch_factor=vals["etch_factor"])
    from bem_core import compute_rlgc
    res_direct = compute_rlgc(geo_direct, freq_hz=float(app.freq_var.get()) * 1e9)
    rel_err = abs(res_direct.C[0, 0] - c_trap) / c_trap
    assert rel_err < 1e-9, f"GUI etch_factor path disagrees with direct geometries.py call: {rel_err:.3e}"

    var.set(0.0)  # reset for the rest of the smoke test
    app.on_preview()
    app.update()

    # CPW: the coplanar ground fingers are etched along with the signal
    # trace and must show up in the report's trapezoid section
    app.preset_var.set("Coplanar Waveguide (CPW)")
    app._on_preset_change()
    app.update()
    cpw_ef, _ = app.param_vars["etch_factor"]
    cpw_ef.set(2.5)
    app.on_preview()
    app.on_solve()
    app.update()
    rep_cpw = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    for nm in ("signal:", "ground_L:", "ground_R:"):
        assert f"  {nm} base width" in rep_cpw, f"etched CPW report should list {nm}"
    cpw_ef.set(0.0)
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print(f"[OK] Trapezoidal trace (etch_factor): rectangular C={c_rect:.6g} F/m, "
          f"trapezoid (EF=2.5) C={c_trap:.6g} F/m, GUI matches direct call (rel err {rel_err:.2e})")


def _check_trace_shape_fields(app):
    """Trace cross-section fields: top width, bottom width, etchback x/2
    (top) and undercut x/2 (bottom), plus the etch factor as an alternative
    to etchback. Equal widths -> etchback/undercut/etch factor trim the top/
    bottom on both sides; different widths -> used as entered, the others
    ignored with a note. The old top-width override field is gone."""
    import geometries as G
    from bem_core import compute_rlgc

    pcb = ("Microstrip", "Coupled Microstrip", "Coplanar Waveguide (CPW)",
           "Grounded Coplanar Waveguide (CPWG)", "Coupled CPW", "Coupled CPWG",
           "Stripline", "Coupled Stripline", "Broadside Coupled Stripline")
    shape = ("w_t", "w_b", "etchback", "undercut", "etch_factor")
    for preset in GEOM_PARAMS:
        keys = [k for k, *_ in GEOM_PARAMS[preset]]
        assert "w_top" not in keys and "w" not in keys, preset
        assert all(k in keys for k in shape) == (preset in pcb), preset
        # layout: cross-section fields grouped first, model/mesh controls last
        if preset in pcb:
            assert keys[:5] == list(shape), (preset, keys[:5])
        tail = [k for k in keys if k in ("wsub_factor", "mesh_density")]
        assert keys[len(keys) - len(tail):] == tail, (preset, keys)

    def widths(geo, name):
        p = next(c for c in geo.conductors if c.name == name).polygon
        ys = p[:, 1]
        bot = p[np.isclose(ys, ys.min()), 0]
        top = p[np.isclose(ys, ys.max()), 0]
        return top.max() - top.min(), bot.max() - bot.min()

    def settle():
        app.on_preview()
        app.update()

    # the example: 5 mil top & bottom, 0.5 mil etchback -> 4 mil top, 5 mil bottom
    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    v = {k: app.param_vars[k][0] for k in shape}
    MIL = 25.4e-6
    v["w_t"].set(5.0); v["w_b"].set(5.0); v["etchback"].set(0.5)
    settle()
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - 4 * MIL) < 1e-12 and abs(wb - 5 * MIL) < 1e-12, (wt / MIL, wb / MIL)

    # undercut trims the bottom; both together
    v["etchback"].set(0.0); v["undercut"].set(0.25)
    settle()
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - 5 * MIL) < 1e-12 and abs(wb - 4.5 * MIL) < 1e-12, (wt / MIL, wb / MIL)
    v["etchback"].set(0.5)
    settle()
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - 4 * MIL) < 1e-12 and abs(wb - 4.5 * MIL) < 1e-12, (wt / MIL, wb / MIL)

    # etch factor instead of etchback (with undercut still applied):
    # T = 0.035 mm entered in mils; EF = T/(x/2) -> x/2 = T/EF
    v["etchback"].set(0.0); v["etch_factor"].set(2.0)
    settle()
    t_m = app._collect_vals()["t"]
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - (5 * MIL - t_m)) < 1e-12 and abs(wb - 4.5 * MIL) < 1e-12, (wt / MIL, wb / MIL)

    # etch factor AND etchback together: reported, nothing redrawn
    geo_before = app.last_geo
    v["etchback"].set(0.2)
    settle()
    assert app.last_geo is geo_before and "not both" in app.status_var.get(), app.status_var.get()
    v["etchback"].set(0.0); v["etch_factor"].set(0.0); v["undercut"].set(0.0)
    settle()

    # different widths: used as entered, etchback ignored with a note
    v["w_t"].set(4.2); v["w_b"].set(5.0); v["etchback"].set(0.5)
    settle()
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - 4.2 * MIL) < 1e-12 and abs(wb - 5 * MIL) < 1e-12, (wt / MIL, wb / MIL)
    assert "ignored" in app.status_var.get(), app.status_var.get()
    app.on_solve()
    app.update()
    rep = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    assert "etchback / undercut / etch factor are ignored" in rep
    vals = app._collect_vals()
    direct = G.build_microstrip(vals["w_b"], vals["h"], vals["t"], float(app.er_var.get()),
                                float(app.tand_var.get()), mesh_density=int(vals["mesh_density"]),
                                w_top=vals["w_t"])
    err = abs(compute_rlgc(direct, freq_hz=float(app.freq_var.get()) * 1e9).C[0, 0]
              - app.last_result.C[0, 0]) / app.last_result.C[0, 0]
    assert err < 1e-9, err
    # a wider top than bottom works too
    v["w_t"].set(5.6)
    settle()
    wt, wb = widths(app.last_geo, "signal")
    assert abs(wt - 5.6 * MIL) < 1e-12 and abs(wb - 5 * MIL) < 1e-12

    # CPW: ground fingers get the same per-edge trims as the signal
    app.preset_var.set("Coplanar Waveguide (CPW)")
    app._on_preset_change()
    app.update()
    vc = {k: app.param_vars[k][0] for k in shape}
    g_w = app._collect_vals()["g_w"]
    vc["etchback"].set(0.5); vc["undercut"].set(0.25)
    settle()
    st, sb = widths(app.last_geo, "signal")
    gt, gb = widths(app.last_geo, "ground_L")
    w_nom = app._collect_vals()["w_t"]
    assert abs((w_nom - st) - 1.0 * MIL) < 1e-12 and abs((w_nom - sb) - 0.5 * MIL) < 1e-12
    assert abs((g_w - gt) - 1.0 * MIL) < 1e-12 and abs((g_w - gb) - 0.5 * MIL) < 1e-12

    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print(f"[OK] Trace shape fields: 5 mil top/bottom + 0.5 mil etchback -> 4 mil top; undercut "
          f"trims the bottom; etch factor works as an alternative (conflict reported); different "
          f"widths used as entered with a note (GUI matches direct call, rel err {err:.1e}); "
          f"CPW ground fingers get the same trims")

def _check_soldermask(app):
    """Regression guard for the soldermask/conformal-coating feature
    (Polar-style C1 = coating above substrate, C2 = coating above trace):
    the GUI's mask_c1/mask_c2/mask_er/mask_tand fields must (a) leave
    C1 = C2 = 0 (the default) uncoated with no coating note in the report,
    (b) drive the solved result exactly as calling geometries.py directly
    does, for both a conformal (C2 > 0) and a flat-slab (C2 = 0) coating,
    and report the model and per-trace coating thickness, and (c) only be
    offered on presets with exposed top-layer copper."""
    import geometries as G
    from bem_core import compute_rlgc

    fields = ("mask_c1", "mask_c2", "mask_er", "mask_tand")
    for preset in ("Microstrip", "Coupled Microstrip", "Coplanar Waveguide (CPW)",
                   "Grounded Coplanar Waveguide (CPWG)", "Coupled CPW", "Coupled CPWG"):
        keys = dict((k, 0) for k, *_ in GEOM_PARAMS[preset])
        assert all(f in keys for f in fields), f"{preset} should offer the coating fields"
    for preset in ("Stripline", "Coupled Stripline", "Coaxial", "Parallel Wires"):
        keys = dict((k, 0) for k, *_ in GEOM_PARAMS[preset])
        assert not any(f in keys for f in fields), \
            f"{preset} should NOT offer coating fields (no exposed top-layer copper / round conductors)"

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    c1_var, _ = app.param_vars["mask_c1"]
    c2_var, _ = app.param_vars["mask_c2"]
    er_var, _ = app.param_vars["mask_er"]
    tand_var, _ = app.param_vars["mask_tand"]
    t_disp = app.param_vars["t"][0].get()   # in the active display unit

    def solve():
        app.on_preview()
        app.on_solve()
        app.update()
        return (app.last_result.C[0, 0],
                app._build_report_text(app.last_result, app.last_geo, app.last_meta))

    def direct():
        vals = app._collect_vals()
        geo = G.build_microstrip(vals["w_b"], vals["h"], vals["t"], float(app.er_var.get()),
                                 float(app.tand_var.get()), mesh_density=int(vals["mesh_density"]),
                                 mask_c1=vals["mask_c1"], mask_c2=vals["mask_c2"],
                                 mask_er=vals["mask_er"], mask_tand=vals["mask_tand"])
        return compute_rlgc(geo, freq_hz=float(app.freq_var.get()) * 1e9).C[0, 0]

    # (a) uncoated default
    c1_var.set(0.0)
    c2_var.set(0.0)
    c_bare, rep = solve()
    assert "Soldermask / conformal coating:" not in rep, "uncoated build should not get a coating note"

    # (b1) conformal: C1 = 0.5 t over the substrate, C2 = 0.5 t over the trace
    er_var.set(3.5)
    tand_var.set(0.02)
    c1_var.set(0.5 * t_disp)
    c2_var.set(0.5 * t_disp)
    c_conf, rep = solve()
    assert "Model: conformal" in rep and "fully coated" in rep, rep
    assert "coating above top" in rep, rep
    assert c_conf > c_bare, f"coating should raise capacitance: {c_conf} vs {c_bare}"
    err_conf = abs(direct() - c_conf) / c_conf
    assert err_conf < 1e-9, f"GUI conformal-coating path disagrees with direct call: {err_conf:.3e}"

    # (b2) flat slab thinner than the trace (C2 = 0): trace pokes through
    c2_var.set(0.0)
    c_flat, rep = solve()
    assert "Model: flat slab" in rep and "partly coated" in rep, rep
    assert c_bare < c_flat < c_conf, (c_bare, c_flat, c_conf)
    err_flat = abs(direct() - c_flat) / c_flat
    assert err_flat < 1e-9, f"GUI flat-slab path disagrees with direct call: {err_flat:.3e}"

    c1_var.set(0.0)  # reset for the rest of the smoke test
    c2_var.set(0.0)
    app.on_preview()
    app.update()
    print(f"[OK] Soldermask / coating: bare C={c_bare:.6g}, flat slab C={c_flat:.6g}, "
          f"conformal C={c_conf:.6g} F/m; GUI matches direct calls "
          f"(rel err {max(err_conf, err_flat):.2e})")


def _check_twin_lead(app):
    """Twin-Lead preset: fields (Tw / Er3 for the web, separate from the
    jacket's Er2), GUI geometry = direct builder call, ~300 ohm defaults,
    the web's width follows the spacing when D1 is edited, web material
    rows in the Monte Carlo only with a web, web too thick reported."""
    import geometries as G
    from bem_core import compute_rlgc
    from gui_app import MonteCarloDialog, sweep_parameter_catalog
    P = "Twin-Lead"
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.preset_var.set(P)
    app._on_preset_change()
    app.dielectric_combo.set("Air / vacuum")
    app._on_dielectric_preset()
    app.on_preview()
    app.update()
    keys = [k for k, *_ in GEOM_PARAMS[P]]
    assert keys == ["a", "d", "ins_t", "ins_er", "ins_tand", "foam_t", "foam_er", "foam_tand",
                    "web_t", "web_er", "web_tand", "mesh_density"], keys
    geo = app.last_geo
    assert geo.web_info["webbed"] and [geo.regions[i].name for i, _ in geo.plot_region_fill] == [
        "web", "insulation_1", "insulation_2"]
    ref = G.build_twin_lead(0.4e-3, 6.6e-3, 0.4e-3, 0.6e-3, sigma=5.8e7)
    a_, b_ = compute_rlgc(geo, 1e9), compute_rlgc(ref, 1e9)
    assert np.allclose(a_.C, b_.C, rtol=1e-12) and np.allclose(a_.G, b_.G, rtol=1e-12)
    z0 = float(np.sqrt(a_.L[0, 0] / a_.C[0, 0]))
    assert 290 < z0 < 310, z0
    w0 = geo.web_info["x_right"] - geo.web_info["x_left"]
    app.param_vars["d"][0].set(8.6)
    app.on_preview()
    app.update()
    w1 = app.last_geo.web_info["x_right"] - app.last_geo.web_info["x_left"]
    assert np.isclose(w1 - w0, 2e-3), (w0, w1)
    m = MonteCarloDialog(app)
    app.update()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert rows["web_t"]["use"].get() and "disabled" not in rows["web_er"]["check"].state()
    assert "disabled" in rows["foam_er"]["check"].state()          # no foam by default
    m._on_close()
    # foam core: GUI = direct call, foam regions, Monte Carlo foam rows
    app.param_vars["foam_t"][0].set(0.25)
    app.on_preview()
    app.update()
    geo_f = app.last_geo
    assert geo_f.foam_info["foamed"] and {"foam_1", "foam_2"} <= {
        geo_f.regions[i].name for i, _ in geo_f.plot_region_fill}
    ref_f = G.build_twin_lead(0.4e-3, 8.6e-3, 0.4e-3, 0.6e-3, sigma=5.8e7, foam_t=0.25e-3,
                              foam_er=1.5, foam_tand=0.0001)
    assert np.allclose(compute_rlgc(geo_f, 1e9).C, compute_rlgc(ref_f, 1e9).C, rtol=1e-12)
    m = MonteCarloDialog(app)
    app.update()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert rows["foam_t"]["use"].get() and "disabled" not in rows["foam_er"]["check"].state()
    m._on_close()
    app.param_vars["foam_t"][0].set(0.5)                      # thicker than Ti
    app.on_preview()
    app.update()
    assert "can't be thicker" in app.status_var.get(), app.status_var.get()
    app.param_vars["foam_t"][0].set(0.0)
    app.param_vars["web_t"][0].set(0.0)
    app.on_preview()
    app.update()
    m = MonteCarloDialog(app)
    app.update()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert "disabled" in rows["web_er"]["check"].state()
    m._on_close()
    assert "Web thickness Tw (0 = no web)" in [p["label"] for p in sweep_parameter_catalog(P, "mm")]
    app.param_vars["web_t"][0].set(1.7)                      # thicker than the jacket
    app.on_preview()
    app.update()
    assert "thinner than" in app.status_var.get(), app.status_var.get()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.dielectric_combo.set("FR-4 (PCB, ~1 GHz)")
    app._on_dielectric_preset()
    app.update()
    print(f"[OK] Twin-Lead: fields (web Tw / Er3 / loss separate from the jacket, foam core "
          f"Tf / Er4 / loss), GUI = direct call (with and without foam), default Z0 = "
          f"{z0:.1f} ohm, web width follows D1, Monte Carlo web / foam rows, too-thick web "
          f"or foam reported")


def _check_insulated_wires(app):
    """Parallel Wires with insulation: fields (symbols Ti, Er2), the
    material panel is the medium around the wires, GUI geometry = direct
    builder call, jackets drawn in one colour, Monte Carlo rows for the
    jacket material only when there is a jacket, overlapping jackets
    reported without a dialog."""
    import geometries as G
    from bem_core import compute_rlgc
    from gui_app import MonteCarloDialog, sweep_parameter_catalog
    P = "Parallel Wires"
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.preset_var.set(P)
    app._on_preset_change()
    app.update()
    keys = [k for k, *_ in GEOM_PARAMS[P]]
    assert keys == ["a", "d", "ins_t", "ins_er", "ins_tand", "mesh_density"], keys
    assert "around the wires" in app.mat_frame.cget("text")
    assert not getattr(app.last_geo, "insulation_info")["insulated"]          # default: bare
    m = MonteCarloDialog(app)
    app.update()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert rows["ins_t"]["nominal"] == 0 and "disabled" in rows["ins_er"]["check"].state()
    m._on_close()
    app.param_vars["ins_t"][0].set(0.3)
    app.param_vars["ins_er"][0].set(3.0)
    app.param_vars["ins_tand"][0].set(0.002)
    app.on_preview()
    app.update()
    geo = app.last_geo
    assert [geo.regions[i].name for i, _ in geo.plot_region_fill] == ["insulation_1",
                                                                     "insulation_2"]
    fills = [p for p in app.ax.patches if p.get_zorder() == 1]
    assert len(fills) == 2 and fills[0].get_facecolor() == fills[1].get_facecolor()
    er, tand = float(app.er_var.get()), float(app.tand_var.get())
    ref = G.build_parallel_wires(0.5e-3, 6e-3, er_bg=er, tand_bg=tand, sigma=5.8e7,
                                 mesh_density=80, ins_t=0.3e-3, ins_er=3.0, ins_tand=0.002)
    a_, b_ = compute_rlgc(geo, 1e9), compute_rlgc(ref, 1e9)
    assert np.allclose(a_.C, b_.C, rtol=1e-12) and np.allclose(a_.G, b_.G, rtol=1e-12)
    m = MonteCarloDialog(app)
    app.update()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert rows["ins_t"]["use"].get() and rows["ins_er"]["nominal"] == 3.0
    assert "disabled" not in rows["ins_er"]["check"].state()
    m._on_close()
    assert "Insulation thickness Ti (0 = bare wire)" in [
        p["label"] for p in sweep_parameter_catalog(P, "mm")]
    app.param_vars["ins_t"][0].set(2.6)                    # jackets would overlap
    app.on_preview()
    app.update()
    assert "overlap" in app.status_var.get(), app.status_var.get()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print("[OK] Insulated wires: fields Ti / Er2 / loss tangent, medium label, GUI = direct "
          "call, one jacket colour, Monte Carlo rows follow the jacket, overlap reported")


def _check_broadside_stripline(app):
    """Broadside Coupled Stripline preset: fields (with the drawing's
    symbols), GUI geometry = direct builder call, etchback trims the outer
    (etched) face of BOTH traces -- the top of trace 1, the bottom of trace
    2 --, the core's material panel label, the offset, and the preset's
    reach into the sweep / Monte Carlo lists."""
    import geometries as G
    from bem_core import compute_rlgc
    from gui_app import sweep_parameter_catalog, monte_carlo_parameters
    P = "Broadside Coupled Stripline"
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.preset_var.set(P)
    app._on_preset_change()
    app.update()
    keys = [k for k, *_ in GEOM_PARAMS[P]]
    assert keys == ["w_t", "w_b", "etchback", "undercut", "etch_factor", "o", "h1", "h2", "t",
                    "er2", "tand2", "wsub_factor", "mesh_density"], keys
    assert "core" in app.mat_frame.cget("text")
    v = {k: app.param_vars[k][0] for k in keys}
    v["etchback"].set(0.01)
    v["o"].set(0.04)
    v["er2"].set(3.2)
    app.on_preview()
    app.update()
    geo = app.last_geo
    c = {cd.name: np.asarray(cd.polygon) for cd in geo.conductors}
    assert set(c) == {"ground_bottom", "ground_top", "signal_1", "signal_2"}

    def face(poly, which):
        ys = poly[:, 1]
        sel = poly[np.isclose(ys, ys.max() if which == "top" else ys.min()), 0]
        return sel.max() - sel.min(), sel.mean()
    w1_top, x1 = face(c["signal_1"], "top")
    w1_bot, _ = face(c["signal_1"], "bottom")
    w2_bot, x2 = face(c["signal_2"], "bottom")
    w2_top, _ = face(c["signal_2"], "top")
    assert np.isclose(w1_top, 0.08e-3) and np.isclose(w1_bot, 0.1e-3), (w1_top, w1_bot)
    assert np.isclose(w2_bot, 0.08e-3) and np.isclose(w2_top, 0.1e-3), (w2_bot, w2_top)
    assert np.isclose(x2 - x1, 0.04e-3), (x1, x2)              # offset, trace 2 to the right
    # trace 1 on the core's top face, trace 2 under its bottom face
    assert np.isclose(c["signal_1"][:, 1].min(), 0.5e-3) and np.isclose(
        c["signal_2"][:, 1].max(), 0.2e-3)
    assert [geo.regions[i].name for i, _ in geo.plot_region_fill] == [
        "prepreg_lower", "core", "prepreg_upper"]
    ref = G.build_broadside_stripline(0.1e-3, 0.04e-3, 0.3e-3, 0.2e-3, 0.035e-3, 4.4, 0.02,
                                      sigma=5.8e7, mesh_density=18, etchback=0.01e-3, er2=3.2,
                                      tand2=0.02)
    a = compute_rlgc(geo, 1e9)
    b = compute_rlgc(ref, 1e9)
    assert np.allclose(a.C, b.C, rtol=1e-12) and np.allclose(a.L, b.L, rtol=1e-12)
    assert len(app.excitation_combo["values"]) == 4
    labels = [p["label"] for p in sweep_parameter_catalog(P, "mm")]
    assert "Lateral offset O1 (0 = traces aligned)" in labels
    mc = {p["key"] for p in monte_carlo_parameters(P, "mm")}
    assert {"o", "h1", "h2", "w_both", "er2"} <= mc
    app.on_solve()
    app.update()
    rep = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    assert "Z_diff" in rep or "differential" in rep.lower(), rep[:400]
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print(f"[OK] Broadside Coupled Stripline: fields, core label, offset, etchback on both "
          f"traces' outer faces, three layers; GUI = direct call; 4 excitations; sweep / "
          f"Monte Carlo lists; solve + report")


def _check_stripline_stack(app):
    """Regression guard for the two-layer stripline dielectric: the GUI's
    h1/er2/tand2/trace_in_lower fields must drive the solve exactly as a
    direct geometries.py call does, defaults must stay a centered
    homogeneous stripline (eps_eff == er), the report must describe the
    stack, and the fields must only be offered on the stripline presets."""
    import geometries as G
    from bem_core import compute_rlgc

    fields = ("h1", "er2", "tand2", "trace_in_lower")
    for preset in GEOM_PARAMS:
        keys = dict((k, 0) for k, *_ in GEOM_PARAMS[preset])
        has = all(f in keys for f in fields)
        assert has == (preset in ("Stripline", "Coupled Stripline")), preset

    app.preset_var.set("Stripline")
    app._on_preset_change()
    app.update()
    assert "lower layer" in str(app.mat_frame.cget("text"))
    v = {k: app.param_vars[k][0] for k in fields}

    def solve():
        app.on_preview()
        app.on_solve()
        app.update()
        return app.last_result, app._build_report_text(app.last_result, app.last_geo, app.last_meta)

    def direct():
        vals = app._collect_vals()
        geo = G.build_stripline(vals["w_b"], vals["b"], vals["t"], float(app.er_var.get()),
                                float(app.tand_var.get()), mesh_density=int(vals["mesh_density"]),
                                h1=vals["h1"], er2=vals["er2"], tand2=vals["tand2"],
                                trace_in="lower" if vals["trace_in_lower"] else "upper")
        return compute_rlgc(geo, freq_hz=float(app.freq_var.get()) * 1e9).C[0, 0]

    res0, rep0 = solve()
    er = float(app.er_var.get())
    assert abs(res0.eps_eff[0].real - er) < 1e-9, "default stripline must stay homogeneous"
    assert "Single dielectric" in rep0

    b_disp = app.param_vars["b"][0].get()
    v["h1"].set(0.45 * b_disp)
    v["er2"].set(3.0)
    v["tand2"].set(0.004)
    res1, rep1 = solve()
    assert 3.0 < res1.eps_eff[0].real < er, res1.eps_eff
    assert "Upper dielectric" in rep1 and "embedded in the upper dielectric" in rep1, rep1
    e1 = abs(direct() - res1.C[0, 0]) / res1.C[0, 0]
    assert e1 < 1e-9, e1

    v["trace_in_lower"].set(True)
    v["h1"].set(0.55 * b_disp)
    res2, rep2 = solve()
    assert "embedded in the lower dielectric" in rep2, rep2
    e2 = abs(direct() - res2.C[0, 0]) / res2.C[0, 0]
    assert e2 < 1e-9, e2

    for k, d in (("h1", 0.0), ("er2", 0.0), ("tand2", 0.02), ("trace_in_lower", False)):
        v[k].set(d)
    app.on_preview()
    app.update()
    print(f"[OK] Two-layer stripline: homogeneous eps_eff={res0.eps_eff[0].real:.4f}, "
          f"Er2=3.0 above eps_eff={res1.eps_eff[0].real:.4f}, trace-in-lower "
          f"eps_eff={res2.eps_eff[0].real:.4f}; GUI matches direct calls "
          f"(rel err {max(e1, e2):.1e})")


def _check_cpwg_presets(app):
    """CPWG is its own dropdown entry (no "backside ground" checkbox on
    the CPW presets any more): CPWG / Coupled CPWG must build the same
    cross-section as CPW / Coupled CPW plus a backside ground plane, match
    direct geometries.py calls, and offer exactly the same fields."""
    import geometries as G
    from bem_core import compute_rlgc

    names = list(GEOM_PARAMS.keys())
    assert all("backside_ground" not in [k for k, *_ in GEOM_PARAMS[p]] for p in names), \
        "no preset should still offer a backside-ground checkbox"
    for plain, grounded in (("Coplanar Waveguide (CPW)", "Grounded Coplanar Waveguide (CPWG)"),
                            ("Coupled CPW", "Coupled CPWG")):
        assert names.index(grounded) == names.index(plain) + 1, "CPWG should follow CPW in the dropdown"
        assert [k for k, *_ in GEOM_PARAMS[plain]] == [k for k, *_ in GEOM_PARAMS[grounded]]
        out = {}
        for preset in (plain, grounded):
            app.preset_var.set(preset)
            app._on_preset_change()
            app.update()
            app.on_preview()
            app.on_solve()
            app.update()
            cnames = [c.name for c in app.last_geo.conductors]
            assert ("ground_back" in cnames) == (preset == grounded), (preset, cnames)
            out[preset] = app.last_result
        vals = app._collect_vals()
        common = dict(sigma=float(app.sigma_var.get()), wsub_factor=vals["wsub_factor"],
                      mesh_density=int(vals["mesh_density"]), backside_ground=True)
        if grounded == "Coupled CPWG":
            geo = G.build_coupled_cpw(vals["w_b"], vals["s"], vals["gc"], vals["g_w"], vals["h"],
                                      vals["t"], float(app.er_var.get()), float(app.tand_var.get()),
                                      **common)
        else:
            geo = G.build_cpw(vals["w_b"], vals["s"], vals["g_w"], vals["h"], vals["t"],
                              float(app.er_var.get()), float(app.tand_var.get()), **common)
        c_direct = compute_rlgc(geo, freq_hz=float(app.freq_var.get()) * 1e9).C[0, 0]
        err = abs(c_direct - out[grounded].C[0, 0]) / c_direct
        assert err < 1e-9, err
        assert out[grounded].C[0, 0] > out[plain].C[0, 0], "backside ground should add capacitance"
        print(f"[OK] {grounded}: Z0={out[grounded].Z0_single[0]:.3f} ohm vs {plain} "
              f"{out[plain].Z0_single[0]:.3f} ohm; GUI matches direct backside_ground=True call")


def _check_live_preview(app):
    """The cross-section redraws by itself when inputs change (there is no
    Preview button any more): debounced to one redraw per burst of typing,
    half-typed numbers and impossible geometries reported in the status
    line (never a blocking dialog), a toolbar zoom kept while editing, and
    the results panel flagged when inputs no longer match the last Solve."""
    import time

    def settle():
        t_end = time.time() + 3.0 * app.PREVIEW_DELAY_MS / 1000.0
        while time.time() < t_end:
            app.update()
            time.sleep(0.02)

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    w_var = app.param_vars["w_t"][0]
    sig_width = lambda: np.ptp(next(c for c in app.last_geo.conductors if c.name == "signal").polygon[:, 0])

    # (a) typing "0.4" one character at a time -> exactly one redraw, with the new width
    draws = []
    orig = app._draw_geometry
    app._draw_geometry = lambda geo: (draws.append(1), orig(geo))
    for txt in ("0", "0.", "0.4"):
        w_var.set(txt)
        app.update()
    settle()
    app._draw_geometry = orig
    assert len(draws) == 1, f"expected 1 debounced redraw, got {len(draws)}"
    assert abs(sig_width() - 0.4e-3) < 1e-12, sig_width()

    # (b) a half-typed / empty number: status message, last drawing kept, no dialog
    geo_before = app.last_geo
    w_var.set("")
    settle()
    assert app.last_geo is geo_before
    assert "Waiting for a valid number" in app.status_var.get(), app.status_var.get()
    w_var.set(0.3)
    settle()
    assert app.last_geo is not geo_before and "boundary segments" in app.status_var.get()

    # (c) an impossible geometry: reported in the status line, no dialog
    app.preset_var.set("Stripline")
    app._on_preset_change()
    app.update()
    b_disp = app.param_vars["b"][0].get()
    geo_ok = app.last_geo
    app.param_vars["h1"][0].set(2 * b_disp)
    settle()
    assert app.last_geo is geo_ok and "Cannot draw" in app.status_var.get(), app.status_var.get()
    app.param_vars["h1"][0].set(0.0)
    settle()

    # (d) a toolbar zoom survives edits; Home goes back to the auto-fit
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    auto = (app.ax.get_xlim(), app.ax.get_ylim())
    zoom = ((auto[0][0] / 4, auto[0][1] / 4), (auto[1][0] / 4 + auto[1][1] * 0.3, auto[1][1] * 0.6))
    app.ax.set_xlim(*zoom[0]); app.ax.set_ylim(*zoom[1]); app.canvas.draw()
    zoomed = (app.ax.get_xlim(), app.ax.get_ylim())
    app.toolbar.user_view = True            # as set by a zoom/pan mouse release
    app.param_vars["t"][0].set(app.param_vars["t"][0].get() * 1.5)
    settle()
    kept = (app.ax.get_xlim(), app.ax.get_ylim())
    assert np.allclose(kept, zoomed, rtol=1e-9), (kept, zoomed)
    app.toolbar.home()
    app.update()
    assert not app.toolbar.user_view
    assert np.allclose((app.ax.get_xlim(), app.ax.get_ylim()), app._auto_view, rtol=1e-9)
    app.param_vars["t"][0].set(app.param_vars["t"][0].get() / 1.5)
    settle()

    # (e) stale-results flag tracks whether inputs still match the last Solve
    w_var = app.param_vars["w_t"][0]          # (fields were recreated by the preset switches above)
    app.on_solve()
    app.update()
    assert app.stale_var.get() == ""
    # left-column summary in dark text for contrast: Z0 lines bold black
    from gui_app import SUMMARY_FG, STATUS_FG, NOTE_FG
    assert str(app.derived_lbl.cget("foreground")) == SUMMARY_FG == "#000000"
    assert "bold" in str(app.derived_lbl.cget("font"))
    assert str(app.status_lbl.cget("foreground")) == STATUS_FG
    assert str(app.r_note_lbl.cget("foreground")) == NOTE_FG
    f0 = app.freq_var.get()
    app.freq_var.set(f0 * 2)
    app.update()
    assert "inputs changed" in app.stale_var.get()
    assert str(app.derived_lbl.cget("foreground")) == "#9a9a9a", "stale Z0 summary should be greyed"
    app.freq_var.set(f0)
    app.update()
    assert app.stale_var.get() == "", "editing back to the solved inputs should clear the flag"
    assert str(app.derived_lbl.cget("foreground")) == "#000000", "fresh summary back to black"
    w_var.set(0.31)
    settle()
    assert "inputs changed" in app.stale_var.get()
    app.on_solve()
    app.update()
    assert app.stale_var.get() == ""
    w_var.set(0.3)
    settle()
    print("[OK] Live cross-section: one redraw per typing burst, half-typed numbers and "
          "impossible geometries reported without dialogs, zoom kept while editing "
          "(Home re-fits), stale-results flag follows the inputs")


def _check_parameter_sweep(app):
    """Parameter sweep window: output formulas against closed forms, each
    sweep point against an independent direct solve, a frequency sweep
    against per-frequency solves, skipped impossible points, Stop, CSV
    export, coupled-line modal outputs, and preset-change handling."""
    import time
    import geometries as G
    from bem_core import compute_rlgc
    from gui_app import SweepDialog, sweep_output_values, sweep_output_catalog

    # (a) output math on synthetic lines
    L, C = 300e-9, 120e-12
    o = sweep_output_values([[0.0]], [[L]], [[0.0]], [[C]], [[C / 3.2]], 1e9)
    assert abs(o["re_z0"] - (L / C) ** 0.5) < 1e-9 and abs(o["im_z0"]) < 1e-12 and o["loss"] == 0
    assert abs(o["delay"] - (L * C) ** 0.5) < 1e-21 and abs(o["eps_eff"] - 3.2) < 1e-12
    R, Gs, f = 5.0, 2e-3, 2e9
    w = 2 * np.pi * f
    o = sweep_output_values([[R]], [[L]], [[Gs]], [[C]], [[C / 3.2]], f)
    gamma = np.sqrt((R + 1j * w * L) * (Gs + 1j * w * C))
    assert abs(o["loss"] - 20 * np.log10(np.e) * gamma.real) < 1e-9
    assert abs(o["loss"] - (o["loss_c"] + o["loss_d"])) < 1e-3 * o["loss"]   # low-loss split
    Lm = np.array([[300e-9, 60e-9], [60e-9, 300e-9]])
    Cm = np.array([[120e-12, -20e-12], [-20e-12, 120e-12]])
    o = sweep_output_values(np.zeros((2, 2)), Lm, np.zeros((2, 2)), Cm, Cm / 3.0, 1e9)
    assert abs(o["re_zdiff"] - 2 * np.sqrt(240e-9 / 140e-12)) < 1e-9
    assert abs(o["re_zcomm"] - 0.5 * np.sqrt(360e-9 / 100e-12)) < 1e-9
    assert abs(o["eps_odd"] - 3.0) < 1e-12 and abs(o["C12"] + 20e-12) < 1e-24
    assert {k for k, *_ in sweep_output_catalog(2)} <= set(o)

    def run(dlg, label, lo, hi, n, log=None, stop_after=None):
        dlg.param_var.set(label)
        dlg._on_param_change()
        dlg.min_var.set(str(lo)); dlg.max_var.set(str(hi)); dlg.points_var.set(str(n))
        if log is not None:
            dlg.log_var.set(log)
        orig_step = SweepDialog._step
        if stop_after is not None:
            # press Stop from inside the sweep once `stop_after` points are
            # done (polling from here can't: update() runs the whole chain)
            def step(i):
                if i >= stop_after:
                    dlg.stop()
                orig_step(dlg, i)
            dlg._step = step
        dlg.run()
        while dlg._job is not None or str(dlg.run_btn.cget("state")) == "disabled":
            app.update()
            time.sleep(0.002)
        dlg.__dict__.pop("_step", None)

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    dlg = SweepDialog(app)
    app.update()
    labels = [p["label"] for p in dlg.params]
    for need in ("Trace width, top & bottom W2 & W1", "Substrate height H1", "Trace thickness T1",
                 "Permittivity Er1 (main dielectric)", "Loss tangent (main dielectric)",
                 "Conductivity sigma", "Frequency"):
        assert need in labels, (need, labels)

    # (b) width sweep: every point equals an independent direct solve
    run(dlg, "Trace width, top & bottom W2 & W1", 0.15, 0.6, 5)
    vals = app._collect_vals()
    er, tand, sigma = app.er_var.get(), app.tand_var.get(), app.sigma_var.get()
    f = float(dlg.freq_var.get()) * 1e9
    z = []
    for x, row in zip(dlg.results["xs"], dlg.results["rows"]):
        geo = G.build_microstrip(x * 1e-3, vals["h"], vals["t"], er, tand, sigma=sigma,
                                 wsub_factor=vals["wsub_factor"],
                                 mesh_density=int(vals["mesh_density"]))
        res = compute_rlgc(geo, freq_hz=f)
        ref = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f, L_int=res.L_int)
        assert abs(row["re_z0"] - ref["re_z0"]) < 1e-9 * ref["re_z0"], (x, row["re_z0"], ref["re_z0"])
        z.append(row["re_z0"])
    assert all(np.diff(z) < 0), z                      # wider trace -> lower Z0
    for o in dlg.outputs:                              # every output plots without re-solving
        dlg.output_var.set(dlg._output_title(o))
        dlg._replot()
        assert np.all(np.isfinite(dlg._xy(o)[1])), o

    # (c) frequency sweep (one solve) == per-frequency solves
    run(dlg, "Frequency", 0.05, 20, 7, log=True)
    geo = build_geometry("Microstrip", vals, er, tand, sigma)
    for i in (0, 3, 6):
        fi = dlg.results["xs"][i] * 1e9
        res = compute_rlgc(geo, freq_hz=fi)
        ref = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, fi, L_int=res.L_int)
        row = dlg.results["rows"][i]
        for k in ("re_z0", "im_z0", "loss", "R", "G"):
            assert abs(row[k] - ref[k]) <= 1e-9 * max(abs(ref[k]), 1e-12), (k, row[k], ref[k])

    # (d) impossible points are skipped, reported, and marked in the CSV
    app.param_vars["etchback"][0].set(0.06)
    run(dlg, "Trace width, top & bottom W2 & W1", 0.1, 0.4, 4)
    assert len(dlg.results["errors"]) == 1 and "skipped" in dlg.status_var.get()
    tmp = tempfile.mktemp(suffix=".csv")
    dlg.write_csv(tmp)
    with open(tmp) as fh:
        text = fh.read()
    os.remove(tmp)
    assert "skipped:" in text and text.count("\n") >= 4 + 1 + 4
    app.param_vars["etchback"][0].set(0.0)

    # (e) Stop part-way
    run(dlg, "Substrate height H1", 0.1, 0.5, 12, stop_after=3)
    assert "Stopped: 3 of 12" in dlg.status_var.get(), dlg.status_var.get()

    # (f) preset changed in the main window -> lists refreshed, not run
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    app.update()
    dlg.run()
    assert dlg.preset == "Coupled Microstrip" and "refreshed" in dlg.status_var.get()
    assert dlg.n_lines == 2 and dlg.outputs is sweep_output_catalog(2)

    # (g) coupled: Z_diff equals the modal analysis of a direct solve
    run(dlg, "Edge-to-edge gap S1", 0.1, 0.5, 3)
    vals = app._collect_vals()
    x = dlg.results["xs"][1]
    v2 = dict(vals, s=x * 1e-3)
    res = compute_rlgc(build_geometry("Coupled Microstrip", v2, er, tand, sigma), freq_hz=f)
    modal = sparams.modal_quantities(res.R, res.L, res.G, res.C, f, L_int=res.L_int)
    assert abs(dlg.results["rows"][1]["re_zdiff"] - modal.Z_diff[0].real) < 1e-9 * modal.Z_diff[0].real
    zd = dlg._xy(dlg.outputs[0])[1]
    assert all(np.diff(zd) > 0), zd                    # wider gap -> higher Z_diff

    # (h) closing mid-sweep is clean
    dlg.param_var.set("Substrate height H1"); dlg._on_param_change(); dlg.run()
    assert dlg._job is not None
    dlg._on_close()
    app.update()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print("[OK] Parameter sweep: output formulas match closed forms; width/gap/frequency sweeps "
          "match direct solves; impossible points skipped and marked in CSV; Stop, preset "
          "change and close-while-running handled")


def _check_target_search(app):
    """Target seeking: the search algorithm on known functions (smooth,
    log-scaled, non-monotonic, unreachable, infeasible regions, a mesh-like
    step), then in the GUI -- microstrip width for 50 ohm and coupled gap
    for 100 ohm differential, each checked against an independent solve --
    plus Apply, Stop, and the mesh-density refusal."""
    import time
    from bem_core import compute_rlgc
    from gui_app import SweepDialog, target_search, sweep_output_values

    def drive(f, lo, hi, target, **kw):
        gen = target_search(lo, hi, target, **kw)
        x = next(gen)
        while True:
            try:
                x = gen.send(f(x))
            except StopIteration as done:
                return done.value

    cases = [
        (lambda w: 87 / np.sqrt(w / 0.1) ** 0.9, 0.05, 2.0, 50.0, {}, "found", 12),
        (lambda x: 1 / x, 1e-3, 1e3, 0.37, dict(log=True), "found", 14),
        (lambda x: (x - 1) ** 2, 0.0, 2.0, 0.25, {}, "found", 14),           # ends on same side
        (lambda x: 30 + x, 0.0, 10.0, 50.0, {}, "not_bracketed", 12),
        (lambda x: None if x < 0.3 else 100 * x, 0.1, 1.0, 55.0, {}, "found", 12),
        (lambda x: None if 0.5 < x < 0.52 else 100 * x, 0.1, 1.0, 55.0, {}, "found", 12),
        (lambda x: 60 - 10 * x + (0.02 if x > 1.2345 else 0), 0.0, 3.0, 47.66, {}, "found", 40),
    ]
    for f, lo, hi, t, kw, status, max_n in cases:
        r = drive(f, lo, hi, t, **kw)
        assert r["status"] == status and r["n_evals"] <= max_n, (t, r["status"], r["n_evals"])
        if status == "found":
            assert abs(r["value"] - t) <= 1e-4 * abs(t) + 1e-12, (t, r)
            assert abs(f(r["x"]) - r["value"]) < 1e-12
    assert drive(lambda x: (x - 1) ** 2, 0.0, 2.0, 0.25)["multiple"]

    def seek(d, label, out_key, target, lo=None, hi=None, stop_after=None):
        d.param_var.set(label)
        d._on_param_change()
        if lo is not None:
            d.min_var.set(str(lo)); d.max_var.set(str(hi))
        o = next(o for o in d.outputs if o[0] == out_key)
        d.output_var.set(d._output_title(o))
        d._on_output_change()
        d.target_var.set(str(target))
        d.find_target()
        while d._job is not None:
            app.update()
            time.sleep(0.002)
            if stop_after is not None and len(d.search["evals"]) >= stop_after:
                d.stop()
        return d.search["result"]

    # microstrip: trace width for Re(Z0) = 50 ohm
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    d = SweepDialog(app)
    app.update()
    assert d.target_var.get() == "50" and d.target_unit_lbl.cget("text") == "ohm"
    r = seek(d, "Trace width, top & bottom W2 & W1", "re_z0", 50)
    assert r["status"] == "found" and r["n_evals"] <= 12, r
    vals = app._collect_vals()
    vals["w_t"] = vals["w_b"] = r["x"] * 1e-3
    er, tand, sigma = app.er_var.get(), app.tand_var.get(), app.sigma_var.get()
    res = compute_rlgc(build_geometry("Microstrip", vals, er, tand, sigma), freq_hz=1e9)
    z = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, 1e9, L_int=res.L_int)["re_z0"]
    assert abs(z - 50) < 0.01, z
    d.apply_target()
    app.update()
    assert abs(app.param_vars["w_t"][0].get() - float(f"{r['x']:.6g}")) < 1e-12
    assert app.param_vars["w_b"][0].get() == app.param_vars["w_t"][0].get()

    # unreachable target, Stop, and the mesh-density refusal
    r = seek(d, "Trace width, top & bottom W2 & W1", "re_z0", 10, 0.2, 0.6)
    assert r["status"] == "not_bracketed" and "not reached" in d.status_var.get()
    assert str(d.apply_btn.cget("state")) == "disabled"
    r = seek(d, "Substrate height H1", "re_z0", 50, 0.05, 1.0, stop_after=2)
    assert r["status"] == "stopped" and "Stopped" in d.status_var.get(), r
    d.param_var.set("Mesh density (elements across w)")
    d._on_param_change()
    d.find_target()
    assert d._job is None and "not a design parameter" in d.status_var.get()
    d._on_close()

    # coupled microstrip: gap for Z_diff = 100 ohm
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    app.update()
    d = SweepDialog(app)
    app.update()
    assert d.target_var.get() == "100"
    r = seek(d, "Edge-to-edge gap S1", "re_zdiff", 100, 0.05, 1.0)
    assert r["status"] == "found", r
    vals = dict(app._collect_vals(), s=r["x"] * 1e-3)
    res = compute_rlgc(build_geometry("Coupled Microstrip", vals, er, tand, sigma), freq_hz=1e9)
    zd = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, 1e9, L_int=res.L_int)["re_zdiff"]
    assert abs(zd - 100) < 0.02, zd
    d._on_close()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print(f"[OK] Target search: algorithm handles smooth / log / non-monotonic / unreachable / "
          f"infeasible / stepped outputs; microstrip width -> Re(Z0)=50 (check {z:.4f} ohm) and "
          f"coupled gap -> Z_diff=100 (check {zd:.4f} ohm); Apply, Stop, mesh refusal OK")


def _check_field_overlay(app):
    """Equipotential / E-field overlay: off by default; each checkbox adds
    its artists for every preset; the excitation list fits the preset;
    contour levels exclude conductor voltages and carry no float noise;
    zooming recomputes the overlay for the new view (reusing the cached
    field solve); turning both off removes everything."""
    import time

    def settle(t=0.6):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.01)

    def check_key():
        # exactly one colour key (inset panel + colour bar) whose scale is
        # the arrows' |E| range, in V/m on a log scale
        assert len(app.ax.child_axes) == 1, app.ax.child_axes
        panel = app.ax.child_axes[0]
        assert panel in app._field_artists
        assert any("V/m" in t.get_text() for t in panel.texts)
        q = next(a for a in app._field_artists if type(a).__name__ == "Quiver")
        cb = app._field_cbar
        assert cb is not None and cb.mappable is q and cb.ax in panel.child_axes
        assert type(q.norm).__name__ == "LogNorm"
        arr = np.asarray(q.get_array())
        assert np.isclose(q.norm.vmin, arr.min()) and np.isclose(q.norm.vmax, arr.max())
        app.canvas.draw()
        labels = [t.get_text() for t in cb.ax.get_yticklabels() if t.get_text()]
        assert len(labels) >= 2, labels
        assert len(app.fig.axes) == 1, "key must not add a figure-level axes"

    def kinds():
        out = {}
        for a in app._field_artists:
            out[type(a).__name__] = out.get(type(a).__name__, 0) + 1
        return out

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    assert not app.show_equipot_var.get() and not app.show_efield_var.get()
    assert not app.show_hfield_var.get()
    assert app._field_artists == []

    # H-field lines alone: one contour set from the air-filled solve, with a
    # legend naming it; no E arrows / colour key
    import gui_app
    orig_solve = gui_app.solve_field
    calls = []
    gui_app.solve_field = lambda *a, **k: (calls.append(bool(k.get("vacuum"))),
                                            orig_solve(*a, **k))[1]
    try:
        app.show_hfield_var.set(True)
        app._on_field_options()
        settle()
    finally:
        gui_app.solve_field = orig_solve
    k = kinds()
    assert k.get("QuadContourSet") == 1 and k.get("Legend") == 1 and "Quiver" not in k, k
    assert calls == [True], calls
    leg = app.ax.get_legend()
    assert [t.get_text() for t in leg.get_texts()] == ["H-field line (% of flux)"]
    # labelled with flux fractions (10% ... 90%), never in A/m
    hl = [t.get_text() for t in app._field_artists if type(t).__name__ == "Text"]
    assert hl and set(hl) <= {f"{p}%" for p in range(10, 100, 10)}, hl
    fmt = app._flux_fraction_label(app._field_solution(app.last_geo, vacuum=True)[0])
    assert fmt(0.9) == "90%" and fmt(0.1) == "10%"
    assert app.ax.child_axes == []
    # levels: 0.1 ... 0.9 of the signal-to-ground difference
    hs = next(a for a in app._field_artists if type(a).__name__ == "QuadContourSet")
    assert len(hs.levels) == 9 and np.allclose(hs.levels, np.arange(1, 10) / 10), hs.levels
    app.show_hfield_var.set(False)
    app._on_field_options()
    settle(0.3)
    assert app._field_artists == [] and app.ax.get_legend() is None
    app.show_equipot_var.set(True)
    app._on_field_options()
    settle()
    k = kinds()
    assert k.get("QuadContourSet") == 1 and "Quiver" not in k, k
    assert app.ax.child_axes == [] and app._field_cbar is None, "key shown without E vectors"
    labels = [t.get_text() for t in app._field_artists if type(t).__name__ == "Text"]
    assert labels and all("e-" not in l for l in labels), labels
    app.show_efield_var.set(True)
    app._on_field_options()
    settle()
    assert kinds().get("Quiver") == 1
    check_key()
    app.show_hfield_var.set(True)
    app._on_field_options()
    settle()
    k = kinds()
    assert k.get("QuadContourSet") == 2 and k.get("Legend") == 1, k
    assert [t.get_text() for t in app.ax.get_legend().get_texts()] == \
        ["Equipotential (V)", "H-field line (% of flux)"]
    check_key()

    expected = {"Microstrip": 1, "Coupled Microstrip": 4, "Coplanar Waveguide (CPW)": 1,
                "Grounded Coplanar Waveguide (CPWG)": 1, "Coupled CPW": 4, "Coupled CPWG": 4,
                "Stripline": 1, "Coupled Stripline": 4, "Broadside Coupled Stripline": 4,
                "Coaxial": 1, "Parallel Wires": 1, "Twin-Lead": 1}
    for preset, n_exc in expected.items():
        app.preset_var.set(preset)
        app._on_preset_change()
        settle(0.3)
        assert len(app.excitation_combo["values"]) == n_exc, (preset, app.excitation_combo["values"])
        k = kinds()
        # + the separate 0-level (mid-plane) equipotential and H line for a
        # +/- driven pair (odd mode, wire pair)
        pm = app.excitation_var.get().startswith(("Odd", "Differential"))
        n_sets = 4 if pm else 2
        assert k.get("QuadContourSet") == n_sets and k.get("Quiver") == 1, (preset, k)
        check_key()

    # odd mode: "Lines" = N lines around EACH trace (default 9 = 10% steps),
    # labelled as a share of that trace's flux; plus the 0 level (the
    # symmetry plane between the two families), once for the equipotentials
    # and once for the H lines, each labelled once, never behind the ground
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    settle(0.3)
    app.excitation_var.set(app.excitation_combo["values"][0])
    app._on_field_options()
    settle(0.3)
    cs, c0, hs, h0 = [a for a in app._field_artists if type(a).__name__ == "QuadContourSet"]
    assert len(cs.levels) == 18 and len(hs.levels) == 18, (cs.levels, hs.levels)
    assert 0.0 not in [round(lv, 9) for lv in list(cs.levels) + list(hs.levels)]
    fmt = app._flux_fraction_label(app._field_solution(app.last_geo, vacuum=True)[0])
    pct = [f"{p}%" for p in range(10, 100, 10)]
    assert [fmt(lv) for lv in hs.levels] == pct[::-1] + pct, hs.levels
    assert list(c0.levels) == [0.0] and list(h0.levels) == [0.0]
    t_gnd = 0.035e-3                                   # ground: -t_gnd <= y <= 0
    for z in (c0, h0):
        pts0 = np.vstack([s for seg in z.allsegs for s in seg if len(s)])
        # (it may run along the ground surface -- inside the drawn ground
        # strip, which covers it -- but never below the ground, where the
        # potential is ~0 noise)
        assert pts0[:, 1].min() > -t_gnd, "zero line traced behind the ground plane"
        on_plane = pts0[pts0[:, 1] > 0.6e-3]           # above the traces: the mid-plane
        assert len(on_plane) and np.abs(on_plane[:, 0]).max() < 1e-5, on_plane[:, 0]
    texts = [t.get_text() for t in app._field_artists if type(t).__name__ == "Text"]
    assert texts.count("0%") == 1 and texts.count("0 V") == 1, texts

    # "Lines" setting: n equal steps for equipotentials and H lines; labels
    # thinned to <= 10 per set; invalid entries leave the drawing alone
    assert app.lines_var.get() == "9" and app._n_lines() == 9
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    settle(0.3)
    for n in (20, 40, 1, 3, 4):
        app.lines_var.set(str(n))
        settle(0.7)
        sets = [a for a in app._field_artists if type(a).__name__ == "QuadContourSet"]
        assert [len(s.levels) for s in sets] == [n, n], (n, [len(s.levels) for s in sets])
        texts = [t.get_text() for t in app._field_artists if type(t).__name__ == "Text"]
        assert len([t for t in texts if t.endswith(" V")]) <= 10
        assert len([t for t in texts if t.endswith("%")]) <= 10
        if n == 1:
            assert "50%" in texts and "0.5 V" in texts, texts
        if n == 4:
            assert set(t for t in texts if t.endswith("%")) <= {"20%", "40%", "60%", "80%"}
    # odd mode, N and N+1 differ: N lines around each trace
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    settle(0.3)
    app.excitation_var.set(app.excitation_combo["values"][0])
    app._on_field_options()
    for n in (3, 4, 5, 6):
        app.lines_var.set(str(n))
        settle(0.7)
        hs = [a for a in app._field_artists if type(a).__name__ == "QuadContourSet"][-2]
        assert len(hs.levels) == 2 * n, (n, hs.levels)
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    settle(0.3)
    before = list(app._field_artists)
    for bad in ("abc", "0", "41", ""):
        app.lines_var.set(bad)
        settle(0.5)
        assert app._n_lines() is None and app._field_artists == before, bad
        assert "Lines:" in app.status_var.get()
    app.lines_var.set("9")
    settle(0.7)
    assert [len(s.levels) for s in app._field_artists
            if type(s).__name__ == "QuadContourSet"] == [9, 9]
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    settle(0.3)
    app.excitation_var.set(app.excitation_combo["values"][0])
    app._on_field_options()
    settle(0.3)

    # zoom: overlay recomputed for the new view, field solves reused
    solves = []
    orig_solve = gui_app.solve_field
    gui_app.solve_field = lambda *a, **k: (solves.append(1), orig_solve(*a, **k))[1]
    try:
        app.ax.set_xlim(-0.5e-3, 0.5e-3)
        app.ax.set_ylim(0.1e-3, 0.45e-3)
        app.toolbar.user_view = True
        app.canvas.draw()
        settle(1.0)
        assert np.allclose(app._field_view, app._current_view()), "overlay not refreshed for zoom"
        assert solves == [], "zooming should not re-solve the field"
        check_key()
        app.excitation_var.set(app.excitation_combo["values"][1])
        app._on_field_options()
        settle(0.3)
        assert len(solves) == 2, "a new excitation needs one new solve (+1 air-filled for H)"
        check_key()
    finally:
        gui_app.solve_field = orig_solve

    app.show_equipot_var.set(False)
    app.show_efield_var.set(False)
    app.show_hfield_var.set(False)
    app._on_field_options()
    settle(0.3)
    assert app._field_artists == [] and app.ax.get_legend() is None
    assert app.ax.child_axes == [] and app._field_cbar is None, "colour key not removed"
    app.toolbar.home()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print("[OK] Field overlay: equipotentials, E vectors and H-field lines (air-filled "
          "solve, legend) on every preset; Lines = N lines around each conductor in every "
          "mode (1-40, labels thinned, bad entries ignored); 0 V / 0% mid-plane lines for "
          "+/- drives, none behind the ground; preset-specific "
          "excitations, no 0 V noise level in odd mode, zoom refreshes without re-solving; one |E| colour key with the E vectors, "
          "matching their scale, never duplicated, gone when they are off")


def _check_colour_map(app):
    """Colour map (Off / Potential / |E|) under the field overlay: off by
    default; one image + one colour key, the map alone switches the overlay
    on; potential scale 0..1 V (diverging, symmetric, for an odd-mode drive);
    |E| on a log scale, weak field clipped to the bottom colour but the
    shadow behind a ground plane left uncoloured (no holes in the substrate
    under coupled-CPWG ground strips, no cut-out in CPW's open air); the |E| values
    match the coax's exact field and, away from interfaces, the solver's own
    E; a second key (moved down) with the E arrows; zoom re-draws without
    duplicates; Off removes everything."""
    import time
    from gui_app import COLOUR_MAPS

    def settle(t=0.6):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.01)

    def images():
        return [a for a in app._field_artists if type(a).__name__ == "AxesImage"]

    def value_at(im, x, y):
        (x0, x1, y0, y1) = im.get_extent()
        A = im.get_array()
        ny, nx = A.shape
        i = int((y - y0) / (y1 - y0) * ny)
        j = int((x - x0) / (x1 - x0) * nx)
        return A[i, j], (x0 + (j + 0.5) * (x1 - x0) / nx, y0 + (i + 0.5) * (y1 - y0) / ny)

    assert app.colour_map_var.get() == COLOUR_MAPS[0]
    assert list(app.colour_map_combo["values"]) == COLOUR_MAPS
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.show_equipot_var.set(False)
    app.show_efield_var.set(False)
    app.show_hfield_var.set(False)
    app.colour_map_var.set(COLOUR_MAPS[1])
    app._on_field_options()
    settle()
    assert app._field_overlay_on() and len(images()) == 1 and len(app.ax.child_axes) == 1
    im = images()[0]
    assert im.norm.vmin == 0.0 and im.norm.vmax == 1.0 and im.get_cmap().name == "viridis"
    fs = app._field_solution(app.last_geo)[0]
    v, (xc, yc) = value_at(im, 0.0, 0.5e-3)
    assert abs(v - fs.potential(np.array([[xc, yc]]))[0][0]) < 1e-9, v

    app.colour_map_var.set(COLOUR_MAPS[2])
    app._on_field_options()
    settle()
    im = images()[0]
    assert type(im.norm).__name__ == "LogNorm" and len(app.ax.child_axes) == 1
    A = im.get_array()
    assert np.ma.is_masked(value_at(im, 0.0, -0.3e-3)[0])        # behind the ground
    assert A.min() >= im.norm.vmin * (1 - 1e-12)
    # away from the interface (> 3 elements) the map's |E| = the solver's E
    errs = []
    for (x, y) in ((0.0, 0.5e-3), (0.6e-3, 0.6e-3), (-0.5e-3, 0.1e-3), (0.3e-3, 0.12e-3)):
        v, (xc, yc) = value_at(im, x, y)
        Ex, Ey, _ = fs.efield(np.array([[xc, yc]]))
        errs.append(abs(v / np.hypot(Ex[0], Ey[0]) - 1))
    assert max(errs) < 0.03, errs
    # with the E arrows: two keys, the map's moved down
    app.show_efield_var.set(True)
    app._on_field_options()
    settle()
    assert len(images()) == 1 and len(app.ax.child_axes) == 2
    ys = sorted(ax_.get_position().y0 for ax_ in app.ax.child_axes)
    assert ys[0] < ys[1]
    # zoom: re-drawn for the new view, still one image
    app.ax.set_xlim(-0.4e-3, 0.4e-3)
    app.ax.set_ylim(0.1e-3, 0.45e-3)
    app.toolbar.user_view = True
    app.canvas.draw()
    settle(1.5)
    (vx0, vx1), (vy0, vy1) = app._current_view()
    assert len(images()) == 1 and np.allclose(images()[0].get_extent(), [vx0, vx1, vy0, vy1])
    assert vx1 - vx0 < 2e-3                                   # really zoomed in
    app.toolbar.home()
    app.show_efield_var.set(False)
    # odd mode: diverging map, symmetric about 0 V
    app.preset_var.set("Coupled Microstrip")
    app._on_preset_change()
    app.colour_map_var.set(COLOUR_MAPS[1])
    app.excitation_var.set(app.excitation_combo["values"][0])
    app._on_field_options()
    settle()
    im = images()[0]
    assert im.get_cmap().name == "RdBu_r" and im.norm.vmin == -im.norm.vmax == -1.0
    # coupled CPWG, odd mode: the field under the ground strips is weak (both
    # sides at 0 V) but real -- clipped to the bottom colour, never a hole
    app.preset_var.set("Coupled CPWG")
    app._on_preset_change()
    app.colour_map_var.set(COLOUR_MAPS[2])
    app.excitation_var.set(app.excitation_combo["values"][0])
    app._on_field_options()
    settle()
    im = images()[0]
    geo = app.last_geo
    gl = [np.asarray(c.polygon) for c in geo.conductors if c.name == "ground_L"][0]
    gb = [np.asarray(c.polygon) for c in geo.conductors if c.name == "ground_back"][0]
    (x0, x1, y0, y1) = im.get_extent()
    A = im.get_array()
    ny, nx = A.shape
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
                       y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)
    under = ((X > gl[:, 0].min()) & (X < gl[:, 0].max())
             & (Y > gb[:, 1].max() + 0.02e-3) & (Y < gl[:, 1].min() - 0.02e-3))
    assert under.sum() > 20 and not np.ma.getmaskarray(A)[under].any()
    assert A[under].min() >= im.norm.vmin * (1 - 1e-12)
    assert np.isclose(A[under].min(), im.norm.vmin)          # some of it clipped
    assert np.ma.is_masked(value_at(im, 0.0, gb[:, 1].min() - 0.3e-3)[0])   # behind the plane
    # CPW (no back ground): weak open-air field clipped, nothing masked
    app.preset_var.set("Coplanar Waveguide (CPW)")
    app._on_preset_change()
    app._on_field_options()
    settle()
    im = images()[0]
    assert not np.ma.getmaskarray(im.get_array()).any()
    # coax: |E| = 1 / (r ln(b/a)) exactly
    app.preset_var.set("Coaxial")
    app._on_preset_change()
    app.colour_map_var.set(COLOUR_MAPS[2])
    app._on_field_options()
    settle()
    im = images()[0]
    a, b = 0.5e-3, 2.0e-3
    errs = []
    for r, th in ((0.7e-3, 0.3), (1.0e-3, 1.2), (1.5e-3, 2.5), (1.8e-3, 4.0)):
        v, (xc, yc) = value_at(im, r * np.cos(th), r * np.sin(th))
        errs.append(abs(v * np.hypot(xc, yc) * np.log(b / a) - 1))
    assert max(errs) < 0.03, errs
    app.colour_map_var.set(COLOUR_MAPS[0])
    app._on_field_options()
    settle(0.3)
    assert images() == [] and app.ax.child_axes == [] and not app._field_overlay_on()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    print(f"[OK] Colour map: potential (viridis 0..1 V; RdBu symmetric for odd mode) and |E| "
          f"(log; weak field clipped, no substrate holes; blank only behind a ground plane) under the overlay, one key (two with the E arrows), "
          f"|E| = solver's E away from interfaces (max {100 * max(errs):.1f}% for the coax vs "
          f"exact), zoom re-draw, Off removes it")


def _check_annotations(app):
    """Dimension annotations: off by default; on every preset the annotated
    symbols are exactly the ones shown in the matching dimension-field (or
    material) labels, and their values are the model's dimensions; the
    conductor names are hidden while they are on; "with values" labels
    follow the length unit; labels never overlap; zoom re-lays them out
    without duplicates; switching off removes everything."""
    import re
    import time
    from tkinter import ttk
    from gui_app import GEOM_PARAMS, cross_section_annotations

    def settle(t=0.5):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.01)

    def texts():
        return [a for a in app._annot_artists if type(a).__name__ == "Text"]

    def no_overlaps():
        app.canvas.draw()
        r = app.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for t in texts()]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ov = min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1
                assert not ov, (app.preset_var.get(), texts()[i].get_text(), texts()[j].get_text())

    mat_label = " ".join(w.cget("text") for w in app.mat_frame.winfo_children()
                         if isinstance(w, ttk.Label))
    assert re.search(r"\bEr1\b", mat_label), mat_label
    assert not app.show_annot_var.get() and app._annot_artists == []

    cpw = {"W1", "W2", "H1", "T1", "D1", "G1", "Er1"}
    expected = {
        "Microstrip": ({"W1", "W2", "H1", "T1", "Er1"}, {}),
        "Microstrip ": ({"W1", "W2", "H1", "T1", "Er1", "C1", "C2", "CEr"},
                        dict(mask_c1=0.02, mask_c2=0.015, etchback=0.02)),
        "Coupled Microstrip": ({"W1", "W2", "H1", "T1", "S1", "Er1"}, {}),
        "Coplanar Waveguide (CPW)": (cpw, {}),
        "Grounded Coplanar Waveguide (CPWG)": (cpw, dict(mask_c1=0.02)),
        "Coupled CPW": (cpw | {"S1"}, {}),
        "Coupled CPWG": (cpw | {"S1"}, {}),
        "Stripline": ({"W1", "W2", "T1", "B", "Er1"}, {}),
        "Stripline ": ({"W1", "W2", "T1", "B", "H1", "Er1", "Er2"}, dict(h1=0.25, er2=3.0)),
        "Coupled Stripline": ({"W1", "W2", "T1", "B", "H1", "S1", "Er1"}, dict(h1=0.2)),
        "Broadside Coupled Stripline": (["W1", "W2", "T1", "H1", "H2", "H2", "Er1"], {}),
        "Broadside Coupled Stripline ": (["W1", "W2", "T1", "H1", "H2", "H2", "O1", "Er1",
                                          "Er2", "Er2"], dict(o=0.05, er2=3.0, etchback=0.01)),
        "Coaxial": ({"R1", "R2", "Er1"}, {}),
        "Parallel Wires": ({"R1", "D1", "Er1"}, {}),
        "Parallel Wires ": ({"R1", "D1", "Ti", "Er1", "Er2"}, dict(ins_t=0.3, ins_er=3.0)),
        "Twin-Lead": ({"R1", "D1", "Ti", "Tw", "Er1", "Er2", "Er3"}, {}),
        "Twin-Lead ": ({"R1", "D1", "Tw", "Er1", "Er3"}, dict(ins_t=0.0)),
        "Twin-Lead  ": ({"R1", "D1", "Ti", "Tf", "Tw", "Er1", "Er2", "Er3", "Er4"},
                        dict(foam_t=0.25)),
    }
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    app.show_annot_var.set(True)
    app._on_annot_options()
    for values in (False, True):
        app.annot_values_var.set(values)
        for name, (syms, edits) in expected.items():
            preset = name.strip()
            app.preset_var.set(preset)
            app._on_preset_change()
            for k, v in edits.items():
                app.param_vars[k][0].set(v)
            settle(0.5)
            if "mask_c1" in edits and "mask_c2" not in edits:
                syms = syms | {"C1", "CEr"}
            geo = app.last_geo
            specs = cross_section_annotations(geo)
            assert sorted(s["sym"] for s in specs) == sorted(syms), (name, specs)
            labels = {k: l for k, l, *_ in GEOM_PARAMS[preset]}
            vals = geo.build_vals
            for s in specs:
                lab = mat_label if s["key"] == "er" else labels[s["key"]]
                assert re.search(rf"\b{s['sym']}\b", lab), (name, s["sym"], lab)
                want = geo.build_er if s["key"] == "er" else vals[s["key"]]
                if s["sym"] == "W2" and vals.get("etchback"):
                    want = vals["w_t"] - 2 * vals["etchback"]
                if s["sym"] == "H1" and "h1" in vals and not vals["h1"]:
                    continue                                # derived interface height
                assert np.isclose(s["value"], want, rtol=1e-9), (name, s["sym"], s["value"], want)
            shown = sorted(t.get_text().split(" = ")[0] for t in texts())
            assert shown == sorted(syms), (name, shown)
            if values:
                assert all(" = " in t.get_text() for t in texts())
                w1 = [t.get_text() for t in texts() if t.get_text().startswith("W1 = ")]
                if w1:
                    assert w1[0] == f"W1 = {vals['w_b'] / 1e-3:.4g} mm", w1
            names = [t for t in app.ax.texts if t.get_gid() == "conductor_name"]
            assert names and not any(t.get_visible() for t in names), name
            no_overlaps()

    # length unit: labels follow it
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    settle(0.4)
    app.length_unit_var.set("mils")
    app._on_length_unit_change()
    settle(0.4)
    assert "W1 = 11.81 mils" in [t.get_text() for t in texts()], [t.get_text() for t in texts()]
    app.length_unit_var.set("mm")
    app._on_length_unit_change()
    settle(0.4)

    # zoom: re-laid out for the new view, same number of artists
    n = len(app._annot_artists)
    app.ax.set_xlim(-0.4e-3, 0.4e-3)
    app.ax.set_ylim(-0.1e-3, 0.4e-3)
    app.toolbar.user_view = True
    app.canvas.draw()
    settle(1.0)
    assert np.allclose(app._annot_view, app._current_view()), "annotations not refreshed"
    assert len(app._annot_artists) == n and all(a.axes is app.ax for a in app._annot_artists)
    assert len(app.ax.texts) == len(texts()) + len(
        [t for t in app.ax.texts if t.get_gid() == "conductor_name"])
    app.toolbar.home()
    settle(0.4)

    app.show_annot_var.set(False)
    app.annot_values_var.set(False)
    app._on_annot_options()
    settle(0.3)
    assert app._annot_artists == [] and len(app.ax.patches) == len(app.last_geo.conductors) + \
        len(app.last_geo.plot_region_fill)
    assert all(t.get_visible() for t in app.ax.texts if t.get_gid() == "conductor_name")
    print("[OK] Dimension annotations: every preset (incl. coating, etchback, two-layer "
          "stripline) shows exactly the symbols in its field labels, with the built "
          "dimensions; values in mm/mils; no overlapping labels; zoom re-layout; off "
          "restores the plain drawing")


def _check_output_catalogs(app):
    """Regression guard: for EVERY preset, every output the sweep / Monte
    Carlo windows offer is actually produced for that cross-section (a
    floating wire pair is solved as one differential line, so it must get
    the single-line outputs -- offering the coupled-pair ones gave empty
    sweeps and "impossible geometry" target searches). Plus the wire pair
    against the exact twin-lead formula, swept and target-searched."""
    import time
    from bem_core import compute_rlgc
    from gui_app import (sweep_line_count, sweep_output_catalog, sweep_output_values,
                         SweepDialog, MonteCarloDialog, SWEEP_OUTPUTS_FLOATING_PAIR)

    def settle(t=0.3):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.005)

    for preset, spec in GEOM_PARAMS.items():
        vals = {k: (d * 1e-3 if sc == LEN else d) for k, _, d, sc, _ in spec}
        geo = build_geometry(preset, vals, 4.4, 0.02, 5.8e7)
        n, floating = sweep_line_count(geo)
        res = compute_rlgc(geo, 1e9)
        assert res.C.shape == (n, n), (preset, res.C.shape, n)
        out = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, 1e9, L_int=res.L_int)
        missing = [o[0] for o in sweep_output_catalog(n, floating)
                   if not np.isfinite(out.get(o[0], np.nan))]
        assert not missing, (preset, missing)
        assert floating == (preset in ("Parallel Wires", "Twin-Lead")), preset

    # wire pair: radius 0.5 mm (1 mm diameter), Er 1: the exact twin-lead
    # impedance is (eta0/pi) acosh(D/d), 297.1 ohm at D = 6 mm
    eta0 = 376.730313668
    app.preset_var.set("Parallel Wires")
    app._on_preset_change()
    app.param_vars["a"][0].set(0.5)
    app.param_vars["d"][0].set(6.0)
    app.er_var.set(1.0)
    app.tand_var.set(0.0)
    settle()
    d = SweepDialog(app)
    settle()
    assert d.outputs is SWEEP_OUTPUTS_FLOATING_PAIR and d.n_lines == 1 and d.floating_pair
    assert d.output_var.get().startswith("Re(Z_diff), pair impedance")
    d.param_var.set("Center-to-center spacing D1")
    d._on_param_change()
    d.min_var.set("2")
    d.max_var.set("12")
    d.points_var.set("6")
    d.run()
    while d._job is not None:
        settle(0.05)
    r = d.results
    assert all(row is not None for row in r["rows"]), r["errors"]
    errs = [abs(row["z0_ll"] / (eta0 / np.pi * np.arccosh(x / 1.0)) - 1)
            for x, row in zip(r["xs"], r["rows"])]
    assert max(errs) < 1e-3, errs
    # the lossy Re(Z_diff) also carries the wires' internal inductance
    # (+0.15% at D = 2 mm, 1 GHz) -- a little above the lossless value
    errs = [row["re_z0"] / row["z0_ll"] - 1 for row in r["rows"]]
    assert all(0 < e < 3e-3 for e in errs), errs
    d.target_var.set("300")
    d.find_target()
    while d._job is not None:
        settle(0.05)
    x = d.search["result"]["x"] if isinstance(d.search, dict) and "result" in d.search else None
    want = np.cosh(300 / (eta0 / np.pi))                     # D in mm for d = 1 mm
    assert "gives Re(Z_diff), pair impedance = 300" in d.status_var.get(), d.status_var.get()
    got = float(d.status_var.get().split(" = ")[1].split(" mm")[0])
    # the lossless formula's D, less a little: the target is the lossy
    # Re(Z_diff), which the internal inductance raises (~0.15%)
    assert -3e-3 < got / want - 1 < 0, (got, want, x)
    d._on_close()
    m = MonteCarloDialog(app)
    settle()
    assert m.outputs is SWEEP_OUTPUTS_FLOATING_PAIR
    # in air (Er1 = 1) Er1 is not preselected: only R1 and D1 vary
    assert {r_["p"]["key"] for r_ in m.rows if r_["use"].get()} == {"a", "d"}
    m.trials_var.set("8")
    m.seed_var.set("1")
    m.run()
    while m._job is not None:
        settle(0.05)
    assert all(row is not None for row in m.results["rows"]), m.results["errors"]
    assert m.sens is not None and m.sens["metrics"]["re_z0"]["short"] == "Re(Z_diff)"
    m._on_close()
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.dielectric_combo.set("FR-4 (PCB, ~1 GHz)")
    app._on_dielectric_preset()
    settle()
    print(f"[OK] Output lists: every preset's sweep / Monte Carlo outputs are produced (wire pair "
          f"= one differential line); wire pair d = 1 mm vs exact twin-lead formula over D = "
          f"2-12 mm within {100 * max(errs):.3f}%, 300 ohm search D = {got:.4f} mm (exact "
          f"{want:.4f}); Monte Carlo OK")


def _check_monte_carlo(app):
    """Monte Carlo: the analysis helpers on known data (variance shares,
    signs, R^2, distributions, yield); the dialog's parameter table
    (numerical settings excluded, zero / not-modelled parameters fixed,
    input validation); a microstrip run whose Pareto shares agree with an
    independent finite-difference sensitivity calculation; reproducibility
    with a seed; unphysical draws skipped; Stop; output switch without
    re-solving; CSV export."""
    import time
    import gui_app
    from gui_app import monte_carlo_sensitivity_text

    def monte_carlo_sensitivity_text_(sens):
        return monte_carlo_sensitivity_text(sens, ["re_z0", "eps_eff", "delay"])
    from gui_app import (MonteCarloDialog, monte_carlo_deltas, monte_carlo_stats,
                         variance_contributions, monte_carlo_parameters, MC_DISTRIBUTIONS,
                         monte_carlo_short_name)
    from bem_core import compute_rlgc

    def settle(t=0.3):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.005)

    def run_to_end(d, limit=300):
        d.run()
        t_end = time.time() + limit
        while d._job is not None and time.time() < t_end:
            settle(0.05)
        assert d._job is None, "Monte Carlo run did not finish"

    # (a) helpers on known data
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(4000, 3))
    pct, sign, r2 = variance_contributions(X, 3 * X[:, 0] - X[:, 1] + 1e-6 * rng.normal(size=4000))
    # with the true input spreads the shares are exact even from few samples
    pct_s, _, _ = variance_contributions(X[:12], 3 * X[:12, 0] - X[:12, 1], [1 / 3 ** 0.5] * 3)
    assert np.allclose(pct_s, [90, 10, 0], atol=1e-6), pct_s
    assert np.allclose(pct, [90, 10, 0], atol=1.0) and list(sign[:2]) == [1, -1] and r2 > 0.999, \
        (pct, sign, r2)
    _, _, r2n = variance_contributions(X, X[:, 0] ** 2)
    assert r2n < 0.1, r2n                                # nonlinear: flagged by a low R^2
    du = monte_carlo_deltas([5, 10], 20000, MC_DISTRIBUTIONS[0], np.random.default_rng(1))
    assert np.all(np.abs(du) <= [0.05, 0.10]) and np.allclose(du.std(0), [0.05, 0.10] / np.sqrt(3),
                                                               rtol=0.03)
    dg = monte_carlo_deltas([6], 20000, MC_DISTRIBUTIONS[1], np.random.default_rng(1))
    assert abs(dg.std() / 0.02 - 1) < 0.03, dg.std()       # +/-6% = 3 sigma
    st = monte_carlo_stats([1, 2, 3, 4], lo=1.5, hi=3.5)
    assert st["yield"] == 50.0 and st["n_pass"] == 2 and st["mean"] == 2.5

    # (b) the dialog's parameter table
    app.preset_var.set("Microstrip")
    app._on_preset_change()
    settle()
    keys = [p["key"] for p in monte_carlo_parameters("Microstrip", "mm")]
    assert "mesh_density" not in keys and "wsub_factor" not in keys and "w_both" in keys
    assert {monte_carlo_short_name(p) for p in monte_carlo_parameters("Microstrip", "mm")} >= \
        {"W1 & W2", "W1", "W2", "H1", "T1", "Er1", "sigma", "f"}
    d = MonteCarloDialog(app)
    settle()
    rows = {r["p"]["key"]: r for r in d.rows}
    assert {k for k, r in rows.items() if r["use"].get()} == {"w_both", "h", "t", "er"}
    assert rows["etchback"]["nominal"] == 0 and "disabled" in rows["etchback"]["check"].state()
    assert "disabled" in rows["mask_er"]["check"].state()          # no coating in the model
    for k, r in rows.items():
        r["use"].set(k in ("w_both", "h", "er"))
    rows["h"]["pct"].set("0")
    d.run()
    assert d._job is None and "must be > 0" in d.status_var.get()
    rows["h"]["pct"].set("5")
    d.trials_var.set("4")
    d.run()
    assert d._job is None and "Trials must be between 5" in d.status_var.get()

    def buttons(w):
        out = []
        for c in w.winfo_children():
            if c.winfo_class() == "TButton":
                out.append(c.cget("text"))
            out += buttons(c)
        return out
    assert "Monte Carlo..." in buttons(app) and "Parameter sweep..." in buttons(app)

    # (c) microstrip Re(Z0), W1&W2 / H1 / Er1 at +/-5%: Pareto shares vs an
    #     independent finite-difference sensitivity estimate. For uniform
    #     tolerances p_i the share of parameter i is (S_i p_i)^2 / sum, with
    #     S_i = d Z0 / d ln(x_i).
    d.trials_var.set("100")
    d.seed_var.set("11")
    run_to_end(d)
    r = d.results
    assert sum(row is not None for row in r["rows"]) == 100 and not r["errors"]
    assert d.status_var.get().startswith("Done: 100 of 100") and "seed 11" in d.status_var.get()
    order, pct, sign, r2 = d.pareto()
    names = [r["params"][i]["key"] for i in order]
    ctx = r["context"]

    def z0(params_f):
        vals, er, tand, sigma, f = gui_app.monte_carlo_inputs(ctx, r["params"], params_f)
        res = compute_rlgc(build_geometry("Microstrip", vals, er, tand, sigma), freq_hz=f)
        return gui_app.sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f, L_int=res.L_int)["re_z0"]
    S = []
    for i in range(len(r["params"])):
        e = np.zeros(len(r["params"]))
        e[i] = 0.01
        S.append((z0(e) - z0(-e)) / 0.02)
    S = np.array(S)
    want = 100 * (S * 0.05) ** 2 / np.sum((S * 0.05) ** 2)
    # (the shares use the specified input spreads, so with an almost linear
    # response they match the finite-difference estimate closely)
    assert r2 > 0.99 and np.all(np.abs(pct - want) < 2), (pct, want, r2)
    assert list(sign) == list(np.sign(S)), (sign, S)     # H1 up -> Z0 up; W, Er up -> down
    assert names == [r["params"][i]["key"] for i in np.argsort(-want)], (names, want)
    pareto_art = [p for p in d.ax_par.patches]
    assert len(pareto_art) == 3 and d.ax_cum is not None
    cum = d.ax_cum.lines[0].get_ydata()
    # (the shares include the unexplained variance, so they add up to ~R^2)
    assert abs(cum[-1] - 100 * r2) < 0.5 and np.all(np.diff(cum) >= 0), (cum, r2)
    assert len(d.ax_hist.patches) > 3                     # histogram bars

    # parameter sensitivity: same shares as the Pareto; slopes = the
    # finite-difference sensitivities, normalized (%/%)
    from gui_app import monte_carlo_sensitivity, MC_SENS_VALUES
    sens = monte_carlo_sensitivity(r, d.outputs)
    m = sens["metrics"]["re_z0"]
    assert np.allclose(100 * m["share"], pct, atol=1e-9) and m["slope_unit"] == "%/%"
    s_fd = S / r["nominal"]["re_z0"]
    assert np.allclose(m["slope"], s_fd, rtol=0.03, atol=0.003), (m["slope"], s_fd)
    sig_in = gui_app.monte_carlo_sigmas(r["pcts"], r["dist"])
    assert np.allclose(m["effect"], np.abs(m["slope"]) * r["nominal"]["re_z0"] * sig_in)
    assert abs(m["share"].sum() - m["r2"]) < 0.01
    d._show_sensitivity()
    settle()
    assert d.display_var.get() == "sens" and d.ax_hist is None
    assert len(d.sens_axes) == 3                          # Z0, eps_eff, delay
    ylabels = [t.get_text() for t in d.sens_axes[0].get_yticklabels()]
    assert ylabels == [f"{n} \u00b15%" for n in ("W1 & W2", "H1", "Er1")], ylabels
    titles = [a.get_title(loc="left").split("\n")[0] for a in d.sens_axes]
    assert titles == ["Re(Z0)", "eps_eff", "Delay"], titles
    for val_key, val_name in MC_SENS_VALUES:
        d.sens_value_var.set(val_name)
        d._show_sensitivity()
        settle(0.2)
        vals_txt = [t.get_text() for t in d.sens_axes[0].texts]
        assert len(vals_txt) == 3, vals_txt
        if val_key == "share":
            assert all(t.endswith(" %") for t in vals_txt)
        if val_key == "slope":
            assert all(t.endswith("%/%") for t in vals_txt)
        if val_key == "effect":
            assert all(t.endswith("ohm") for t in vals_txt)
    d.sens_view_var.set("R, L, C, G")
    d._show_sensitivity()
    settle(0.2)
    assert [a.get_title(loc="left").split("\n")[0] for a in d.sens_axes] == ["R", "L", "C", "G"]
    table = d.sens_text.get("1.0", "end")
    for must in ("Parameter sensitivity, 100 trials", "Largest contributors", "Fit R^2",
                 "W1 & W2", "H1", "Er1"):
        assert must in table, must
    d.text_tabs.select(1)
    d.copy_table()
    assert d.clipboard_get().startswith("Parameter sensitivity")
    stats_txt = d.stats_text.get("1.0", "end")
    assert all(o[1][:37] in stats_txt for o in d.outputs), stats_txt
    d.display_var.set("pareto")
    d.sens_view_var.set(d.sens_views[0][1])
    d._replot()
    settle(0.2)
    assert d.ax_hist is not None and d.sens_axes == []

    # spec limits -> yield in the histogram's text box
    nom = r["nominal"]["re_z0"]
    d.spec_lo_var.set(f"{nom - 1:.3f}")
    d.spec_hi_var.set(f"{nom + 1:.3f}")
    settle()
    box = [t.get_text() for t in d.ax_hist.texts if "yield" in t.get_text()]
    ys = d._samples()[1]
    exp = 100 * np.mean((ys >= float(f"{nom - 1:.3f}")) & (ys <= float(f"{nom + 1:.3f}")))
    assert box and f"yield = {exp:.1f}%" in box[0], (box, exp)

    # output switch: re-plot without re-solving
    calls = []
    orig = gui_app.compute_rlgc
    gui_app.compute_rlgc = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        d.output_var.set(d.output_combo["values"][3])     # effective permittivity
        d._on_output_change()
        settle()
    finally:
        gui_app.compute_rlgc = orig
    assert calls == [] and "Effective permittivity" in d.ax_par.get_title()
    o_eps = d.pareto()
    assert o_eps[0][0] == [i for i, p in enumerate(r["params"]) if p["key"] == "er"][0]

    # CSV
    path = os.path.join(tempfile.mkdtemp(), "mc.csv")
    d.write_csv(path)
    lines = open(path).read().splitlines()
    assert lines[0].startswith("#") and "seed 11" in lines[1]
    assert any("Pareto for Effective permittivity" in l for l in lines)
    data = [l for l in lines[:lines.index("")] if not l.startswith("#")]   # trial table
    assert len(data) == 101 and data[0].startswith('"trial"')
    assert len(data[1].split(",")) == 1 + 3 + len(d.outputs)

    assert any("Parameter sensitivity (all outputs)" in l for l in lines)
    assert any(l.startswith('"Re(Z0)","ohm","%/%"') for l in lines)

    # (c2) scaling every dimension together leaves Z0, eps_eff, L, C and the
    #      delay unchanged, so with all the lengths varied their slopes add
    #      up to ~0 (an independent check of the fitted slopes)
    #      (+/-1 %: small enough that the fit isn't disturbed by the slight
    #      curvature of the response; the solver itself is scale-invariant to
    #      a few ppm)
    for k, rr in rows.items():
        rr["use"].set(k in ("w_both", "h", "t"))
        rr["pct"].set("1")
    d.trials_var.set("15")
    d.seed_var.set("4")
    run_to_end(d)
    sens = monte_carlo_sensitivity(d.results, d.outputs)
    for key in ("re_z0", "eps_eff", "L", "C", "delay"):
        s = sens["metrics"][key]["sum_len_slope"]
        assert s is not None and abs(s) < 0.01, (key, s)
    assert sens["metrics"]["R"]["sum_len_slope"] is None          # R does scale
    assert "sum, length slopes" in monte_carlo_sensitivity_text_(sens)
    for k, rr in rows.items():
        rr["use"].set(k in ("w_both", "h", "er"))
        rr["pct"].set("5")

    # (d) same seed -> same trials and results
    d.output_var.set(d.output_combo["values"][0])
    d._on_output_change()
    d.trials_var.set("8")
    d.seed_var.set("5")
    run_to_end(d)
    first = [row["re_z0"] for row in d.results["rows"]]
    run_to_end(d)
    assert [row["re_z0"] for row in d.results["rows"]] == first

    # (e) unphysical draws are skipped and reported (Er1 +/-100% uniform:
    #     Er1 < 1 in ~11% of the trials)
    for k, rr in rows.items():
        rr["use"].set(k == "er")
    rows["er"]["pct"].set("100")
    d.trials_var.set("40")
    d.seed_var.set("2")
    run_to_end(d)
    errs = d.results["errors"]
    assert errs and all("Er1" in e for e in errs.values()), errs
    assert all(d.results["context"]["er"] * (1 + d.results["deltas"][i][0]) < 1 for i in errs)
    assert "skipped" in d.status_var.get()
    rows["er"]["pct"].set("5")

    # (f) Stop
    d.trials_var.set("300")
    d.seed_var.set("")
    d.run()
    settle(1.0)
    d.stop()
    t_end = time.time() + 30
    while d._job is not None and time.time() < t_end:
        settle(0.05)
    done = sum(row is not None for row in d.results["rows"])
    assert 0 < done < 300 and d.status_var.get().startswith("Stopped"), d.status_var.get()
    assert str(d.csv_btn["state"]) == "normal"
    d._on_close()
    app.update()
    print(f"[OK] Monte Carlo: variance shares / signs / R^2 / distributions / yield verified on "
          f"known data; microstrip Re(Z0) Pareto {', '.join(f'{n}={p:.0f}%' for n, p in zip(names, pct[order]))} "
          f"matches finite-difference sensitivities ({', '.join(f'{w:.0f}%' for w in want[order])}), "
          f"R^2={r2:.4f}; sensitivity slopes = finite-difference values, shares = Pareto, "
          f"length slopes of Z0/eps_eff/L/C/delay sum to ~0 (scale invariance); views, values, "
          f"tables, copy; seed repeatable; unphysical draws skipped; Stop, output switch, CSV OK")


def _check_roughness(app):
    """Surface roughness controls (Conductor material): None by default with
    no parameter entries shown; Hammerstad / Groisse show Rq, Huray shows r
    and SR; a rough solve raises R by exactly the model's K (as reported),
    marks a smooth solve stale, reaches the report, a parameter sweep and
    the S-parameter dialog; a bad entry is refused."""
    from bem_core import Roughness
    from gui_app import SweepDialog

    def shown():
        return sorted(k for k, (lbl, ent) in app._rough_widgets.items() if ent.winfo_ismapped())

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.update()
    assert app.rough_model_var.get() == "None" and shown() == []
    for model, keys in (("Hammerstad", ["rq"]), ("Groisse", ["rq"]), ("Huray", ["r", "sr"]),
                        ("None", [])):
        app.rough_model_var.set(model)
        app._layout_roughness()
        app.update()
        assert shown() == keys, (model, shown())
    app.on_solve()
    app.update()
    smooth = app.last_result
    assert smooth.roughness is None and smooth.rough_K is None
    app.rough_model_var.set("Huray")
    app._layout_roughness()
    app.rough_r_var.set("0.5")
    app.rough_sr_var.set("2.0")
    app.update()
    assert "inputs changed" in app.stale_var.get(), "a roughness change should mark results stale"
    app.on_solve()
    app.update()
    rough = app.last_result
    K = Roughness("Huray", nodule_r=0.5e-6, surface_ratio=2.0).factor([rough.freq_hz], app.sigma_var.get())[0]
    assert abs(rough.rough_K / K - 1) < 1e-12 and K > 1.1
    assert abs(rough.R_hf[0, 0] / (K * smooth.R_hf[0, 0]) - 1) < 1e-12
    assert rough.R[0, 0] > smooth.R[0, 0] and rough.L_int[0, 0] > smooth.L_int[0, 0] > 0
    report = app._build_report_text(rough, app.last_geo, app.last_meta)
    assert "Surface roughness: Huray" in report and "R_dc" in report and "L_int" in report
    assert "Skin depth" in report and "engineering approximation" not in report
    # sweep: the roughness travels with the sweep context
    dlg = SweepDialog(app)
    dlg.update()
    c = dlg._snapshot_context({"kind": "geom"})
    assert c["roughness"].model == "Huray"
    dlg.destroy()
    # S-parameters: uses the solved geometry's roughness and L_int
    sd = SParamDialog(app, app.last_geo, app.last_result, app.last_meta)
    sd.update()
    assert sd._mf.roughness is not None and sd._mf.L_int is not None
    sd.destroy()
    # a bad entry is refused (Solve reports the ValueError) and shows as stale
    app.rough_r_var.set("0")
    app.update()
    try:
        app._roughness()
        raise AssertionError("a zero nodule radius should be refused")
    except ValueError as e:
        assert "must be > 0" in str(e)
    assert "inputs changed" in app.stale_var.get()
    app.rough_r_var.set("0.5")
    app.rough_model_var.set("None")
    app._layout_roughness()
    app.on_solve()
    app.update()
    print(f"[OK] Roughness: None by default; entries per model; Huray K = {K:.3f} at "
          f"{rough.freq_hz / 1e9:g} GHz scales R_hf exactly (R {smooth.R[0, 0]:.2f} -> "
          f"{rough.R[0, 0]:.2f} ohm/m); stale flag, report, sweep context, S-parameters; "
          f"bad entry refused")


def _check_roughness_sweep_mc(app):
    """Roughness parameters in the parameter sweep and Monte Carlo: listed
    only for the main window's roughness model (none for "None"; Rq for
    Hammerstad / Groisse; nodule radius and surface ratio for Huray); a
    nodule-radius sweep equals direct solves and raises R; a roughness-
    model change refreshes the list; Apply copies a found value into the
    roughness entry; in Monte Carlo the roughness rows show their nominal
    values, are not preselected, and a run varying only the nodule radius
    puts ~100% of R's variance on it."""
    import time
    from gui_app import (SweepDialog, MonteCarloDialog, sweep_parameter_catalog,
                         monte_carlo_short_name)
    from bem_core import Roughness, compute_rlgc

    def settle(t=0.3):
        t_end = time.time() + t
        while time.time() < t_end:
            app.update()
            time.sleep(0.005)

    def labels(d):
        return [p["label"] for p in d.params]

    app.preset_var.set("Microstrip")
    app._on_preset_change()
    app.rough_model_var.set("None")
    app._layout_roughness()
    settle()
    assert not any(p["kind"] == "rough" for p in sweep_parameter_catalog("Microstrip", "mm", "None"))
    for model, keys in (("Hammerstad", ["rough_rq"]), ("Groisse", ["rough_rq"]),
                        ("Huray", ["rough_r", "rough_sr"])):
        cat = sweep_parameter_catalog("Microstrip", "mm", model)
        assert [p["key"] for p in cat if p["kind"] == "rough"] == keys, model
        assert cat[-1]["key"] == "freq"
    d = SweepDialog(app)
    settle()
    assert not any("Roughness" in lb for lb in labels(d))
    d.destroy()

    app.rough_model_var.set("Huray")
    app._layout_roughness()
    app.rough_r_var.set("0.5")
    app.rough_sr_var.set("2.0")
    settle()
    d = SweepDialog(app)
    settle()
    lbl = "Roughness nodule radius r (Huray)"
    assert lbl in labels(d) and "Roughness surface ratio SR (Huray)" in labels(d)
    d.param_var.set(lbl)
    d._on_param_change()
    assert d.min_var.get() == "0.25" and d.max_var.get() == "1"     # around the 0.5 um nominal
    d.freq_var.set("10")
    d.min_var.set("0.25")
    d.max_var.set("1")
    d.points_var.set("3")
    d.run()
    while d._job is not None or str(d.run_btn.cget("state")) == "disabled":
        app.update()
        time.sleep(0.002)
    rows = d.results["rows"]
    assert all(r is not None for r in rows), d.results["errors"]
    Rs = [r["R"] for r in rows]
    assert Rs[0] < Rs[1] < Rs[2], Rs
    geo = build_geometry("Microstrip", app._collect_vals(), app.er_var.get(), app.tand_var.get(),
                         app.sigma_var.get(), roughness=Roughness("Huray", nodule_r=1e-6,
                                                                  surface_ratio=2.0))
    ref = compute_rlgc(geo, 10e9)
    assert abs(Rs[2] / ref.R[0, 0] - 1) < 1e-12, (Rs[2], ref.R[0, 0])
    # Apply a (found) value: goes into the roughness entry
    p = d._param()
    d.search = dict(param=p, result=dict(x=0.7), context=d.results["context"],
                    preset="Microstrip")
    d.apply_target()
    assert app.rough_r_var.get() == "0.7", app.rough_r_var.get()
    app.rough_r_var.set("0.5")
    # model change while the dialog is open: list refreshed on Run
    app.rough_model_var.set("Groisse")
    app._layout_roughness()
    settle()
    d.run()
    settle()
    assert "roughness model changed" in d.status_var.get() and "Roughness Rq (Groisse)" in labels(d)
    d.destroy()

    # Monte Carlo
    app.rough_model_var.set("Huray")
    app._layout_roughness()
    settle()
    m = MonteCarloDialog(app)
    settle()
    rows = {r["p"]["key"]: r for r in m.rows}
    assert rows["rough_r"]["nominal"] == 0.5 and rows["rough_sr"]["nominal"] == 2.0
    assert not rows["rough_r"]["use"].get() and not rows["rough_sr"]["use"].get()
    assert monte_carlo_short_name(rows["rough_r"]["p"]) == "Nodule r"
    for k, r in rows.items():
        r["use"].set(k == "rough_r")
    rows["rough_r"]["pct"].set("20")
    m.trials_var.set("12")
    m.seed_var.set("3")
    m.freq_var.set("10")
    m.run()
    t_end = time.time() + 300
    while m._job is not None and time.time() < t_end:
        settle(0.05)
    res = m.results
    assert all(r is not None for r in res["rows"]), res["errors"]
    Rv = np.array([r["R"] for r in res["rows"]])
    assert Rv.std() > 0.01 * Rv.mean()
    o = next(o for o in m.outputs if o[0] == "R")
    m.output_var.set(SweepDialog._output_title(o))
    order, pct, sign, r2 = m.pareto()
    assert pct[0] > 95 and sign[0] > 0, (pct, sign, r2)
    m.destroy()
    app.rough_model_var.set("None")
    app._layout_roughness()
    settle()
    print(f"[OK] Roughness in sweep / Monte Carlo: listed per model (none / Rq / r & SR); "
          f"r sweep 0.25-1 um at 10 GHz: R {Rs[0]:.1f} -> {Rs[2]:.1f} ohm/m = direct solves; "
          f"model change refreshes the list; Apply sets the entry; MC: nominal 0.5 um / 2, "
          f"not preselected, varying r alone -> {pct[0]:.1f}% of R's variance")


def _check_sparam_dialog(app):
    """Regression guard for the S-parameter feature: for a single-conductor
    preset (-> .s2p, 2-port) and a coupled preset (-> .s4p, 4-port), open
    the dialog, Compute, and check the result is reciprocal and passive and
    exports a well-formed Touchstone file."""
    for preset, expect_ports in (("Microstrip", 2), ("Coupled Stripline", 4)):
        app.preset_var.set(preset)
        app._on_preset_change()
        app.update()
        app.on_preview()
        app.on_solve()
        app.update()
        assert app.sparam_btn.instate(["!disabled"]), "S-param button should enable after Solve"

        dlg = SParamDialog(app, app.last_geo, app.last_result, app.last_meta)
        dlg.update()
        result = dlg.last_sparam
        assert result is not None and result.n_ports == expect_ports, (preset, result)

        s = result.s
        recip_err = np.max(np.abs(s - np.transpose(s, (0, 2, 1))))
        sv = np.linalg.svd(s, compute_uv=False)
        assert recip_err < 1e-6, f"{preset}: S not reciprocal, err={recip_err}"
        assert sv.max() <= 1.0 + 1e-6, f"{preset}: S not passive, max singular value={sv.max()}"

        tmp_path = tempfile.mktemp(suffix=sparams.touchstone_extension(expect_ports))
        comments = sparams.model_comments(result, "smoke test", dlg.sweep_var.get())
        sparams.write_touchstone(tmp_path, result.freq_hz, result.s, z0=result.z0,
                                  freq_unit=dlg.ts_unit_var.get(), fmt=dlg.fmt_var.get(),
                                  comments=comments)
        with open(tmp_path) as f:
            text = f.read()
        assert f"S {dlg.fmt_var.get()}" in text
        os.remove(tmp_path)

        # Regression guard for the differential/common/modal impedance
        # feature: a 2-conductor coupled preset must show the odd/even
        # modal breakdown in both the main Solve report and the
        # S-parameter dialog's "Derived quantities" panel; a 1-conductor
        # preset must show neither (it's undefined for a single line).
        report = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
        info_text = dlg.info_text.get("1.0", tk.END)
        if len(app.last_result.names) == 2:
            assert "Differential impedance Z_diff" in report, f"{preset}: missing modal section in report"
            assert "Common-mode impedance" in report
            assert "Differential impedance Z_diff" in info_text, (
                f"{preset}: missing modal section in S-param dialog info panel")
            modal = sparams.modal_quantities(app.last_result.R, app.last_result.L,
                                              app.last_result.G, app.last_result.C,
                                              app.last_result.freq_hz,
                                              L_int=app.last_result.L_int)
            assert modal.valid
            # Z_diff should be roughly 2x a typical single-ended Z0 and
            # Z_common roughly half -- sanity range check, not exact.
            assert 20.0 < modal.Z_diff[0].real < 200.0, modal.Z_diff[0]
            assert 5.0 < modal.Z_common[0].real < 100.0, modal.Z_common[0]
            print(f"     Modal impedances OK: Z_diff={modal.Z_diff[0]:.3f} ohm, "
                  f"Z_common={modal.Z_common[0]:.3f} ohm, "
                  f"Z0_odd={modal.Z0_odd:.3f} ohm, Z0_even={modal.Z0_even:.3f} ohm")
        else:
            assert "Differential impedance Z_diff" not in report
            assert "Differential impedance Z_diff" not in info_text

        dlg.destroy()
        print(f"[OK] S-parameters ({preset}): {result.n_ports}-port, reciprocity err={recip_err:.2e}, "
              f"max singular value={sv.max():.6f}, Touchstone export OK")


def _check_single_window_on_close():
    """Regression guard for "closing the window opens a second, empty
    one": the merged single-file build used to contain two
    `if __name__ == "__main__": main()` blocks (gui_app.py's and
    main.py's), so closing the first window started a second App. Also
    checks that closing via the window's X (WM_DELETE_WINDOW), with a
    live-preview redraw still pending, shuts down cleanly."""
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    from bem_core import APP_VERSION
    from build_single_file import output_name
    with open(os.path.join(here, output_name(APP_VERSION))) as f:
        guards = [l for l in f if re.match(r"^if __name__ == [\"']__main__[\"']", l)]
    assert len(guards) == 1, f"single-file build has {len(guards)} __main__ blocks"

    app2 = App()
    app2.update()
    app2.param_vars["h"][0].set(0.3)          # leaves a debounced redraw pending
    assert app2._preview_job is not None
    handler = app2.protocol("WM_DELETE_WINDOW")
    app2.tk.eval(handler)                     # exactly what clicking the X does
    try:
        alive = bool(app2.winfo_exists())
    except tk.TclError:
        alive = False
    assert not alive, "window should be gone after WM_DELETE_WINDOW"
    print("[OK] Closing the window: single-file build has one __main__ block; the X button "
          "cancels pending redraws and closes cleanly")


def _check_plot_controls_visible(app):
    """Regression guard for "field/contour controls hidden at startup":
    at the default window size and a smaller one, every widget under the
    cross-section plot (field controls, toolbar, note) must get its full
    requested height inside the plot frame -- the plot is what shrinks."""
    import time
    for size in ("1280x820", "1000x560"):
        app.geometry(size)
        app.update()
        time.sleep(0.2)
        app.update()
        frame = app.canvas.get_tk_widget().master
        bottom = frame.winfo_rooty() + frame.winfo_height()
        for w in frame.winfo_children():
            if w is app.canvas.get_tk_widget():
                continue
            assert w.winfo_ismapped() and w.winfo_height() >= w.winfo_reqheight(), \
                (size, type(w).__name__, w.winfo_height(), w.winfo_reqheight())
            assert w.winfo_rooty() + w.winfo_height() <= bottom + 1, (size, type(w).__name__)
        assert app.canvas.get_tk_widget().winfo_height() > 150, size
        if size == "1280x820":
            # the field-option row (3 checkboxes + excitation list) fits across
            right = frame.winfo_rootx() + frame.winfo_width()
            for row in (app.excitation_combo.master, app.annot_values_check.master):
                for w in row.winfo_children():
                    assert w.winfo_ismapped() and \
                        w.winfo_rootx() + w.winfo_width() <= right + 1, \
                        (type(w).__name__, w.winfo_rootx() + w.winfo_width(), right)
    app.geometry("1280x820")
    app.update()
    print("[OK] Plot controls (field options, toolbar, note) fully visible at 1280x820 and "
          "1000x560; the plot shrinks instead")


def _check_license_and_version(app):
    """GPL boilerplate at the start of every project file (after any "#!"
    line), with the file's own name and the version/date from bem_core;
    LICENSE holds the GPL v3 text; the version appears in the window
    title, About box (with the license notice) and the results report."""
    from bem_core import APP_VERSION, APP_DATE
    from gui_app import AboutDialog, about_text
    from build_single_file import output_name
    here = os.path.dirname(os.path.abspath(__file__))
    files = ["bem_core.py", "geometries.py", "sparams.py", "gui_app.py", "main.py",
             "build_single_file.py", "validate.py", "validate_sparams.py", "smoke_test_gui.py",
             output_name(APP_VERSION)]
    # the single-file build is named after the version, and only the current
    # one is in the folder (no stale builds, no old fixed name)
    assert output_name(APP_VERSION) == "bem_tline_solver_" + APP_VERSION.replace(".", "_") + ".py"
    builds = sorted(f for f in os.listdir(here) if f == "bem_tline_solver_single_file.py" or
                    re.fullmatch(r"bem_tline_solver_\d+_\d+_\d+\.py", f))
    assert builds == [output_name(APP_VERSION)], builds
    for fname in files:
        with open(os.path.join(here, fname), encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        i = 1 if lines[0].startswith("#!") else 0
        assert lines[i] == f"# {fname}", (fname, lines[i])
        assert lines[i + 1] == f"# {APP_DATE}  Version {APP_VERSION}", (fname, lines[i + 1])
        head = "\n".join(lines[i:i + 22])
        for must in ("Developed by Ray Anderson WB6TPU with assistance from Claude.ai",
                     "Copyright (C) 2026  Raymond E. Anderson",
                     "either version 3 of the License",
                     "<https://www.gnu.org/licenses/>"):
            assert must in head, (fname, must)
    with open(os.path.join(here, "LICENSE"), encoding="utf-8") as fh:
        lic = fh.read()
    assert "GNU GENERAL PUBLIC LICENSE" in lic and "Version 3, 29 June 2007" in lic

    # README: version line at the top and the newest Version-history entry
    from build_single_file import readme_name
    readmes = sorted(f for f in os.listdir(here) if re.fullmatch(
        r"README(_bem_tline_solver_\d+_\d+_\d+)?\.md", f))
    assert readmes == [readme_name(APP_VERSION)] == [
        "README_bem_tline_solver_" + APP_VERSION.replace(".", "_") + ".md"], readmes
    with open(os.path.join(here, readme_name(APP_VERSION)), encoding="utf-8") as fh:
        readme = fh.read()
    assert f"Version {APP_VERSION} ({APP_DATE})" in readme.split("\n## ")[0], "README top line"
    hist = readme.split("## Version history", 1)[1]
    first = re.search(r"\*\*(\d+\.\d+\.\d+)\*\* \((\d{4}-\d\d-\d\d)\)", hist)
    assert first and first.groups() == (APP_VERSION, APP_DATE), \
        ("add a Version history entry for the new version", first and first.groups())
    assert output_name(APP_VERSION) in readme and \
        not re.search(r"bem_tline_solver_(?!" + APP_VERSION.replace(".", "_") +
                      r"\b)\d+_\d+_\d+\.py", readme.split("## Version history")[0]), \
        "README: update the single-file name to the current version"
    assert f"v{APP_VERSION}" in app.title()
    dlg = AboutDialog(app)
    app.update()
    shown = dlg.text.get("1.0", "end")
    assert APP_VERSION in shown and "WITHOUT ANY WARRANTY" in shown and shown.strip() == \
        about_text().strip()
    dlg.show_license()
    assert "TERMS AND CONDITIONS" in dlg.text.get("1.0", "end")
    dlg.destroy()
    app.on_solve()
    app.update()
    rep = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
    assert f"v{APP_VERSION} ({APP_DATE})" in rep.splitlines()[0]
    print(f"[OK] License/version: GPL header with version {APP_VERSION} ({APP_DATE}) at the "
          f"top of all {len(files)} files; LICENSE is GPL v3; title, About box and report "
          f"show the version")


def run():
    _check_single_window_on_close()
    app = App()
    app.update()
    _check_plot_controls_visible(app)
    _check_license_and_version(app)
    assert app.tk.eval('info exists tk_version'), "Tk did not initialize"
    _check_units_roundtrip(app)
    _check_plot_axis_units(app)
    _check_trapezoid_etch_factor(app)
    _check_trace_shape_fields(app)
    _check_soldermask(app)
    _check_stripline_stack(app)
    _check_broadside_stripline(app)
    _check_insulated_wires(app)
    _check_twin_lead(app)
    _check_cpwg_presets(app)
    _check_live_preview(app)
    _check_parameter_sweep(app)
    _check_target_search(app)
    _check_field_overlay(app)
    _check_colour_map(app)
    _check_annotations(app)
    _check_monte_carlo(app)
    _check_output_catalogs(app)
    _check_sparam_dialog(app)
    _check_roughness(app)
    _check_roughness_sweep_mc(app)
    # Regression guard for the "extra empty plot window" bug: that bug was
    # caused by matplotlib.pyplot creating its own hidden Tk root the
    # moment plt.subplots()/plt.figure() is called anywhere. gui_app.py now
    # builds its figure via matplotlib.figure.Figure directly, so pyplot
    # should never even be imported.
    assert "matplotlib.pyplot" not in sys.modules, (
        "matplotlib.pyplot got imported somewhere -- this can spawn an extra, "
        "unwanted Tk root/window alongside the main App window")

    failures = []
    for preset in GEOM_PARAMS.keys():
        try:
            app.preset_var.set(preset)
            app._on_preset_change()
            app.update()
            app.on_preview()
            app.update()
            app.on_solve()
            app.update()
            res = app.last_result
            print(f"[OK] {preset}: names={res.names} "
                  f"C_diag={[f'{res.C[i,i]:.4g}' for i in range(len(res.names))]} "
                  f"L_diag={[f'{res.L[i,i]:.4g}' for i in range(len(res.names))]} "
                  f"G_diag={[f'{res.G[i,i]:.4g}' for i in range(len(res.names))]} "
                  f"R_diag={[f'{res.R[i,i]:.4g}' for i in range(len(res.names))]}")

            # exercise the same report text + file-write path used by the
            # "Save results to file..." button, without the interactive
            # file dialog
            assert app.save_btn.instate(["!disabled"]), "Save button should be enabled after solve"
            report = app._build_report_text(app.last_result, app.last_geo, app.last_meta)
            assert preset in report
            assert "R matrix" in report and "L matrix" in report
            assert "G matrix" in report and "C matrix" in report
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                f.write(report)
                tmp_path = f.name
            with open(tmp_path) as f:
                saved = f.read()
            assert saved == report
            os.remove(tmp_path)
            print(f"     Save-to-file report OK ({len(report)} chars)")
        except Exception as e:
            traceback.print_exc()
            failures.append((preset, str(e)))
    app.destroy()
    if failures:
        print("\nFAILURES:")
        for p, e in failures:
            print(f"  {p}: {e}")
        raise SystemExit(1)
    print("\nALL GUI SMOKE TESTS PASSED")


if __name__ == "__main__":
    run()
