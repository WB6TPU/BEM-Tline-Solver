# gui_app.py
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
gui_app.py
==========

Tkinter GUI for the 2-D BEM transmission-line RLGC solver.

Left column  : geometry preset picker, dimension / material / frequency
               inputs, mesh-density control, Solve button.
Right column : cross-section drawing (matplotlib) on top -- redrawn live
               as the inputs change -- and RLGC results (R, L, G, C
               matrices + derived Z0/eps_eff) below.

Run with:  python3 main.py
"""

import datetime
import re
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import tkinter.font as tkfont
import traceback

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import Polygon as MplPolygon, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import (EngFormatter, FuncFormatter, Locator, LogLocator,
                               MaxNLocator, NullLocator)
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text

import geometries as G
from geometries import DEFAULT_MASK_ER, DEFAULT_MASK_TAND
from bem_core import compute_rlgc, compute_rlgc_vs_freq, solve_field, EPS0, MU0
from bem_core import Roughness, ROUGHNESS_MODELS
from bem_core import APP_NAME, APP_VERSION, APP_DATE, APP_AUTHOR, APP_CONTACT
import sparams

# ----------------------------------------------------------------------
# Material presets
# ----------------------------------------------------------------------

DIELECTRICS = {
    "Air / vacuum": (1.0, 0.0),
    "FR-4 (PCB, ~1 GHz)": (4.4, 0.02),
    "Rogers RO4003C": (3.55, 0.0027),
    "Rogers RO3003": (3.0, 0.0013),
    "Alumina (96%)": (9.8, 0.0002),
    "PTFE / Teflon": (2.1, 0.0004),
    "Polyimide": (3.4, 0.008),
    "Custom...": None,
}

CONDUCTORS = {
    "Copper (annealed)": 5.8e7,
    "Aluminum": 3.5e7,
    "Gold": 4.1e7,
    "Silver": 6.3e7,
    "Tin": 8.7e6,
    "Custom...": None,
}

MM = 1e-3          # mm -> m
MIL = 0.0254 * MM  # mil (thou) -> m   (1 mil = 0.001 in = 0.0254 mm)

# Sentinel used in GEOM_PARAMS, in place of a fixed numeric scale, for any
# field that is a physical length (as opposed to a dimensionless ratio/count
# like wsub_factor or mesh_density, or a boolean flag). A LEN field is
# entered by the user in whichever unit the global "Length units" selector
# is set to (mm or mils); the numeric default stored in the spec below is
# always expressed in mm and is converted to the active display unit when
# the field is created or whenever the unit selector changes.
LEN = "LEN"
UNIT_SCALES = {"mm": MM, "mils": MIL}

# ----------------------------------------------------------------------
# Per-preset parameter specification
#   key, label, default (in mm, for LEN fields), unit_scale
#   (LEN sentinel / fixed numeric scale / None for bool), display unit string
# ----------------------------------------------------------------------

#   Trace-shape fields (every preset except Coaxial / Parallel Wires, whose
#   conductors are round): "w_t" / "w_b" are the trace's top and bottom
#   widths. If they differ they are used as entered. If they are equal (W),
#   "etchback" trims the top by that much on each side (top = W - 2*x/2)
#   and "undercut" trims the bottom the same way; "etch_factor" (T/(x/2))
#   is an alternative to "etchback" for the top. See trace_width_kwargs().
#   On the CPW presets the ground fingers get the same per-edge trims.
#
#   Fields "mask_c1" / "mask_c2" / "mask_er" / "mask_tand" add an optional
#   soldermask/conformal coating, parametrized like Polar SI8000's coated
#   structures: C1 = coating thickness over the bare substrate, C2 = coating
#   thickness over the top of each trace/finger (C2 > 0 -> the coating
#   follows the conductor contour; C2 = 0 -> a flat slab C1 thick). See
#   geometries.py's "Soldermask / conformal coating" section. C1 = C2 = 0
#   (the default) disables it, reproducing the original uncoated model.
#   Only offered for presets with exposed top-layer copper (Microstrip,
#   Coupled Microstrip, CPW/CPWG, Coupled CPW/CPWG) -- not Stripline/Coupled Stripline
#   (fully embedded, no exposed top surface) or Coaxial/Parallel Wires
#   (round conductors).
#   Stripline / Coupled Stripline fields "h1" / "er2" / "tand2" /
#   "trace_in_lower" describe a two-layer dielectric between the grounds:
#   the main "Dielectric material" panel is then the LOWER layer (bottom
#   ground up to the interface at height H1), er2/tand2 the UPPER layer.
#   The trace sits on the interface (embedded in the upper layer) unless
#   "Trace embedded in lower dielectric" is ticked. Er2 = 0 (default) keeps
#   one homogeneous dielectric; H1 = 0 (default) keeps the trace centered.
#   See geometries.py's "Stripline" section.
GEOM_PARAMS = {
    "Microstrip": [
        ("w_t", "Trace width, top W2", 0.30, LEN, "mm"),
        ("w_b", "Trace width, bottom W1", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("h", "Substrate height H1", 0.254, LEN, "mm"),
        ("t", "Trace thickness T1", 0.035, LEN, "mm"),
        ("mask_c1", "Coating above substrate C1 (0 = none)", 0.0, LEN, "mm"),
        ("mask_c2", "Coating above trace C2 (0 = flat slab)", 0.0, LEN, "mm"),
        ("mask_er", "Coating dielectric CEr", DEFAULT_MASK_ER, 1.0, ""),
        ("mask_tand", "Coating loss tangent", DEFAULT_MASK_TAND, 1.0, ""),
        ("wsub_factor", "Model half-width factor (x (W1+2H1))", 14.0, 1.0, ""),
        ("mesh_density", "Mesh density (elements across w)", 24, 1.0, ""),
    ],
    "Coupled Microstrip": [
        ("w_t", "Trace width, top W2 (each)", 0.30, LEN, "mm"),
        ("w_b", "Trace width, bottom W1 (each)", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("s", "Edge-to-edge gap S1", 0.20, LEN, "mm"),
        ("h", "Substrate height H1", 0.254, LEN, "mm"),
        ("t", "Trace thickness T1", 0.035, LEN, "mm"),
        ("mask_c1", "Coating above substrate C1 (0 = none)", 0.0, LEN, "mm"),
        ("mask_c2", "Coating above trace C2 (0 = flat slab)", 0.0, LEN, "mm"),
        ("mask_er", "Coating dielectric CEr", DEFAULT_MASK_ER, 1.0, ""),
        ("mask_tand", "Coating loss tangent", DEFAULT_MASK_TAND, 1.0, ""),
        ("wsub_factor", "Model half-width factor", 14.0, 1.0, ""),
        ("mesh_density", "Mesh density", 20, 1.0, ""),
    ],
    "Coplanar Waveguide (CPW)": [
        ("w_t", "Signal width, top W2", 0.30, LEN, "mm"),
        ("w_b", "Signal width, bottom W1", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("s", "Signal-to-ground gap D1", 0.20, LEN, "mm"),
        ("g_w", "Ground finger width G1", 0.50, LEN, "mm"),
        ("h", "Substrate height H1", 0.254, LEN, "mm"),
        ("t", "Metal thickness T1", 0.035, LEN, "mm"),
        ("mask_c1", "Coating above substrate C1 (0 = none)", 0.0, LEN, "mm"),
        ("mask_c2", "Coating above trace C2 (0 = flat slab)", 0.0, LEN, "mm"),
        ("mask_er", "Coating dielectric CEr", DEFAULT_MASK_ER, 1.0, ""),
        ("mask_tand", "Coating loss tangent", DEFAULT_MASK_TAND, 1.0, ""),
        ("wsub_factor", "Extra substrate width factor", 8.0, 1.0, ""),
        ("mesh_density", "Mesh density", 20, 1.0, ""),
    ],
    "Grounded Coplanar Waveguide (CPWG)": None,     # same fields as CPW -- filled in below
    "Coupled CPW": [
        ("w_t", "Signal width, top W2 (each)", 0.30, LEN, "mm"),
        ("w_b", "Signal width, bottom W1 (each)", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("s", "Signal-to-ground gap D1 (outer edges)", 0.20, LEN, "mm"),
        ("gc", "Signal-to-signal gap S1", 0.20, LEN, "mm"),
        ("g_w", "Ground finger width G1", 0.50, LEN, "mm"),
        ("h", "Substrate height H1", 0.254, LEN, "mm"),
        ("t", "Metal thickness T1", 0.035, LEN, "mm"),
        ("mask_c1", "Coating above substrate C1 (0 = none)", 0.0, LEN, "mm"),
        ("mask_c2", "Coating above trace C2 (0 = flat slab)", 0.0, LEN, "mm"),
        ("mask_er", "Coating dielectric CEr", DEFAULT_MASK_ER, 1.0, ""),
        ("mask_tand", "Coating loss tangent", DEFAULT_MASK_TAND, 1.0, ""),
        ("wsub_factor", "Extra substrate width factor", 8.0, 1.0, ""),
        ("mesh_density", "Mesh density", 18, 1.0, ""),
    ],
    "Coupled CPWG": None,                    # same fields as Coupled CPW
    "Stripline": [
        ("w_t", "Trace width, top W2", 0.30, LEN, "mm"),
        ("w_b", "Trace width, bottom W1", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("b", "Ground-to-ground spacing B", 0.60, LEN, "mm"),
        ("t", "Trace thickness T1", 0.035, LEN, "mm"),
        ("h1", "Lower dielectric thickness H1 (0 = centered)", 0.0, LEN, "mm"),
        ("er2", "Upper dielectric Er2 (0 = same as Er1)", 0.0, 1.0, ""),
        ("tand2", "Upper dielectric loss tangent (if Er2 > 0)", 0.02, 1.0, ""),
        ("trace_in_lower", "Trace embedded in lower dielectric", 0, None, "bool"),
        ("wsub_factor", "Model half-width factor", 14.0, 1.0, ""),
        ("mesh_density", "Mesh density", 20, 1.0, ""),
    ],
    "Coupled Stripline": [
        ("w_t", "Trace width, top W2 (each)", 0.30, LEN, "mm"),
        ("w_b", "Trace width, bottom W1 (each)", 0.30, LEN, "mm"),
        ("etchback", "Etchback x/2, top (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, bottom (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("s", "Edge-to-edge gap S1", 0.20, LEN, "mm"),
        ("b", "Ground-to-ground spacing B", 0.60, LEN, "mm"),
        ("t", "Trace thickness T1", 0.035, LEN, "mm"),
        ("h1", "Lower dielectric thickness H1 (0 = centered)", 0.0, LEN, "mm"),
        ("er2", "Upper dielectric Er2 (0 = same as Er1)", 0.0, 1.0, ""),
        ("tand2", "Upper dielectric loss tangent (if Er2 > 0)", 0.02, 1.0, ""),
        ("trace_in_lower", "Trace embedded in lower dielectric", 0, None, "bool"),
        ("wsub_factor", "Model half-width factor", 14.0, 1.0, ""),
        ("mesh_density", "Mesh density", 18, 1.0, ""),
    ],
    "Broadside Coupled Stripline": [
        ("w_t", "Trace width, outer face W2 (each)", 0.10, LEN, "mm"),
        ("w_b", "Trace width, at core W1 (each)", 0.10, LEN, "mm"),
        ("etchback", "Etchback x/2, outer face (if widths equal)", 0.0, LEN, "mm"),
        ("undercut", "Undercut x/2, at core (if widths equal)", 0.0, LEN, "mm"),
        ("etch_factor", "Etch factor T/(x/2), alt. to etchback (0 = off)", 0.0, 1.0, ""),
        ("o", "Lateral offset O1 (0 = traces aligned)", 0.0, LEN, "mm"),
        ("h1", "Core thickness H1 (between the traces)", 0.30, LEN, "mm"),
        ("h2", "Prepreg thickness H2 (each side, core to ground)", 0.20, LEN, "mm"),
        ("t", "Trace thickness T1", 0.035, LEN, "mm"),
        ("er2", "Prepreg Er2 (0 = same as Er1)", 0.0, 1.0, ""),
        ("tand2", "Prepreg loss tangent (if Er2 > 0)", 0.02, 1.0, ""),
        ("wsub_factor", "Model half-width factor", 14.0, 1.0, ""),
        ("mesh_density", "Mesh density", 18, 1.0, ""),
    ],
    "Coaxial": [
        ("a", "Inner conductor radius R1", 0.50, LEN, "mm"),
        ("b", "Shield inner radius R2", 2.00, LEN, "mm"),
        ("mesh_density", "Mesh density (elements/circle)", 90, 1.0, ""),
    ],
    "Parallel Wires": [
        ("a", "Wire radius R1", 0.50, LEN, "mm"),
        ("d", "Center-to-center spacing D1", 6.00, LEN, "mm"),
        ("ins_t", "Insulation thickness Ti (0 = bare wire)", 0.0, LEN, "mm"),
        ("ins_er", "Insulation Er2", 2.1, 1.0, ""),
        ("ins_tand", "Insulation loss tangent", 0.0004, 1.0, ""),
        ("mesh_density", "Mesh density (elements/circle)", 80, 1.0, ""),
    ],
    # flat twin-lead: the wire pair plus a dielectric web joining the
    # jackets (its width follows D1); polyethylene defaults, ~300 ohm
    "Twin-Lead": [
        ("a", "Wire radius R1", 0.40, LEN, "mm"),
        ("d", "Center-to-center spacing D1", 6.60, LEN, "mm"),
        ("ins_t", "Insulation thickness Ti (0 = bare wire)", 0.40, LEN, "mm"),
        ("ins_er", "Insulation Er2", 2.26, 1.0, ""),
        ("ins_tand", "Insulation loss tangent", 0.0002, 1.0, ""),
        ("foam_t", "Foam layer thickness Tf (inside Ti; 0 = none)", 0.0, LEN, "mm"),
        ("foam_er", "Foam Er4", 1.5, 1.0, ""),
        ("foam_tand", "Foam loss tangent", 0.0001, 1.0, ""),
        ("web_t", "Web thickness Tw (0 = no web)", 0.60, LEN, "mm"),
        ("web_er", "Web Er3", 2.26, 1.0, ""),
        ("web_tand", "Web loss tangent", 0.0002, 1.0, ""),
        ("mesh_density", "Mesh density (elements/circle)", 80, 1.0, ""),
    ],
}

GEOM_PARAMS["Grounded Coplanar Waveguide (CPWG)"] = GEOM_PARAMS["Coplanar Waveguide (CPW)"]
GEOM_PARAMS["Coupled CPWG"] = GEOM_PARAMS["Coupled CPW"]

# Presets that are the same cross-section as another preset plus a full
# backside ground plane under the substrate (grounded CPW).
# the conductor-loss model, as stated in the results report
CONDUCTOR_LOSS_NOTE = [
    "Note: R and L_int come from the surface current of the BEM field solve (skin-effect",
    "limit: current crowding at edges, proximity effect and the ground return included;",
    "corner singularities corrected), times the roughness factor if one is chosen, blended",
    "with the DC resistance as Z_int = sqrtm(R_dc^2 + 2j R_hf^2) (R = Re, L_int = Im/omega).",
    "Exact at DC and in the skin-effect limit; approximate where the skin depth is",
    "comparable to the conductor thickness.",
]

# left-column summary text: dark for contrast (the Z0 / eps_eff / vp lines in
# bold black, greyed out when the inputs change after a Solve)
SUMMARY_FG = "#000000"
STATUS_FG = "#202020"
NOTE_FG = "#303030"

BACKSIDE_GROUND_PRESETS = {"Grounded Coplanar Waveguide (CPWG)", "Coupled CPWG"}

HAS_DIELECTRIC_LOSS = {
    "Microstrip": True, "Coupled Microstrip": True, "Coplanar Waveguide (CPW)": True,
    "Coupled CPW": True, "Grounded Coplanar Waveguide (CPWG)": True, "Coupled CPWG": True, "Stripline": True, "Coupled Stripline": True,
    "Broadside Coupled Stripline": True, "Twin-Lead": True,
    "Coaxial": True, "Parallel Wires": True,
}


def trace_width_kwargs(vals):
    """Translate the GUI's trace-shape fields into geometries.py arguments.

    Returns (w, kwargs, note):
      - top and bottom widths equal (W): w = W and the etchback / undercut /
        etch factor fields take effect (top = W - 2*etchback, or W - 2*T/EF;
        bottom = W - 2*undercut);
      - widths differ: they are used exactly as entered (w = bottom width,
        explicit top width) and etchback / undercut / etch factor are
        ignored -- `note` then says so (None otherwise)."""
    wt, wb = vals["w_t"], vals["w_b"]
    if wt <= 0 or wb <= 0:
        raise ValueError("Trace top and bottom widths must both be > 0")
    if abs(wt - wb) <= 1e-9 * max(wt, wb):
        return wb, dict(etch_factor=vals["etch_factor"], etchback=vals["etchback"],
                        undercut=vals["undercut"]), None
    note = None
    if vals["etchback"] or vals["undercut"] or vals["etch_factor"]:
        note = ("Top and bottom widths differ, so they are used as entered; "
                "etchback / undercut / etch factor are ignored.")
    return wb, dict(w_top=wt), note


def build_geometry(preset, vals, er, tand, sigma, roughness=None):
    """Build the Geometry for a GUI preset from its field values (SI units).
    For the presets with trace-shape fields, any note from
    trace_width_kwargs() is attached as geo.trace_width_note. roughness (a
    bem_core.Roughness) is attached as geo.roughness, which compute_rlgc /
    compute_rlgc_vs_freq apply to the conductor loss."""
    if "w_t" not in vals:
        geo = _build_geometry(preset, vals, er, tand, sigma, None, {})
    else:
        w, tw, note = trace_width_kwargs(vals)
        geo = _build_geometry(preset, vals, er, tand, sigma, w, tw)
        geo.trace_width_note = note
    # what it was built from -- used by the dimension annotations
    geo.preset, geo.build_vals, geo.build_er = preset, dict(vals), er
    if roughness is not None and roughness.active and any(k in vals for k in ROUGH_PARAM_FIELDS):
        # a sweep / Monte Carlo value for a roughness parameter rides in vals
        roughness = Roughness(roughness.model, **{
            f: vals.get(k, getattr(roughness, f)) for k, f in ROUGH_PARAM_FIELDS.items()})
    geo.roughness = roughness
    return geo


# roughness parameters as sweep / Monte Carlo inputs: vals key -> Roughness
# field (SI), and the catalog entries for each model
ROUGH_PARAM_FIELDS = {"rough_rq": "rq", "rough_r": "nodule_r", "rough_sr": "surface_ratio"}
ROUGH_PARAM_SPECS = {
    "rough_rq": dict(key="rough_rq", label="Roughness Rq", unit="um", to_si=1e-6,
                     kind="rough", log=False),
    "rough_r": dict(key="rough_r", label="Roughness nodule radius r (Huray)", unit="um",
                    to_si=1e-6, kind="rough", log=False),
    "rough_sr": dict(key="rough_sr", label="Roughness surface ratio SR (Huray)", unit="",
                     to_si=1.0, kind="rough", log=False),
}
ROUGH_MODEL_KEYS = {"Hammerstad": ("rough_rq",), "Groisse": ("rough_rq",),
                    "Huray": ("rough_r", "rough_sr")}


def _build_geometry(preset, vals, er, tand, sigma, w, tw):
    if preset == "Microstrip":
        return G.build_microstrip(w, vals["h"], vals["t"], er, tand, sigma=sigma,
                                   wsub_factor=vals["wsub_factor"], mesh_density=int(vals["mesh_density"]),
                                   **tw,
                                   mask_c1=vals["mask_c1"], mask_c2=vals["mask_c2"],
                                   mask_er=vals["mask_er"],
                                   mask_tand=vals["mask_tand"])
    if preset == "Coupled Microstrip":
        return G.build_coupled_microstrip(w, vals["s"], vals["h"], vals["t"], er, tand,
                                           sigma=sigma, wsub_factor=vals["wsub_factor"],
                                           mesh_density=int(vals["mesh_density"]),
                                           **tw,
                                           mask_c1=vals["mask_c1"], mask_c2=vals["mask_c2"],
                                   mask_er=vals["mask_er"],
                                           mask_tand=vals["mask_tand"])
    if preset in ("Coplanar Waveguide (CPW)", "Grounded Coplanar Waveguide (CPWG)"):
        return G.build_cpw(w, vals["s"], vals["g_w"], vals["h"], vals["t"], er, tand,
                            sigma=sigma, backside_ground=preset in BACKSIDE_GROUND_PRESETS,
                            wsub_factor=vals["wsub_factor"], mesh_density=int(vals["mesh_density"]),
                            **tw,
                            mask_c1=vals["mask_c1"], mask_c2=vals["mask_c2"],
                                   mask_er=vals["mask_er"],
                            mask_tand=vals["mask_tand"])
    if preset in ("Coupled CPW", "Coupled CPWG"):
        return G.build_coupled_cpw(w, vals["s"], vals["gc"], vals["g_w"], vals["h"], vals["t"],
                                    er, tand, sigma=sigma,
                                    backside_ground=preset in BACKSIDE_GROUND_PRESETS,
                                    wsub_factor=vals["wsub_factor"], mesh_density=int(vals["mesh_density"]),
                                    **tw,
                                    mask_c1=vals["mask_c1"], mask_c2=vals["mask_c2"],
                                   mask_er=vals["mask_er"],
                                    mask_tand=vals["mask_tand"])
    if preset == "Stripline":
        return G.build_stripline(w, vals["b"], vals["t"], er, tand, sigma=sigma,
                                  wsub_factor=vals["wsub_factor"], mesh_density=int(vals["mesh_density"]),
                                  **tw,
                                  h1=vals["h1"], er2=vals["er2"], tand2=vals["tand2"],
                                  trace_in="lower" if vals["trace_in_lower"] else "upper",)
    if preset == "Coupled Stripline":
        return G.build_coupled_stripline(w, vals["s"], vals["b"], vals["t"], er, tand,
                                          sigma=sigma, wsub_factor=vals["wsub_factor"],
                                          mesh_density=int(vals["mesh_density"]),
                                          **tw,
                                          h1=vals["h1"], er2=vals["er2"], tand2=vals["tand2"],
                                          trace_in="lower" if vals["trace_in_lower"] else "upper",)
    if preset == "Broadside Coupled Stripline":
        return G.build_broadside_stripline(w, vals["o"], vals["h1"], vals["h2"], vals["t"], er, tand,
                                           sigma=sigma, wsub_factor=vals["wsub_factor"],
                                           mesh_density=int(vals["mesh_density"]), **tw,
                                           er2=vals["er2"], tand2=vals["tand2"])
    if preset == "Coaxial":
        return G.build_coax(vals["a"], vals["b"], er, tand, sigma=sigma,
                             mesh_density=int(vals["mesh_density"]))
    if preset == "Parallel Wires":
        return G.build_parallel_wires(vals["a"], vals["d"], er_bg=er, tand_bg=tand, sigma=sigma,
                                       mesh_density=int(vals["mesh_density"]),
                                       ins_t=vals["ins_t"], ins_er=vals["ins_er"],
                                       ins_tand=vals["ins_tand"])
    if preset == "Twin-Lead":
        return G.build_parallel_wires(vals["a"], vals["d"], er_bg=er, tand_bg=tand, sigma=sigma,
                                       mesh_density=int(vals["mesh_density"]),
                                       ins_t=vals["ins_t"], ins_er=vals["ins_er"],
                                       ins_tand=vals["ins_tand"], web_t=vals["web_t"],
                                       web_er=vals["web_er"], web_tand=vals["web_tand"],
                                       foam_t=vals["foam_t"], foam_er=vals["foam_er"],
                                       foam_tand=vals["foam_tand"])
    raise ValueError(preset)


# ----------------------------------------------------------------------
# Geometry plotting
# ----------------------------------------------------------------------

# --- Dimension annotations (Polar SI8000-style) ------------------------
# The symbols are the ones shown at the end of the matching field labels in
# GEOM_PARAMS (W1, W2, T1, H1, S1, D1, G1, B, R1, R2, C1, C2) and on the
# material panel (Er1); smoke_test_gui.py checks the two agree.
#
# cross_section_annotations(geo) describes WHAT to annotate as plain data,
# from the geometry actually built (so the values are the model's real
# dimensions, e.g. the top width after etchback); draw_annotations() lays
# it out for the current view: offsets from the structure are in points,
# so the drawing looks the same at any zoom and in saved images.
ANNOT_COLOR = "#1b1b1b"
ANNOT_ROW_PT = 18.0          # spacing of horizontal dimension rows
ANNOT_COL_GAP_PT = 16.0      # structure -> first vertical dimension column
ANNOT_SMALL_PT = 18.0        # spans shorter than this get outside arrows
ANNOT_ARROW_PT = 10.0        # length of those outside arrows


def _corners(cond):
    """(x_bottom_left, x_bottom_right, y_bottom, x_top_left, x_top_right,
    y_top) of a trace / finger polygon (rectangle or trapezoid)."""
    P = np.asarray(cond.polygon, dtype=float)
    yb, yt = P[:, 1].min(), P[:, 1].max()
    tol = 1e-6 * max(yt - yb, 1e-12)
    bot = P[np.abs(P[:, 1] - yb) <= tol, 0]
    top = P[np.abs(P[:, 1] - yt) <= tol, 0]
    return bot.min(), bot.max(), yb, top.min(), top.max(), yt


def cross_section_annotations(geo):
    """List of annotation specs (dicts) for a geometry made by
    build_geometry(). Kinds:
      "h": horizontal dimension x1..x2, drawn `row` rows above (side=+1)
           or below (side=-1) the y `base`; extension lines start at the
           feature heights ref1 / ref2 (None = no extension line);
      "v": vertical dimension y1..y2, drawn in column `col` (1, 2, ...) to
           the right (side=+1) or left (side=-1) of the x `base` (col 0 =
           at `base` itself); ref1 / ref2 = feature x for extension lines;
      "r": radius arrow from (cx, cy), length r, at angle (degrees);
      "t": a material label at (x, y); x None = near the view's left edge.
    Every spec has `sym` (W1, H1, Er1 ...), `key` (the GUI field it shows:
    a GEOM_PARAMS key, or "er" for the material panel) and `value` (SI
    length as built, or the permittivity)."""
    preset = getattr(geo, "preset", None)
    vals = getattr(geo, "build_vals", None)
    if preset is None or vals is None:
        return []
    er = getattr(geo, "build_er", None)
    out = []

    def h(x1, x2, ref1, ref2, base, side, row, sym, key):
        out.append(dict(kind="h", x1=x1, x2=x2, ref1=ref1, ref2=ref2, base=base, side=side,
                        row=row, sym=sym, key=key, value=abs(x2 - x1)))

    def v(y1, y2, ref1, ref2, base, side, col, sym, key):
        out.append(dict(kind="v", y1=y1, y2=y2, ref1=ref1, ref2=ref2, base=base, side=side,
                        col=col, sym=sym, key=key, value=abs(y2 - y1)))

    def text(x, y, sym, key, value, small=False):
        out.append(dict(kind="t", x=x, y=y, sym=sym, key=key, value=value, small=small))

    def radius(cx, cy, r, angle, sym, key, label_at):
        out.append(dict(kind="r", cx=cx, cy=cy, r=r, angle=angle, sym=sym, key=key, value=r,
                        label_at=label_at))

    if preset == "Coaxial":
        a, b = vals["a"], vals["b"]
        radius(0.0, 0.0, a, 135.0, "R1", "a", "tip")       # label just outside the inner
        radius(0.0, 0.0, b, 35.0, "R2", "b", "mid")        # label in the dielectric
        text(0.0, -0.5 * (a + b), "Er1", "er", er)
        return out
    if preset in ("Parallel Wires", "Twin-Lead"):
        a, d = vals["a"], vals["d"]
        ti = vals.get("ins_t", 0.0)
        jacket = getattr(geo, "insulation_info", {}).get("insulated", False)
        web = getattr(geo, "web_info", {})
        b = a + ti if jacket else a
        radius(0.5 * d, 0.0, a, 45.0, "R1", "a", "tip")
        h(-0.5 * d, 0.5 * d, 0.0, 0.0, b, +1, 1, "D1", "d")
        foam = getattr(geo, "foam_info", {})
        tf = vals.get("foam_t", 0.0) if foam.get("foamed") else 0.0
        if jacket:
            # jacket thickness across the right wire's right-hand side, below
            # it (the foam core's thickness a row further down); the jacket's
            # Er on the left wire's skin, the foam's Er below that wire
            h(0.5 * d + a, 0.5 * d + b, 0.0, 0.0, -b, -1, 1, "Ti", "ins_t")
            text(-0.5 * d, a + tf + 0.5 * (ti - tf), "Er2", "ins_er", vals["ins_er"])
            if tf > 0:
                h(0.5 * d + a, 0.5 * d + a + tf, 0.0, 0.0, -b, -1, 2, "Tf", "foam_t")
                text(-0.5 * d, -(a + 0.5 * tf), "Er4", "foam_er", vals["foam_er"])
        if web.get("webbed"):
            hw = 0.5 * vals["web_t"]
            # web thickness: a vertical dimension a quarter of the way along
            # the web, its label to the right; Er3 at the web's center
            v(-hw, hw, None, None, 0.5 * (0.0 + web["x_right"]), +1, 0, "Tw", "web_t")
            text(0.0, 0.0, "Er3", "web_er", vals["web_er"])
            text(None, 0.0, "Er1", "er", er)          # the medium: by the left edge
        else:
            text(0.0, 0.0, "Er1", "er", er)
        return out

    all_pts = np.vstack([np.asarray(c.polygon, float) for c in geo.conductors] +
                        [np.asarray(p, float) for _, p in geo.plot_region_fill])
    y_top, y_bot = all_pts[:, 1].max(), all_pts[:, 1].min()
    sigs = sorted((c for c in geo.conductors if not c.is_ground),
                  key=lambda c: np.mean(np.asarray(c.polygon)[:, 0]))
    sc = [_corners(c) for c in sigs]
    r_ = sc[-1]                                     # dimension the right-hand trace

    def corner_x_at(c, y):
        """left-most x of corner c at height y (None if c has no edge there)"""
        tol = 1e-6 * max(c[5] - c[2], 1e-12)
        if abs(c[2] - y) <= tol:
            return c[0]
        if abs(c[5] - y) <= tol:
            return c[3]
        return None

    if preset == "Broadside Coupled Stripline":
        # trace 1 stands on the core's top face, trace 2 hangs from its
        # bottom face: each trace's base (W1) is against the core
        c1 = _corners(next(c for c in geo.conductors if c.name == "signal_1"))
        c2 = _corners(next(c for c in geo.conductors if c.name == "signal_2"))
        h1_, h2_ = vals["h1"], vals["h2"]
        ya, B = h2_ + h1_, h1_ + 2 * h2_
        h(c1[3], c1[4], c1[5], c1[5], y_top, +1, 1, "W2", "w_t")      # trace 1 outer face
        h(c1[0], c1[1], c1[2], c1[2], y_bot, -1, 1, "W1", "w_b")      # trace 1 base
        if abs(vals.get("o", 0.0)) > 0:                               # base right corners
            h(c1[1], c2[4], c1[2], c2[5], y_top, +1, 2, "O1", "o")
        left = min(c1[0], c1[3], c2[0], c2[3])
        right = max(c1[1], c1[4], c2[1], c2[4])
        v(ya, B, c1[0], None, left, -1, 1, "H2", "h2")
        v(h2_, ya, c2[3], c1[0], left, -1, 1, "H1", "h1")
        v(0.0, h2_, None, c2[3], left, -1, 1, "H2", "h2")
        v(c2[2], c2[5], c2[1], c2[4], right, +1, 1, "T1", "t")
        if geo.stack_info.get("dual"):
            text(None, 0.5 * (ya + B), "Er2", "er2", vals["er2"])
            text(None, 0.5 * (h2_ + ya), "Er1", "er", er)
            text(None, 0.5 * h2_, "Er2", "er2", vals["er2"])
        else:
            text(None, 0.5 * (h2_ + ya), "Er1", "er", er)
        return out

    # a C2 dimension (on top of the trace) takes the first row above
    up = 2 if vals.get("mask_c1", 0.0) > 0 and vals.get("mask_c2", 0.0) > 0 else 1
    h(r_[3], r_[4], r_[5], r_[5], y_top, +1, up, "W2", "w_t")
    h(r_[0], r_[1], r_[2], r_[2], y_bot, -1, 1, "W1", "w_b")

    if preset in ("Stripline", "Coupled Stripline"):
        b = vals["b"]
        if len(sc) == 2:
            h(sc[0][1], sc[1][0], sc[0][2], sc[1][2], y_top, +1, up + 1, "S1", "s")
        left = min(sc[0][0], sc[0][3])
        right = max(r_[1], r_[4])
        v(0.0, b, None, None, left, -1, 2, "B", "b")
        fills = {geo.regions[i].name: np.asarray(p, float) for i, p in geo.plot_region_fill}
        two_layer = "dielectric_lower" in fills and "dielectric_upper" in fills
        y_if = None
        if vals.get("h1", 0.0) > 0:
            y_if = vals["h1"]
        elif two_layer:
            y_if = fills["dielectric_lower"][:, 1].max()
        if y_if is not None:
            v(0.0, y_if, None, corner_x_at(sc[0], y_if), left, -1, 1, "H1", "h1")
        v(r_[2], r_[5], r_[1], r_[4], right, +1, 1, "T1", "t")
        if two_layer:
            text(None, 0.5 * y_if, "Er1", "er", er)
            text(None, 0.5 * (y_if + b), "Er2", "er2", vals["er2"])
        else:
            text(None, 0.25 * b, "Er1", "er", er)
        return out

    # microstrip / CPW family: traces (and fingers) sit on the substrate at y = H1
    hsub = vals["h"]
    top_layer = sorted((c for c in geo.conductors
                        if abs(np.asarray(c.polygon)[:, 1].min() - hsub) <= 1e-6 * hsub),
                       key=lambda c: np.mean(np.asarray(c.polygon)[:, 0]))
    lc, rc = _corners(top_layer[0]), _corners(top_layer[-1])
    left, right = min(lc[0], lc[3]), max(rc[1], rc[4])
    cpw = "CPW" in preset
    if len(sc) == 2:
        h(sc[0][1], sc[1][0], sc[0][2], sc[1][2], y_top, +1, up + 1, "S1", "gc" if cpw else "s")
    if cpw:
        grounds = [c for c in top_layer if c.is_ground]
        gl = _corners(grounds[0])
        gr = _corners(grounds[-1])
        h(r_[1], gr[0], r_[2], gr[2], y_top, +1, up + 1, "D1", "s")
        h(gl[0], gl[1], gl[2], gl[2], y_bot, -1, 1, "G1", "g_w")
    v(0.0, hsub, None, lc[0], left, -1, 1, "H1", "h")
    v(rc[2], rc[5], rc[1], rc[4], right, +1, 1, "T1", "t")
    text(None, 0.5 * hsub, "Er1", "er", er)
    c1, c2 = vals.get("mask_c1", 0.0), vals.get("mask_c2", 0.0)
    if c1 > 0:
        v(hsub, hsub + c1, None, None, left, -1, 1, "C1", "mask_c1")
        if c2 > 0:
            v(r_[5], r_[5] + c2, None, None, 0.5 * (r_[3] + r_[4]), +1, 0, "C2", "mask_c2")
        text(None, hsub + 0.5 * c1, "CEr", "mask_er", vals["mask_er"], small=True)
    return out


def draw_annotations(ax, specs, length_unit="mm", show_values=False):
    """Draw annotation specs (cross_section_annotations) on ax for its
    current view and size; returns the artists added (all clipped to the
    axes, none of them affect the data limits)."""
    if not specs:
        return []
    fig = ax.figure
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    bbox = ax.get_window_extent()
    ppt = fig.dpi / 72.0
    kx = (x1 - x0) / max(bbox.width, 1.0) * ppt      # data units per point
    ky = (y1 - y0) / max(bbox.height, 1.0) * ppt
    unit_scale = UNIT_SCALES.get(length_unit, MM)
    arts = []
    renderer = fig.canvas.get_renderer()

    def label(s):
        if not show_values:
            return s["sym"]
        if s["kind"] == "t":
            return f"{s['sym']} = {s['value']:g}"
        return f"{s['sym']} = {s['value'] / unit_scale:.4g} {length_unit}"

    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8)

    def add_text(x, y, s, **kw):
        kw.setdefault("fontsize", 9)
        t = ax.text(x, y, s, color=ANNOT_COLOR, zorder=8, clip_on=True, bbox=box, **kw)
        arts.append(t)
        return t

    def add_line(xs, ys, dashed=False):
        ln = Line2D(xs, ys, color=ANNOT_COLOR, lw=0.6 if dashed else 0.8,
                    ls=(0, (3, 2)) if dashed else "-", zorder=7)
        ax.add_artist(ln)
        arts.append(ln)

    def add_arrow(p, q, style):
        a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=0.8,
                            color=ANNOT_COLOR, shrinkA=0, shrinkB=0, zorder=7)
        ax.add_artist(a)
        arts.append(a)

    def dim_line(p, q, k_along, horizontal):
        """double arrow p-q; arrows outside (pointing in) when too short"""
        span_pt = abs((q[0] - p[0]) if horizontal else (q[1] - p[1])) / k_along
        if span_pt >= ANNOT_SMALL_PT:
            add_arrow(p, q, "<|-|>")
            return
        add_line([p[0], q[0]], [p[1], q[1]])
        sgn = 1.0 if ((q[0] - p[0]) if horizontal else (q[1] - p[1])) >= 0 else -1.0
        d = ANNOT_ARROW_PT * k_along * sgn
        if horizontal:
            add_arrow((p[0] - d, p[1]), p, "-|>")
            add_arrow((q[0] + d, q[1]), q, "-|>")
        else:
            add_arrow((p[0], p[1] - d), p, "-|>")
            add_arrow((q[0], q[1] + d), q, "-|>")

    # horizontal dimensions: rows above / below the structure. A dimension
    # whose line or label would overlap one already in its row (narrow
    # neighbouring features, long "= value" labels) moves out a row.
    taken = {}                                           # (side, row) -> [(x_lo, x_hi)]
    for s in sorted((s for s in specs if s["kind"] == "h"), key=lambda s: s["row"]):
        xm = 0.5 * (s["x1"] + s["x2"])
        t = add_text(xm, s["base"], label(s), ha="center",
                     va="bottom" if s["side"] > 0 else "top")
        half_w = 0.5 * t.get_window_extent(renderer).width / ppt * kx
        lo, hi = min(s["x1"], s["x2"]), max(s["x1"], s["x2"])
        if (hi - lo) / kx < ANNOT_SMALL_PT:              # outside arrows
            lo, hi = lo - ANNOT_ARROW_PT * kx, hi + ANNOT_ARROW_PT * kx
        span = (min(lo, xm - half_w) - 4 * kx, max(hi, xm + half_w) + 4 * kx)
        row = s["row"]
        while any(span[0] < b and a < span[1] for a, b in taken.get((s["side"], row), [])):
            row += 1
        taken.setdefault((s["side"], row), []).append(span)
        s["drawn_row"] = row
        y = s["base"] + s["side"] * row * ANNOT_ROW_PT * ky
        t.set_y(y + s["side"] * 2 * ky)
        for x, ref in ((s["x1"], s["ref1"]), (s["x2"], s["ref2"])):
            if ref is not None:
                add_line([x, x], [ref, y + s["side"] * 3 * ky], dashed=True)
        dim_line((s["x1"], y), (s["x2"], y), kx, True)

    # vertical dimensions: columns beside the structure, labels on the
    # outer side; each column starts beyond the previous column's labels
    # (a dimension whose label would overlap another in its column, e.g. a
    # thin layer seen from far away, moves out to the next column)
    vs = [s for s in specs if s["kind"] == "v"]
    for side in (+1, -1):
        pending = sorted((dict(s) for s in vs if s["side"] == side and s["col"] > 0),
                         key=lambda s: s["col"])
        offset = ANNOT_COL_GAP_PT
        while pending:
            col = pending[0]["col"]
            group = [s for s in pending if s["col"] == col]
            pending = [s for s in pending if s["col"] != col]
            widest, used = 0.0, []
            for s in group:
                x = s["base"] + side * offset * kx
                t = add_text(x + side * 4 * kx, 0.5 * (s["y1"] + s["y2"]), label(s),
                             ha="left" if side > 0 else "right", va="center")
                ext = t.get_window_extent(renderer)
                if any(ext.y0 < b + 2 and a < ext.y1 + 2 for a, b in used):
                    t.remove()
                    arts.remove(t)
                    s["col"] = col + 1
                    pending.insert(0, s)
                    continue
                used.append((ext.y0, ext.y1))
                widest = max(widest, ext.width / ppt)
                for y, ref in ((s["y1"], s["ref1"]), (s["y2"], s["ref2"])):
                    if ref is not None:
                        add_line([ref, x + side * 3 * kx], [y, y], dashed=True)
                dim_line((x, s["y1"]), (x, s["y2"]), ky, False)
            offset += 4 + widest + 10
            pending.sort(key=lambda s: s["col"])
    for s in (s for s in vs if s["col"] == 0):
        dim_line((s["base"], s["y1"]), (s["base"], s["y2"]), ky, False)
        add_text(s["base"] + s["side"] * 5 * kx, s["y2"] + 0.5 * ANNOT_ARROW_PT * ky, label(s),
                 ha="left" if s["side"] > 0 else "right", va="bottom")

    for s in (s for s in specs if s["kind"] == "r"):
        th = np.radians(s["angle"])
        u = np.array([np.cos(th), np.sin(th)])
        c = np.array([s["cx"], s["cy"]])
        tip = c + s["r"] * u
        add_arrow(tuple(c), tuple(tip), "-|>")
        if s.get("label_at") == "tip":                   # just beyond the arrow's tip
            add_text(tip[0] + u[0] * 4 * kx, tip[1] + u[1] * 4 * ky, label(s),
                     ha="left" if u[0] >= 0 else "right", va="bottom" if u[1] >= 0 else "top")
        else:                                            # beside the arrow's middle
            mid = c + 0.55 * s["r"] * u
            perp = np.array([-u[1], u[0]])
            add_text(mid[0] + perp[0] * 9 * kx, mid[1] + perp[1] * 9 * ky, label(s),
                     ha="center", va="center")

    # material labels near the left edge, bottom up; one that would overlap
    # another label (a thin layer seen from far away, a long "= value"
    # label reaching over) is lifted clear and tied to its layer with a
    # short leader line
    placed = [t.get_window_extent(renderer) for t in arts if isinstance(t, Text)]
    xl = x0 + 0.02 * (x1 - x0)

    def hits(e):
        return [b for b in placed if min(e.x1, b.x1) - max(e.x0, b.x0) > -2 and
                min(e.y1, b.y1) - max(e.y0, b.y0) > -2]

    for s in sorted((s for s in specs if s["kind"] == "t"), key=lambda s: s["y"]):
        if s["x"] is not None:
            t = add_text(s["x"], s["y"], label(s), ha="center", va="center")
            placed.append(t.get_window_extent(renderer))
            continue
        t = add_text(xl, s["y"], label(s), ha="left", va="center",
                     fontsize=8 if s["small"] else 9)
        ext = t.get_window_extent(renderer)
        lift_pt, x_off = 0.0, 0.0
        for _ in range(10):
            over = hits(ext)
            if not over:
                break
            x_off = 14.0
            lift_pt += (max(b.y1 for b in over) + 3 - ext.y0) / ppt
            t.set_position((xl + x_off * kx, s["y"] + lift_pt * ky))
            ext = t.get_window_extent(renderer)
        if lift_pt:
            add_line([xl + 4 * kx, xl + x_off * kx], [s["y"], s["y"] + lift_pt * ky])
        placed.append(ext)
    return arts


# filled colour map choices (Field options row) and its grid resolution
COLOUR_MAPS = ["Off", "Potential (V)", "|E| (V/m)"]
COLOUR_MAP_PIXELS = 180

# equipotentials / H lines: number of lines drawn around each conductor,
# evenly spaced between it and the 0 reference (ground, or the mid-plane of
# a +/- driven pair) -- user setting "Lines" under the plot. 9 lines = 10%
# steps.
DEFAULT_FIELD_LINES = 9
MIN_FIELD_LINES = 1
MAX_FIELD_LINES = 40

REGION_COLORS = ["#dcd6c8", "#cfe3f7", "#f5d6c6", "#d9f0d3", "#e8d9f0"]
CONDUCTOR_COLOR = "#b5651d"
GROUND_COLOR = "#555555"


LICENSE_NOTICE = """\
Copyright (C) 2026  Raymond E. Anderson

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>."""


def about_text():
    """Text of the Help > About box: program identity, author, and the GPL
    notice (as interactive GPL programs should display)."""
    return (f"{APP_NAME}\nVersion {APP_VERSION}  ({APP_DATE})\n\n"
            f"Developed by {APP_AUTHOR} with assistance from Claude.ai\n{APP_CONTACT}\n\n"
            f"{LICENSE_NOTICE}\n")


def find_license_file():
    """Path of the GPL text (LICENSE) shipped next to the program, or None."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("LICENSE", "COPYING", "LICENSE.txt"):
        p = os.path.join(here, name)
        if os.path.isfile(p):
            return p
    return None


class AboutDialog(tk.Toplevel):
    """Help > About: version, author, license notice; "View license" shows
    the full GPL text from the LICENSE file shipped with the program."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title(f"About {APP_NAME}")
        self.resizable(True, True)
        frm = ttk.Frame(self, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=APP_NAME, font=("", 13, "bold")).pack(anchor="w")
        ttk.Label(frm, text=f"Version {APP_VERSION}  ({APP_DATE})").pack(anchor="w", pady=(0, 8))
        self.text = tk.Text(frm, width=74, height=20, wrap="word", font=("", 9))
        self.text.insert("1.0", about_text())
        self.text.config(state="disabled")
        self.text.pack(fill="both", expand=True)
        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(8, 0))
        self.license_path = find_license_file()
        self.license_btn = ttk.Button(btns, text="View full license (GPL v3)",
                                      command=self.show_license,
                                      state="normal" if self.license_path else "disabled")
        self.license_btn.pack(side="left")
        ttk.Button(btns, text="Close", command=self.destroy).pack(side="right")
        self.transient(parent)

    def show_license(self):
        with open(self.license_path, encoding="utf-8") as fh:
            body = fh.read()
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", body)
        self.text.config(state="disabled")
        self.license_btn.config(state="disabled")


class _ViewTrackingToolbar(NavigationToolbar2Tk):
    """Matplotlib toolbar that remembers whether the user has zoomed or
    panned the cross-section (so live redraws while editing can keep their
    view), and forgets it when they press Home (back to the auto-fit)."""

    def __init__(self, canvas, window, pack_toolbar=True):
        super().__init__(canvas, window, pack_toolbar=pack_toolbar)
        self.user_view = False
        canvas.mpl_connect("button_release_event", self._on_release)

    def _on_release(self, event):
        if str(self.mode):          # '' when neither zoom nor pan is active
            self.user_view = True

    def home(self, *args):
        self.user_view = False
        super().home(*args)


class _DisplayUnitLocator(Locator):
    """Tick locator for an axis whose data are in meters but which is
    labeled in another unit (mm or mils): picks "nice" tick positions
    (1, 2, 2.5, 5 x 10^n) in the DISPLAY unit, then converts them back to
    meters. Matplotlib's default locator would choose round values in
    meters, which happen to be round in mm but come out as 3.937, 7.874,
    ... in mils."""

    def __init__(self, m_per_unit):
        self.m_per_unit = m_per_unit
        self._inner = MaxNLocator(nbins="auto", steps=[1, 2, 2.5, 5, 10])

    def set_axis(self, axis):
        super().set_axis(axis)
        self._inner.set_axis(axis)

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin, vmax):
        s = self.m_per_unit
        return np.asarray(self._inner.tick_values(vmin / s, vmax / s)) * s


def plot_geometry(ax, geo, length_unit="mm"):
    ax.clear()
    ax.set_facecolor("#eaf4ff")   # default = open air / background

    # colour by material: regions of the same material (the two prepreg
    # layers of a broadside stripline, the two jackets of an insulated wire
    # pair) share the colour of the first such region
    first_of = {}
    for i, rg in enumerate(geo.regions):
        first_of.setdefault((rg.eps_r, rg.tan_delta), i)
    for region_idx, poly in geo.plot_region_fill:
        rg = geo.regions[region_idx]
        color = REGION_COLORS[first_of[(rg.eps_r, rg.tan_delta)] % len(REGION_COLORS)]
        patch = MplPolygon(poly, closed=True, facecolor=color, edgecolor="#888888",
                            linewidth=0.8, zorder=1)
        ax.add_patch(patch)

    for cond in geo.conductors:
        color = GROUND_COLOR if cond.is_ground else CONDUCTOR_COLOR
        if cond.hole_polygon is not None:
            # ring/shell conductor (e.g. a coax outer shield): draw as an
            # outer-boundary-minus-inner-boundary path so the picture shows
            # a hollow ring rather than a solid filled disk.
            outer = np.asarray(cond.polygon)
            inner = np.asarray(cond.hole_polygon)[::-1]  # opposite winding -> hole
            verts = np.vstack([outer, outer[:1], inner, inner[:1]])
            codes = ([MplPath.MOVETO] + [MplPath.LINETO] * (len(outer) - 1) + [MplPath.CLOSEPOLY] +
                     [MplPath.MOVETO] + [MplPath.LINETO] * (len(inner) - 1) + [MplPath.CLOSEPOLY])
            path = MplPath(verts, codes)
            patch = PathPatch(path, facecolor=color, edgecolor="black", linewidth=0.8, zorder=3)
            # place the label ON the ring (midway between inner & outer
            # radius at the top), not at the centroid (which falls in the
            # hollow center for a ring shape)
            centroid = np.mean(np.vstack([outer, inner]), axis=0)
            outer_r = np.max(np.linalg.norm(outer - centroid, axis=1))
            inner_r = np.min(np.linalg.norm(inner - centroid, axis=1))
            label_pt = centroid + np.array([0.0, 0.5 * (outer_r + inner_r)])
        else:
            patch = MplPolygon(cond.polygon, closed=True, facecolor=color, edgecolor="black",
                                linewidth=0.8, zorder=3)
            label_pt = np.mean(cond.polygon, axis=0)
        ax.add_patch(patch)
        ax.annotate(cond.name, label_pt, color="white", fontsize=7, ha="center", va="center",
                    zorder=4, gid="conductor_name")

    ax.set_aspect("equal", adjustable="datalim")
    # Geometry coordinates are stored in meters (SI) throughout bem_core.py /
    # geometries.py; the axes here are relabeled -- via a tick formatter,
    # not a change to the underlying data -- into whichever unit the
    # "Length units" selector is currently set to, so the drawing reads in
    # the same unit the user entered dimensions in.
    # Tick positions are chosen as round numbers in the display unit (see
    # _DisplayUnitLocator), and labeled without float noise.
    m_per_unit = UNIT_SCALES.get(length_unit, MM)
    disp_scale = 1.0 / m_per_unit                          # meters -> display unit
    axis_formatter = FuncFormatter(lambda val, pos: f"{round(val * disp_scale, 9):g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(_DisplayUnitLocator(m_per_unit))
        axis.set_major_formatter(axis_formatter)
    # mouse-position readout in the toolbar, in the display unit too
    ax.format_coord = lambda x, y: (f"x={x * disp_scale:.5g} {length_unit}, "
                                    f"y={y * disp_scale:.5g} {length_unit}")
    ax.set_xlabel(f"x ({length_unit})")
    ax.set_ylabel(f"y ({length_unit})")
    ax.set_title("Cross-section")

    if geo.plot_focus_bbox is not None:
        xmin, xmax, ymin, ymax = geo.plot_focus_bbox
    else:
        all_pts = np.vstack([c.polygon for c in geo.conductors] +
                             [np.array(p) for _, p in geo.plot_region_fill] +
                             [np.array([[0, 0]])])
        xmin, ymin = all_pts.min(axis=0)
        xmax, ymax = all_pts.max(axis=0)
    dx = max(xmax - xmin, 1e-6) * 0.15
    dy = max(ymax - ymin, 1e-6) * 0.15
    ax.set_xlim(xmin - dx, xmax + dx)
    ax.set_ylim(ymin - dy, ymax + dy)


# ----------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME}  v{APP_VERSION}")
        self.geometry("1280x820")

        self.param_vars = {}
        self.param_label_widgets = {}
        self.length_unit_var = tk.StringVar(value="mm")
        self._active_length_unit = "mm"
        self.er_var = tk.DoubleVar(value=4.4)
        self.tand_var = tk.DoubleVar(value=0.02)
        self.sigma_var = tk.DoubleVar(value=5.8e7)
        self.freq_var = tk.DoubleVar(value=1.0)   # in GHz
        # conductor surface roughness (all conductor surfaces); um / ratio
        self.rough_model_var = tk.StringVar(value=ROUGHNESS_MODELS[0])
        self.rough_rq_var = tk.StringVar(value="1.0")
        self.rough_r_var = tk.StringVar(value="0.5")
        self.rough_sr_var = tk.StringVar(value="2.0")
        self.last_geo = None
        self.last_result = None
        self.last_meta = None

        self._preview_job = None      # pending debounced redraw (Tk after id)
        menubar = tk.Menu(self)
        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="About...", command=self.on_about)
        menubar.add_cascade(label="Help", menu=help_menu)
        self.config(menu=menubar)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_layout()
        # live cross-section: any input that can change the drawing
        # schedules a redraw; any input at all can make solved results stale
        for v in (self.er_var, self.tand_var):
            v.trace_add("write", lambda *a: self._on_input_changed(geometry=True))
        for v in (self.sigma_var, self.freq_var, self.rough_model_var, self.rough_rq_var,
                  self.rough_r_var, self.rough_sr_var):
            v.trace_add("write", lambda *a: self._on_input_changed(geometry=False))
        self._on_preset_change()

    # ------------------------------------------------------------
    def _build_layout(self):
        outer = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(outer, padding=10)
        right = ttk.Frame(outer, padding=10)
        outer.add(left, weight=0)
        outer.add(right, weight=1)

        # ---- LEFT: inputs ----
        row = 0
        ttk.Label(left, text="Geometry preset", font=("", 10, "bold")).grid(row=row, column=0,
                                                                             sticky="w", pady=(0, 2))
        row += 1
        self.preset_var = tk.StringVar(value="Microstrip")
        preset_combo = ttk.Combobox(left, textvariable=self.preset_var, state="readonly",
                                     values=list(GEOM_PARAMS.keys()), width=34)
        preset_combo.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        preset_combo.bind("<<ComboboxSelected>>", lambda e: self._on_preset_change())
        row += 1

        units_frame = ttk.Frame(left)
        units_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        row += 1
        ttk.Label(units_frame, text="Length units").pack(side=tk.LEFT, padx=(0, 6))
        unit_combo = ttk.Combobox(units_frame, textvariable=self.length_unit_var, state="readonly",
                                   values=["mm", "mils"], width=8)
        unit_combo.pack(side=tk.LEFT)
        unit_combo.bind("<<ComboboxSelected>>", self._on_length_unit_change)

        self.geom_frame = ttk.LabelFrame(left, text="Dimensions & mesh", padding=8)
        self.geom_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row += 1

        mat_frame = ttk.LabelFrame(left, text="Dielectric material", padding=8)
        self.mat_frame = mat_frame
        mat_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row += 1
        ttk.Label(mat_frame, text="Preset").grid(row=0, column=0, sticky="w")
        self.dielectric_combo = ttk.Combobox(mat_frame, state="readonly",
                                              values=list(DIELECTRICS.keys()), width=22)
        self.dielectric_combo.set("FR-4 (PCB, ~1 GHz)")
        self.dielectric_combo.grid(row=0, column=1, sticky="ew", pady=2)
        self.dielectric_combo.bind("<<ComboboxSelected>>", self._on_dielectric_preset)
        ttk.Label(mat_frame, text="Er1 (relative permittivity)").grid(row=1, column=0, sticky="w")
        ttk.Entry(mat_frame, textvariable=self.er_var, width=12).grid(row=1, column=1, sticky="w")
        ttk.Label(mat_frame, text="tan(delta) (loss tangent)").grid(row=2, column=0, sticky="w")
        ttk.Entry(mat_frame, textvariable=self.tand_var, width=12).grid(row=2, column=1, sticky="w")

        cond_frame = ttk.LabelFrame(left, text="Conductor material", padding=8)
        cond_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row += 1
        ttk.Label(cond_frame, text="Preset").grid(row=0, column=0, sticky="w")
        self.conductor_combo = ttk.Combobox(cond_frame, state="readonly",
                                             values=list(CONDUCTORS.keys()), width=22)
        self.conductor_combo.set("Copper (annealed)")
        self.conductor_combo.grid(row=0, column=1, sticky="ew", pady=2)
        self.conductor_combo.bind("<<ComboboxSelected>>", self._on_conductor_preset)
        ttk.Label(cond_frame, text="sigma (S/m)").grid(row=1, column=0, sticky="w")
        ttk.Entry(cond_frame, textvariable=self.sigma_var, width=12).grid(row=1, column=1, sticky="w")
        # surface roughness: model + its parameters on one row (Rq for
        # Hammerstad / Groisse; nodule radius + surface ratio for Huray)
        ttk.Label(cond_frame, text="Roughness").grid(row=2, column=0, sticky="w")
        rf = ttk.Frame(cond_frame)
        rf.grid(row=2, column=1, sticky="w", pady=(2, 0))
        self.rough_combo = ttk.Combobox(rf, textvariable=self.rough_model_var, state="readonly",
                                        values=list(ROUGHNESS_MODELS), width=11)
        self.rough_combo.grid(row=0, column=0, sticky="w")
        self.rough_combo.bind("<<ComboboxSelected>>", lambda e: self._layout_roughness())
        self._rough_widgets = {
            "rq": (ttk.Label(rf, text=" Rq (um)"), ttk.Entry(rf, textvariable=self.rough_rq_var, width=5)),
            "r": (ttk.Label(rf, text=" r (um)"), ttk.Entry(rf, textvariable=self.rough_r_var, width=5)),
            "sr": (ttk.Label(rf, text=" SR"), ttk.Entry(rf, textvariable=self.rough_sr_var, width=4)),
        }
        self._layout_roughness()

        freq_frame = ttk.LabelFrame(left, text="Frequency", padding=8)
        freq_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        row += 1
        ttk.Label(freq_frame, text="Frequency (GHz)").grid(row=0, column=0, sticky="w")
        ttk.Entry(freq_frame, textvariable=self.freq_var, width=12).grid(row=0, column=1, sticky="w")

        btn_frame = ttk.Frame(left)
        btn_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        row += 1
        self.solve_btn = ttk.Button(btn_frame, text="Solve (BEM)", command=self.on_solve)
        self.solve_btn.pack(side=tk.LEFT)

        save_frame = ttk.Frame(left)
        save_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        row += 1
        self.save_btn = ttk.Button(save_frame, text="Save results to file...",
                                    command=self.on_save_results, state="disabled")
        self.save_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.sparam_btn = ttk.Button(save_frame, text="Generate S-parameters...",
                                      command=self.on_generate_sparams, state="disabled")
        self.sparam_btn.pack(side=tk.LEFT)
        sweep_frame = ttk.Frame(left)
        sweep_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        row += 1
        ttk.Button(sweep_frame, text="Parameter sweep...",
                   command=self.on_parameter_sweep).pack(side=tk.LEFT)
        ttk.Button(sweep_frame, text="Monte Carlo...",
                   command=self.on_monte_carlo).pack(side=tk.LEFT, padx=(6, 0))

        self.status_var = tk.StringVar(value="Ready.")
        self.status_lbl = ttk.Label(left, textvariable=self.status_var, foreground=STATUS_FG,
                                    wraplength=280, justify="left")
        self.status_lbl.grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 0))
        row += 1

        self.derived_var = tk.StringVar(value="Z0, eps_eff, and vp will appear here after Solve.")
        self.derived_lbl = ttk.Label(left, textvariable=self.derived_var, foreground=SUMMARY_FG,
                                     wraplength=280, justify="left", font=("", 11, "bold"))
        self.derived_lbl.grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 0))
        row += 1

        note = ("Full odd/even breakdown of coupled lines in the results report. "
                "R: skin-effect surface current from the BEM solve (current crowding, "
                "ground return, roughness) blended with DC. L, G, C: boundary-element "
                "electrostatic solve.")
        self.r_note_lbl = ttk.Label(left, text=note, foreground=NOTE_FG, wraplength=280,
                                    justify="left", font=("", 8))
        self.r_note_lbl.grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 0))
        # wrap the summary text at the column's actual width (set by the
        # widest input row) rather than a fixed 280 px
        def _rewrap(event, labels=(self.status_lbl, self.derived_lbl, self.r_note_lbl)):
            for lbl in labels:
                lbl.configure(wraplength=max(200, event.width - 24))
        left.bind("<Configure>", _rewrap, add="+")

        # ---- RIGHT: plot + results ----
        right_paned = ttk.Panedwindow(right, orient=tk.VERTICAL)
        right_paned.pack(fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(right_paned)
        results_frame = ttk.Frame(right_paned)
        right_paned.add(plot_frame, weight=3)
        right_paned.add(results_frame, weight=2)

        # Built via matplotlib.figure.Figure directly (NOT matplotlib.pyplot)
        # so no separate pyplot-managed window/root is created alongside
        # this Tk window -- pyplot's Tk backend otherwise opens its own
        # hidden root for every figure it tracks.
        self.fig = Figure(figsize=(6, 4))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        # Pack order matters: everything below the plot is packed FIRST,
        # anchored at the bottom, and the canvas LAST with expand=True, so
        # when the window is short it's the plot that shrinks -- packing
        # the canvas first let it claim its full figure size and squeezed
        # the toolbar and field controls out of view.
        ttk.Label(plot_frame, text="Updates automatically as you edit. Use the toolbar's "
                                    "zoom/pan tools to inspect fine details (kept while you "
                                    "edit; Home re-fits).", foreground="#777777",
                  font=("", 8)).pack(side=tk.BOTTOM, anchor="w")
        self.toolbar = _ViewTrackingToolbar(self.canvas, plot_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self._auto_view = None

        # dimension annotations (for report images)
        af = ttk.Frame(plot_frame)
        af.pack(side=tk.BOTTOM, anchor="w", fill="x", pady=(2, 0))
        self.show_annot_var = tk.BooleanVar(value=False)
        self.annot_values_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(af, text="Dimension annotations", variable=self.show_annot_var,
                        command=self._on_annot_options).pack(side="left", padx=(0, 8))
        self.annot_values_check = ttk.Checkbutton(af, text="with values",
                                                  variable=self.annot_values_var,
                                                  command=self._on_annot_options)
        self.annot_values_check.pack(side="left", padx=(0, 16))
        # filled colour map under the drawing: the potential or |E|
        ttk.Label(af, text="Colour map:").pack(side="left")
        self.colour_map_var = tk.StringVar(value=COLOUR_MAPS[0])
        self.colour_map_combo = ttk.Combobox(af, textvariable=self.colour_map_var,
                                             state="readonly", width=12, values=COLOUR_MAPS)
        self.colour_map_combo.pack(side="left", padx=(4, 12))
        self.colour_map_combo.bind("<<ComboboxSelected>>", lambda e: self._on_field_options())
        ttk.Label(af, text="(save the plot with the toolbar's disk icon)",
                  foreground="#666666").pack(side="left")
        self._annot_artists = []
        self._annot_view = None

        # field overlay: equipotential contours / E-field arrows / H-field lines
        ff = ttk.Frame(plot_frame)
        ff.pack(side=tk.BOTTOM, anchor="w", fill="x", pady=(2, 0))
        self.show_equipot_var = tk.BooleanVar(value=False)
        self.show_efield_var = tk.BooleanVar(value=False)
        self.show_hfield_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ff, text="Equipotentials", variable=self.show_equipot_var,
                        command=self._on_field_options).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(ff, text="E-field vectors", variable=self.show_efield_var,
                        command=self._on_field_options).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(ff, text="H-field lines", variable=self.show_hfield_var,
                        command=self._on_field_options).pack(side="left", padx=(0, 8))
        # number of equal steps for the equipotentials and H lines
        ttk.Label(ff, text="Lines:").pack(side="left")
        self.lines_var = tk.StringVar(value=str(DEFAULT_FIELD_LINES))
        self.lines_spin = ttk.Spinbox(ff, from_=MIN_FIELD_LINES, to=MAX_FIELD_LINES,
                                      increment=1, width=3, textvariable=self.lines_var,
                                      command=self._on_lines_changed)
        self.lines_spin.pack(side="left", padx=(4, 12))
        self.lines_var.trace_add("write", lambda *a: self._on_lines_changed())
        self._lines_job = None
        self._lines_used = DEFAULT_FIELD_LINES
        ttk.Label(ff, text="Excitation:").pack(side="left")
        self.excitation_var = tk.StringVar()
        self.excitation_combo = ttk.Combobox(ff, textvariable=self.excitation_var,
                                             state="readonly", width=27)
        self.excitation_combo.pack(side="left", padx=(4, 0))
        self.excitation_combo.bind("<<ComboboxSelected>>", lambda e: self._on_field_options())
        self._field_cache = {}           # (geo id, excitation, vacuum) -> FieldSolution
        self._field_artists = []
        self._field_view = None          # view the overlay was computed for
        self._field_job = None
        self._field_msg = ""
        self._field_cbar = None
        self._map_cbar = None
        self.canvas.mpl_connect("draw_event", self._on_canvas_draw)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        hdr = ttk.Frame(results_frame)
        hdr.pack(anchor="w", fill=tk.X)
        ttk.Label(hdr, text="RLGC results (per unit length)",
                  font=("", 10, "bold")).pack(side=tk.LEFT)
        # shown when the inputs no longer match what was last solved
        self.stale_var = tk.StringVar(value="")
        ttk.Label(hdr, textvariable=self.stale_var, foreground="#b35900",
                  font=("", 10, "bold")).pack(side=tk.LEFT, padx=(10, 0))
        results_text_frame = ttk.Frame(results_frame)
        results_text_frame.pack(fill=tk.BOTH, expand=True)
        self.results_text = tk.Text(results_text_frame, height=14, font=("Courier New", 10))
        results_vsb = ttk.Scrollbar(results_text_frame, orient=tk.VERTICAL,
                                     command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=results_vsb.set)
        self.results_text.grid(row=0, column=0, sticky="nsew")
        results_vsb.grid(row=0, column=1, sticky="ns")
        results_text_frame.rowconfigure(0, weight=1)
        results_text_frame.columnconfigure(0, weight=1)

    # ------------------------------------------------------------
    def _on_dielectric_preset(self, event=None):
        name = self.dielectric_combo.get()
        vals = DIELECTRICS.get(name)
        if vals is not None:
            self.er_var.set(vals[0])
            self.tand_var.set(vals[1])

    def _on_conductor_preset(self, event=None):
        name = self.conductor_combo.get()
        sigma = CONDUCTORS.get(name)
        if sigma is not None:
            self.sigma_var.set(sigma)

    def _on_preset_change(self):
        preset = self.preset_var.get()
        for w in self.geom_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        self.param_label_widgets = {}
        disp_unit = self.length_unit_var.get()
        specs = GEOM_PARAMS[preset]
        for i, (key, label, default, scale, unit) in enumerate(specs):
            if scale == LEN:
                field_unit = disp_unit
                display_default = (default * MM) / UNIT_SCALES[disp_unit]
            else:
                field_unit = unit
                display_default = default
            label_text = f"{label}" + (f" ({field_unit})" if field_unit and field_unit != "bool" else "")
            lbl = ttk.Label(self.geom_frame, text=label_text)
            lbl.grid(row=i, column=0, sticky="w", pady=1)
            self.param_label_widgets[key] = (lbl, label)
            if unit == "bool":
                var = tk.BooleanVar(value=bool(default))
                ttk.Checkbutton(self.geom_frame, variable=var).grid(row=i, column=1, sticky="w")
            else:
                var = tk.DoubleVar(value=display_default)
                ttk.Entry(self.geom_frame, textvariable=var, width=12).grid(row=i, column=1, sticky="w")
            var.trace_add("write", lambda *a: self._on_input_changed(geometry=True))
            self.param_vars[key] = (var, scale)
        self._active_length_unit = disp_unit
        if getattr(self, "mat_frame", None) is not None:
            self.mat_frame.config(text="Dielectric material (lower layer if Er2 > 0)"
                                  if preset in ("Stripline", "Coupled Stripline")
                                  else "Dielectric material (around the wires)"
                                  if preset in ("Parallel Wires", "Twin-Lead")
                                  else "Dielectric material (core if Er2 > 0)"
                                  if preset == "Broadside Coupled Stripline"
                                  else "Dielectric material")
        # new cross-section: drop any zoom the user had on the old one
        self.toolbar.user_view = False
        self._cancel_pending_preview()
        self.on_preview()
        self._update_stale_flag()

    def _on_length_unit_change(self, event=None):
        new_unit = self.length_unit_var.get()
        old_unit = self._active_length_unit
        if new_unit == old_unit:
            return
        old_scale = UNIT_SCALES[old_unit]
        new_scale = UNIT_SCALES[new_unit]
        for key, (var, scale) in self.param_vars.items():
            if scale == LEN:
                try:
                    raw = var.get()
                except tk.TclError:
                    continue
                si_val = raw * old_scale
                # 12 significant digits: exact enough (the SI value moves by
                # < 1e-11 relative) but drops binary floating-point noise,
                # so 1.38 mils shows as 0.035052 mm, not 0.03505199999...
                var.set(float(f"{si_val / new_scale:.12g}"))
            if scale == LEN and key in self.param_label_widgets:
                lbl, label = self.param_label_widgets[key]
                lbl.config(text=f"{label} ({new_unit})")
        self._active_length_unit = new_unit

        # The cross-section plot's axis labels/ticks are just a cosmetic
        # relabeling of the same (unchanged) geometry: redraw right away
        # (keeping any zoom), rather than waiting for the debounced redraw
        # the converted field values just scheduled.
        self._cancel_pending_preview()
        if self.last_geo is not None:
            self._draw_geometry(self.last_geo)
        self._update_stale_flag()
        self._set_status(f"Length units switched to {new_unit} (existing values converted).")

    def _collect_vals(self):
        unit_scale = UNIT_SCALES[self.length_unit_var.get()]
        vals = {}
        for key, (var, scale) in self.param_vars.items():
            raw = var.get()
            if scale == LEN:
                vals[key] = raw * unit_scale
            elif scale is None:
                vals[key] = raw
            else:
                vals[key] = raw * scale
        return vals

    def _build_current_geometry(self):
        preset = self.preset_var.get()
        vals = self._collect_vals()
        er = float(self.er_var.get())
        tand = float(self.tand_var.get())
        sigma = float(self.sigma_var.get())
        geo = build_geometry(preset, vals, er, tand, sigma, roughness=self._roughness())
        return geo

    ROUGH_FIELDS = {"Hammerstad": ("rq",), "Groisse": ("rq",), "Huray": ("r", "sr")}

    def _rough_param_vars(self):
        """Sweep / Monte Carlo key -> the entry's variable (um, or the ratio)."""
        return {"rough_rq": self.rough_rq_var, "rough_r": self.rough_r_var,
                "rough_sr": self.rough_sr_var}

    def _collect_vals_with_roughness(self):
        """_collect_vals() plus the chosen roughness model's parameters (SI),
        under the keys the sweep / Monte Carlo vary (see build_geometry)."""
        vals = dict(self._collect_vals())
        r = self._roughness()
        for key in ROUGH_MODEL_KEYS.get(r.model, ()):
            vals[key] = getattr(r, ROUGH_PARAM_FIELDS[key])
        return vals

    def _layout_roughness(self):
        """Show only the entries the chosen roughness model uses."""
        shown = self.ROUGH_FIELDS.get(self.rough_model_var.get(), ())
        col = 1
        for key, (lbl, ent) in self._rough_widgets.items():
            if key in shown:
                lbl.grid(row=0, column=col, sticky="w")
                ent.grid(row=0, column=col + 1, sticky="w")
                col += 2
            else:
                lbl.grid_remove()
                ent.grid_remove()

    def _roughness(self):
        """The Roughness for the current inputs (ValueError for a bad entry)."""
        model = self.rough_model_var.get()
        if model not in self.ROUGH_FIELDS:
            return Roughness("None")
        names = {"rq": "Roughness Rq", "r": "Nodule radius r", "sr": "Surface ratio SR"}
        vars_ = {"rq": self.rough_rq_var, "r": self.rough_r_var, "sr": self.rough_sr_var}
        v = {}
        for key in self.ROUGH_FIELDS[model]:
            try:
                v[key] = float(vars_[key].get())
            except ValueError:
                raise ValueError(f"{names[key]}: not a number") from None
            if not v[key] > 0:
                raise ValueError(f"{names[key]} must be > 0")
        return Roughness(model, rq=v.get("rq", 1.0) * 1e-6, nodule_r=v.get("r", 0.5) * 1e-6,
                         surface_ratio=v.get("sr", 2.0))

    def _snapshot_meta(self):
        """Capture the preset/parameter/material/frequency state exactly as
        used for a solve, so a later Save (possibly after the user has
        already changed preset or fields) always reports what was actually
        solved rather than whatever happens to be in the widgets now."""
        preset = self.preset_var.get()
        length_unit = self.length_unit_var.get()
        param_display = []
        for key, label, default, scale, unit in GEOM_PARAMS[preset]:
            var, _ = self.param_vars[key]
            val = var.get()
            display_unit = length_unit if scale == LEN else unit
            param_display.append((label, val, display_unit))
        return dict(
            preset=preset,
            length_unit=length_unit,
            param_display=param_display,
            dielectric_name=self.dielectric_combo.get(),
            er=float(self.er_var.get()),
            tand=float(self.tand_var.get()),
            conductor_name=self.conductor_combo.get(),
            sigma=float(self.sigma_var.get()),
            roughness=self._roughness().describe(),
            freq_ghz=float(self.freq_var.get()),
        )

    def _format_derived_summary(self, res):
        """Compact per-line Z0 / eps_eff / vp summary, shown in the left
        panel right after a solve (the same numbers also appear, with more
        context, in the right-hand results report). For a 2-conductor
        coupled (differential) preset, also shows a condensed differential/
        common-mode impedance line -- the full odd/even modal breakdown is
        in the results report / saved file."""
        lines = []
        for i, name in enumerate(res.names):
            z0 = res.Z0_single[i]
            eps_eff = np.real(res.eps_eff[i])
            vp = 1.0 / np.sqrt(res.L[i, i] * res.C[i, i])
            # two lines per conductor (the bold text would otherwise wrap
            # mid-quantity in the left column), no taller than before
            lines += [f"{name}:  Z0~={z0:.3f} ohm   eps_eff={eps_eff:.4f}",
                      f"    vp={vp:.4e} m/s"]
        if len(res.names) == 2:
            modal = sparams.modal_quantities(res.R, res.L, res.G, res.C, res.freq_hz,
                                             L_int=res.L_int)
            if modal.valid:
                zd, zc = modal.Z_diff[0], modal.Z_common[0]
                lines += [f"Z_diff~={zd.real:.3f}{zd.imag:+.3f}j ohm",
                          f"Z_common~={zc.real:.3f}{zc.imag:+.3f}j ohm"]
        return "\n".join(lines)

    @staticmethod
    def _polygon_base_top_width(polygon):
        """(w_bottom, w_top): the x-extent of a conductor polygon at its
        lowest and highest y-coordinate. For an ideal rectangle these match;
        for a trapezoidal (etched) trace they differ -- this reads the
        actual built geometry rather than re-deriving it from etch_factor,
        so it stays correct regardless of how the polygon was constructed."""
        pts = np.asarray(polygon, dtype=float)
        ymin, ymax = pts[:, 1].min(), pts[:, 1].max()
        tol = max((ymax - ymin) * 1e-6, 1e-15)
        bottom_xs = pts[np.abs(pts[:, 1] - ymin) < tol, 0]
        top_xs = pts[np.abs(pts[:, 1] - ymax) < tol, 0]
        w_bottom = float(bottom_xs.max() - bottom_xs.min()) if bottom_xs.size else 0.0
        w_top = float(top_xs.max() - top_xs.min()) if top_xs.size else 0.0
        return w_bottom, w_top

    def _soldermask_report_lines(self, res, geo, length_unit="mm"):
        """Report lines describing the soldermask/conformal coating, if any:
        the model used (conformal C1/C2 or flat slab), and for each signal
        conductor its coverage -- read from the actual built geometry (which
        region each conductor's own side/top faces border) -- and the
        actual coating thickness above its top (which differs from C2 when
        the coating is planarized, C1 >= T + C2, or negative when the trace
        pokes through a flat slab). Empty list if there is no coating."""
        region_idx = {r.name: i for i, r in enumerate(geo.regions)}
        mask_idx = region_idx.get('soldermask')
        if mask_idx is None:
            return []
        sub_idx = region_idx.get('substrate')
        unit_scale = UNIT_SCALES.get(length_unit, MM)
        info = getattr(geo, "coating_info", {}) or {}
        over = info.get("over_conductor", {})

        def L(v):
            return f"{v / unit_scale:.4g} {length_unit}"

        lines = ["Soldermask / conformal coating:"]
        if info.get("mode") == "conformal":
            note = (" -- planarized: C1 >= T + C2, so the coating is flat and "
                    "thicker than C2 over the trace" if info.get("planarized") else "")
            lines.append(f"  Model: conformal, C1 (above substrate) = {L(info['c1'])}, "
                         f"C2 (above trace) = {L(info['c2'])}{note}")
        elif info.get("mode") == "flat":
            lines.append(f"  Model: flat slab, C1 (above substrate) = {L(info['c1'])} (C2 = 0)")
        by_name = {c.name: c for c in geo.conductors}
        for name in res.names:
            c = by_name.get(name)
            if c is None or c.hole_polygon is not None:
                continue
            c_idx = geo.conductors.index(c)
            regions_touched = {seg.region_index for seg in geo.segments
                                if seg.kind == 'conductor' and seg.conductor_index == c_idx
                                and seg.region_index != sub_idx}
            if mask_idx in regions_touched and len(regions_touched) == 1:
                coverage = "fully coated (sides & top)"
            elif mask_idx in regions_touched:
                coverage = "partly coated (top face bare)"
            else:
                coverage = "not coated"
            extra = ""
            if c_idx in over:
                v = over[c_idx]
                extra = (f", coating above top = {L(v)}" if v > 0 else
                         f", top {L(-v)} above the coating surface" if v < 0 else
                         ", coating surface flush with top")
            lines.append(f"  {name}: {coverage}{extra}")
        return lines

    @staticmethod
    def _stripline_stack_report_lines(geo, length_unit="mm"):
        """Report lines describing a stripline's dielectric stack-up (the
        trace position, and the two layers if they differ)."""
        st = getattr(geo, "stack_info", None)
        if not st:
            return []
        s = UNIT_SCALES.get(length_unit, MM)

        def L(v):
            return f"{v / s:.4g} {length_unit}"

        if "h2" in st:                    # broadside-coupled stripline
            lines = ["Broadside-coupled stripline stack (bottom ground at 0, top ground at "
                     f"{L(st['b'])}):"]
            if st["dual"]:
                lines.append(f"  Prepreg (each side): {L(st['h2'])} thick, er={st['er_up']:g}, "
                             f"tan_delta={st['tand_up']:g}")
                lines.append(f"  Core: {L(st['h1'])} thick, er={st['er']:g}, "
                             f"tan_delta={st['tand']:g}")
            else:
                lines.append(f"  Single dielectric er={st['er']:g}, tan_delta={st['tand']:g}; "
                             f"H1 = {L(st['h1'])}, H2 = {L(st['h2'])}")
            lines.append(f"  Trace 1 on the core's top face (y = {L(st['h2'] + st['h1'])}), "
                         f"trace 2 under its bottom face (y = {L(st['h2'])}); lateral offset "
                         f"O1 = {L(st['o'])}")
            return lines
        lines = ["Stripline dielectric stack (bottom ground at 0, top ground at "
                 f"{L(st['b'])}):"]
        if st["dual"]:
            lines.append(f"  Upper dielectric: {L(st['h_upper'])} thick, er={st['er_up']:g}, "
                         f"tan_delta={st['tand_up']:g}")
            lines.append(f"  Lower dielectric: {L(st['h_lower'])} thick, er={st['er']:g}, "
                         f"tan_delta={st['tand']:g}")
            lines.append(f"  Trace embedded in the {st['trace_in']} dielectric, "
                         f"spanning y = {L(st['y0'])} to the interface"
                         if st['trace_in'] == 'lower' else
                         f"  Trace embedded in the upper dielectric, sitting on the interface "
                         f"at y = {L(st['y0'])}")
        else:
            lines.append(f"  Single dielectric er={st['er']:g}, tan_delta={st['tand']:g}; "
                         f"trace bottom at y = {L(st['y0'])}")
        return lines

    def _trapezoid_report_lines(self, res, geo, length_unit):
        """Report lines noting every conductor whose built polygon is
        trapezoidal (base width != top width -- a non-zero etch_factor or a
        w_top override, in either direction): the signal trace(s) and, on
        the CPW presets, the coplanar ground fingers etched along with them.
        Reads the actual built geometry, with base/top widths in the active
        length unit. Empty list if every conductor is an ideal rectangle
        (or round)."""
        unit_scale = UNIT_SCALES.get(length_unit, MM)
        rows = []
        for c in geo.conductors:
            if c.hole_polygon is not None:
                continue
            w_bottom, w_top = self._polygon_base_top_width(c.polygon)
            if w_bottom > 0 and abs(w_top - w_bottom) > 1e-6 * w_bottom:
                rows.append(f"  {c.name}: base width {w_bottom / unit_scale:.5g} {length_unit}, "
                            f"top width {w_top / unit_scale:.5g} {length_unit}")
        if not rows:
            return []
        lines = ["Trapezoidal (etched) trace cross-section(s):"]
        lines.extend(rows)
        return lines

    # ------------------------------------------------------------
    # -- live cross-section ------------------------------------------
    PREVIEW_DELAY_MS = 300   # redraw this long after the last keystroke

    def _set_status(self, text, error=False):
        self.status_var.set(text)
        self.status_lbl.config(foreground="#b00020" if error else STATUS_FG)

    def _on_close(self):
        """Window close button: cancel any pending live-preview redraw so
        nothing fires against half-destroyed widgets, then end the app."""
        self._cancel_pending_preview()
        self.quit()
        self.destroy()

    def _cancel_pending_preview(self):
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
            self._preview_job = None

    def _on_input_changed(self, geometry=True):
        """Trace callback for every input field. Geometry-affecting edits
        schedule a redraw of the cross-section (debounced, so typing
        "0.254" redraws once, not after every character); every edit
        re-checks whether the displayed results still match the inputs."""
        if geometry:
            self._cancel_pending_preview()
            self._preview_job = self.after(self.PREVIEW_DELAY_MS, self._run_scheduled_preview)
        self._update_stale_flag()

    def _run_scheduled_preview(self):
        self._preview_job = None
        self.on_preview()

    def _draw_geometry(self, geo):
        """Draw geo, auto-fitted -- unless the user has zoomed/panned this
        cross-section with the toolbar, in which case their view is kept
        (the toolbar's Home button still goes to the new auto-fit)."""
        keep = self.toolbar.user_view and self._auto_view is not None
        if keep:
            view = (self.ax.get_xlim(), self.ax.get_ylim())
        self._clear_field_overlay()      # incl. the colour key's inset axes
        self._clear_annotations()
        plot_geometry(self.ax, geo, length_unit=self.length_unit_var.get())
        self.canvas.draw()
        self._auto_view = (self.ax.get_xlim(), self.ax.get_ylim())
        self.toolbar.update()            # fresh nav history: Home = this auto-fit
        self.toolbar.push_current()
        if keep:
            self.ax.set_xlim(*view[0])
            self.ax.set_ylim(*view[1])
            self.toolbar.push_current()
            self.canvas.draw()
        self._field_artists = []         # plot_geometry cleared the axes
        self._field_view = None
        self._annot_artists = []
        self._annot_view = None
        self._update_excitation_choices(geo)
        if self._field_overlay_on():
            self._draw_field_overlay()
        if self.show_annot_var.get():
            self._draw_annotations()

    # -- equipotential / E-field overlay ----------------------------------
    def _field_overlay_on(self):
        return bool(self.show_equipot_var.get() or self.show_efield_var.get()
                    or self.show_hfield_var.get()
                    or self.colour_map_var.get() != COLOUR_MAPS[0])

    def _excitations(self, geo):
        """[(label, {conductor_index: volts})] meaningful for geo."""
        sig = geo.signal_indices()
        if not geo.ground_indices():           # floating pair (parallel wires)
            return [("Differential: +0.5 V / -0.5 V", {sig[0]: 0.5, sig[1]: -0.5})]
        names = [geo.conductors[i].name for i in sig]
        if len(sig) == 1:
            return [(f"{names[0]} at 1 V, ground(s) at 0 V", {sig[0]: 1.0})]
        a, b = sig[0], sig[1]
        return [("Odd mode (differential): +1 V / -1 V", {a: 1.0, b: -1.0}),
                ("Even mode (common): +1 V / +1 V", {a: 1.0, b: 1.0}),
                (f"{names[0]} at 1 V, {names[1]} at 0 V", {a: 1.0, b: 0.0}),
                (f"{names[1]} at 1 V, {names[0]} at 0 V", {a: 0.0, b: 1.0})]

    def _update_excitation_choices(self, geo):
        labels = [lbl for lbl, _ in self._excitations(geo)]
        if list(self.excitation_combo["values"]) != labels:
            self.excitation_combo["values"] = labels
            if self.excitation_var.get() not in labels:
                self.excitation_var.set(labels[0])

    def _on_field_options(self):
        if self.last_geo is None:
            return
        self._clear_field_overlay()
        if self._field_overlay_on():
            self._draw_field_overlay()
        else:
            self.canvas.draw_idle()

    def _add_field_key(self, quiver):
        """Colour key for the E-field arrows (top right)."""
        panel = self._add_colour_key(quiver, "|E| (V/m)", [0.885, 0.52, 0.105, 0.46], log=True)
        self._field_cbar = self._last_cbar
        return panel

    def _add_colour_key(self, mappable, title, rect, log=False):
        """A colour key: a small translucent panel inside the plot (at rect,
        axes fraction) holding a colour bar for mappable -- log scale with
        1-2-5 engineering ticks, or linear. Drawn as an inset of the plot
        axes (not a separate colour-bar axes beside it) so the plot area --
        and hence the view -- doesn't change when it comes and goes.
        Returns the panel (removing it removes the bar too)."""
        panel = self.ax.inset_axes(rect, zorder=6)
        panel.set_facecolor((1, 1, 1, 0.88))
        panel.set_xticks([])
        panel.set_yticks([])
        for sp in panel.spines.values():
            sp.set_edgecolor("#999999")
            sp.set_linewidth(0.6)
        panel.text(0.5, 0.965, title, transform=panel.transAxes, ha="center",
                   va="top", fontsize=7.5, fontweight="bold", linespacing=1.0)
        cax = panel.inset_axes([0.12, 0.05, 0.22, 0.80 if "\n" not in title else 0.72])
        cb = self.fig.colorbar(mappable, cax=cax)
        if log:
            # 1-2-5 (or 1-3) ticks with engineering prefixes (500, 1k, 2k ...):
            # easier to read than bare decades, which often leave only one or
            # two labels; thinned when the range spans many decades
            decades = np.log10(mappable.norm.vmax / mappable.norm.vmin)
            subs = (1.0, 2.0, 5.0) if decades <= 2.5 else (1.0, 3.0) if decades <= 4.5 else (1.0,)
            cb.ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
            cb.ax.yaxis.set_minor_locator(NullLocator())
            cb.ax.yaxis.set_major_formatter(EngFormatter(sep=""))
        else:
            cb.ax.yaxis.set_major_locator(MaxNLocator(6))
        cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
        cb.outline.set_linewidth(0.5)
        self._last_cbar = cb
        return panel

    @staticmethod
    def _smooth_interface_junctions(geo, X, Y, mag, dx, dy):
        """With constant boundary elements the field reconstructed within
        about one element of a dielectric interface has a small local spike
        at every element junction (see the README) -- a dense colour map
        shows it as a row of dots along the interface. Within that band,
        replace log|E| by its average over one element length ALONG the
        interface (8 samples at the same distance from it): the junction
        spikes average out, while the real jump of the field ACROSS the
        interface (normal E changes by the permittivity ratio) stays sharp."""
        segs = [s for s in geo.segments if s.kind == "interface" and s.is_master]
        if not segs:
            return mag
        from scipy.spatial import cKDTree
        mids = np.array([s.mid for s in segs])
        lens = np.array([s.length for s in segs])
        tang = np.array([(np.asarray(s.p2) - np.asarray(s.p1)) / s.length for s in segs])
        pts = np.c_[X.ravel(), Y.ravel()]
        dist, idx = cKDTree(mids).query(pts)
        near = (dist < 0.75 * lens[idx]) & np.isfinite(mag.ravel())
        if not np.any(near):
            return mag
        logm = np.log10(np.where(mag > 0, mag, np.nan))
        ny, nx = mag.shape
        x0, y0 = X[0, 0], Y[0, 0]
        pn, L, t = pts[near], lens[idx[near]], tang[idx[near]]
        acc = np.zeros(len(pn))
        cnt = np.zeros(len(pn))
        for f in (np.arange(8) + 0.5) / 8 - 0.5:          # one element length, centered
            q = pn + (f * L)[:, None] * t
            ci = np.clip(np.rint((q[:, 0] - x0) / dx).astype(int), 0, nx - 1)
            ri = np.clip(np.rint((q[:, 1] - y0) / dy).astype(int), 0, ny - 1)
            v = logm[ri, ci]
            ok = np.isfinite(v)
            acc[ok] += v[ok]
            cnt[ok] += 1
        out = logm.ravel().copy()
        sel = np.flatnonzero(near)
        good = cnt > 0
        out[sel[good]] = acc[good] / cnt[good]
        return np.where(np.isfinite(mag), 10 ** out.reshape(mag.shape), np.nan)

    @staticmethod
    def _ground_shadow(fs, geo, X, Y, reg):
        """Pixels in the open outer medium behind a ground plane: past the
        far side of a ground conductor, within its width, when every signal
        conductor is on the near side (below a microstrip / CPWG ground,
        above and below a stripline's planes). The field there is only the
        tiny leakage round the plane's ends, which the |E| map leaves blank."""
        outer = np.zeros(X.shape, dtype=bool)
        for k, r in enumerate(fs.regions):
            if r is not None and not r["bounded"]:
                outer |= reg == k
        shadow = np.zeros(X.shape, dtype=bool)
        sig = [np.asarray(c.polygon) for c in geo.conductors if not c.is_ground]
        if not sig or not np.any(outer):
            return shadow
        s_lo = min(p[:, 1].min() for p in sig)
        s_hi = max(p[:, 1].max() for p in sig)
        for c in geo.conductors:
            if not c.is_ground or c.hole_polygon is not None:
                continue
            p = np.asarray(c.polygon)
            gx0, gx1 = p[:, 0].min(), p[:, 0].max()
            gy0, gy1 = p[:, 1].min(), p[:, 1].max()
            within = (X >= gx0) & (X <= gx1)
            if s_lo >= gy1:                                # signals above: shadow below
                shadow |= within & (Y < gy0)
            elif s_hi <= gy0:                              # signals below: shadow above
                shadow |= within & (Y > gy1)
        return shadow & outer

    def _draw_colour_map(self, fs, mode, geo):
        """Filled colour map of the potential (V) or of |E| (V/m, log scale)
        over the current view, from the dielectric solve fs, under the
        contours / arrows / conductors, with the dielectric interfaces
        redrawn on top (dashed) and a colour key. |E| is the gradient of the
        potential on the map's own grid; inside the conductors (E = 0) the
        map is left blank. Returns the status-line note."""
        ax = self.ax
        (x0, x1), (y0, y1) = self._current_view()
        w, h = x1 - x0, y1 - y0
        nx = COLOUR_MAP_PIXELS
        ny = int(np.clip(round(nx * h / w), 40, COLOUR_MAP_PIXELS))
        xs = x0 + (np.arange(nx) + 0.5) * w / nx           # pixel centers
        ys = y0 + (np.arange(ny) + 0.5) * h / ny
        X, Y = np.meshgrid(xs, ys)
        phi, region = fs.potential(np.c_[X.ravel(), Y.ravel()])
        phi = phi.reshape(X.shape)
        in_metal = (region.reshape(X.shape) < 0) & np.isfinite(phi)
        volts = list(fs.voltages.values())
        if mode == COLOUR_MAPS[1]:                         # potential
            lo, hi = min(min(volts), 0.0), max(max(volts), 0.0)
            if lo < 0 < hi:                                # +/- drive: diverging, 0 white
                m = max(-lo, hi)
                cmap, norm = "RdBu_r", Normalize(-m, m)
            else:
                cmap, norm = "viridis", Normalize(lo, hi if hi > lo else lo + 1.0)
            data = np.ma.masked_invalid(phi)
            title, log = "Potential\n(V)", False
            note = f"colour map: potential, {lo:g} to {hi:g} V"
        else:                                              # |E|
            gy, gx = np.gradient(phi, ys, xs)
            mag = np.hypot(gx, gy)
            mag[in_metal | ~np.isfinite(mag)] = np.nan
            mag = self._smooth_interface_junctions(geo, X, Y, mag, w / nx, h / ny)
            # pixels inside the metal (E = 0) take their nearest neighbour's
            # value: the conductors are drawn over them anyway, and a blank
            # pixel there would leave a half-pixel sliver along each edge
            fill = in_metal & ~np.isfinite(mag)
            if np.any(fill) and np.any(np.isfinite(mag)):
                from scipy.ndimage import distance_transform_edt
                _, (ri, ci) = distance_transform_edt(~np.isfinite(mag), return_indices=True)
                mag[fill] = mag[ri[fill], ci[fill]]
            ok = np.isfinite(mag) & (mag > 0)
            if not np.any(ok):
                return "colour map: no field in view"
            # top of the scale at the 99.5th percentile: the field peaks at
            # conductor edges would otherwise squeeze everything else into
            # the bottom colours (they show in the top colour)
            vmax = float(np.percentile(mag[ok], 99.5))
            vmin = vmax * 1e-3
            # weaker field shows in the bottom colour (clipped), so a weak
            # but real field -- e.g. in the substrate under CPW ground strips
            # -- reads as dark rather than as a hole; only the shadow behind
            # a ground plane is left uncoloured (the E arrows hide it too)
            shadow = self._ground_shadow(fs, geo, X, Y, region.reshape(X.shape))
            data = np.ma.masked_where(~np.isfinite(mag) | (shadow & (mag < vmin)),
                                      np.clip(mag, vmin, None))
            cmap, norm = "inferno", LogNorm(vmin, vmax)
            title, log = "|E| (V/m)", True
            note = (f"colour map: |E| on a log scale, {vmin:.3g} to {vmax:.3g} V/m (the 99.5th "
                    f"percentile in view; peaks at conductor edges show in the top colour, weaker field in the bottom colour)")
        im = ax.imshow(data, extent=(x0, x1, y0, y1), origin="lower", cmap=cmap, norm=norm,
                       interpolation="bilinear", zorder=1.5, aspect=ax.get_aspect())
        ax.set_xlim(x0, x1)                                # imshow mustn't move the view
        ax.set_ylim(y0, y1)
        self._field_artists.append(im)
        # dielectric boundaries on top of the map (dashed), as in the plain drawing
        for _, poly in geo.plot_region_fill:
            outline = MplPolygon(poly, closed=True, fill=False, edgecolor="#00e5ff",
                                 linestyle=(0, (4, 3)), linewidth=0.9, zorder=1.6)
            ax.add_artist(outline)
            self._field_artists.append(outline)
        rect = ([0.885, 0.03, 0.105, 0.44] if self.show_efield_var.get()
                else [0.885, 0.52, 0.105, 0.46])
        self._field_artists.append(self._add_colour_key(im, title, rect, log=log))
        self._map_cbar = self._last_cbar
        return note

    def _clear_field_overlay(self):
        for art in self._field_artists:
            try:
                art.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass
        self._field_artists = []
        self._field_view = None
        self._field_cbar = None
        self._map_cbar = None

    def _current_view(self):
        return (tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()))

    def _view_moved(self, drawn_for):
        return drawn_for is not None and not np.allclose(self._current_view(), drawn_for,
                                                         rtol=1e-6, atol=0)

    def _on_canvas_draw(self, event):
        """After any redraw (zoom, pan, Home, back/forward, resize): if the
        view moved away from the one the field overlay / annotations were
        laid out for, redo them for the new view (debounced)."""
        stale = ((self._field_overlay_on() and self._view_moved(self._field_view)) or
                 (self.show_annot_var.get() and self._view_moved(self._annot_view)))
        if not stale:
            return
        if self._field_job is not None:
            self.after_cancel(self._field_job)
        self._field_job = self.after(200, self._refresh_field_for_view)

    def _refresh_field_for_view(self):
        self._field_job = None
        if self.last_geo is None:
            return
        if self._field_overlay_on() and self._view_moved(self._field_view):
            self._clear_field_overlay()
            self._draw_field_overlay()
        if self.show_annot_var.get() and self._view_moved(self._annot_view):
            self._clear_annotations()
            self._draw_annotations()

    # -- dimension annotations ----------------------------------------------
    def _on_annot_options(self):
        if self.last_geo is None:
            return
        self._clear_annotations()
        if self.show_annot_var.get():
            self._draw_annotations()
        self.canvas.draw_idle()

    def _set_conductor_names_visible(self, visible):
        for t in self.ax.texts:
            if t.get_gid() == "conductor_name":
                t.set_visible(visible)

    def _clear_annotations(self):
        for art in self._annot_artists:
            try:
                art.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass
        self._annot_artists = []
        self._annot_view = None
        self._set_conductor_names_visible(True)

    def _draw_annotations(self):
        """Dimension arrows + symbols (or symbols = values) for the drawn
        cross-section, laid out for the current view; the conductor names
        are hidden meanwhile so the picture is clean for reports."""
        geo = self.last_geo
        if geo is None:
            return
        self._set_conductor_names_visible(False)
        self._annot_artists = draw_annotations(
            self.ax, cross_section_annotations(geo), self.length_unit_var.get(),
            self.annot_values_var.get())
        self._annot_view = self._current_view()
        self.canvas.draw_idle()

    def _field_solution(self, geo, vacuum=False):
        """FieldSolution for the chosen excitation: the real-permittivity
        solve (E field, equipotentials) or, with vacuum=True, the air-filled
        solve whose contours are the H-field lines. Cached per geometry and
        excitation (zoom/pan re-use it); changing either drops the cache."""
        exc = dict(self._excitations(geo))
        label = self.excitation_var.get()
        volts = exc.get(label) or next(iter(exc.values()))
        key = (id(geo), label)
        if any(k[:2] != key for k in self._field_cache):
            self._field_cache = {}
        k = key + (bool(vacuum),)
        if k not in self._field_cache:
            self._field_cache[k] = solve_field(geo, volts, vacuum=bool(vacuum))
        return self._field_cache[k], volts

    def _n_lines(self):
        """The "Lines" setting as an int in [MIN_FIELD_LINES, MAX_FIELD_LINES],
        or None while the box holds something else (half-typed)."""
        try:
            n = int(str(self.lines_var.get()).strip())
        except ValueError:
            return None
        return n if MIN_FIELD_LINES <= n <= MAX_FIELD_LINES else None

    def _on_lines_changed(self):
        """Redraw the contours for a new "Lines" value (debounced, so typing
        "25" doesn't draw 2 lines first); invalid entries are reported and
        the last good drawing stays."""
        if self._lines_job is not None:
            self.after_cancel(self._lines_job)
            self._lines_job = None
        n = self._n_lines()
        if n is None:
            self._set_status(f"Lines: enter a whole number from {MIN_FIELD_LINES} to "
                             f"{MAX_FIELD_LINES} -- contours not updated.", error=True)
            return
        if n == self._lines_used:
            return

        def apply():
            self._lines_job = None
            n_now = self._n_lines()
            if n_now is None or n_now == self._lines_used:
                return
            self._lines_used = n_now
            if self.show_equipot_var.get() or self.show_hfield_var.get():
                self._on_field_options()
                if self._field_msg:
                    self._set_status(self._field_msg)
        self._lines_job = self.after(300, apply)

    @staticmethod
    def _label_every(levels, n, max_labels=10):
        """Levels to label: with n lines per conductor, all of them up to
        max_labels per conductor, else every k-th line counted out from the
        0 reference (so 40 lines don't carry 40 crowded labels)."""
        k = max(1, int(np.ceil(n / max_labels)))
        lv = np.asarray(levels, dtype=float)
        if not len(lv):
            return []
        unit = np.max(np.abs(lv)) / n             # one step
        idx = np.rint(np.abs(lv) / unit).astype(int)
        return [v for v, i in zip(lv, idx) if i % k == 0 or k == 1]

    @staticmethod
    def _flux_fraction_label(fs0):
        """Label formatter for the H lines. A line at level A_z = a (in the
        units of the air-filled potential, i.e. volts of the excitation)
        has flux a / c0 per unit length between it and the 0 level
        (ground, or the mid-plane of a floating pair), out of V / c0
        between the conductor it surrounds and that 0 level. So its label
        is a / V as a percentage, with V the most positive conductor
        voltage for a > 0 and the most negative one for a < 0: "90%" = 90%
        of the flux passes between this line and ground, 10% between it
        and the conductor. In A/m there is no single value: |H| varies
        along a line."""
        vmax = max(fs0.voltages.values())
        vmin = min(fs0.voltages.values())

        def fmt(level):
            if abs(level) <= 1e-9 * max(abs(vmax), abs(vmin)):
                return "0%"                 # the mid-plane line (odd mode, wire pair)
            peak = vmax if level > 0 else vmin
            return f"{round(100.0 * level / peak, 1):g}%" if peak else ""
        return fmt

    @staticmethod
    def _contour_levels(fs, n=DEFAULT_FIELD_LINES):
        """n lines around each driven conductor: levels V*k/(n+1), k = 1..n,
        between the conductor's voltage V and the 0 reference -- the ground,
        or the mid-plane of a +/- driven pair. So every excitation shows the
        same number of lines per conductor (n lines = 100/(n+1) % steps):
        single line / even mode use the + side only, odd mode and the wire
        pair both sides. The 0 level itself is not included (see
        _draw_zero_level). Levels equal to another conductor's voltage are
        skipped. Returns (levels, step) with step = the largest |V| / (n+1),
        or ([], 0) for a single-voltage excitation."""
        cv = np.array(list(fs.voltages.values()), dtype=float)
        vmin, vmax = min(cv.min(), 0.0), max(cv.max(), 0.0)
        if not vmax > vmin:
            return [], 0.0
        k = np.arange(1, n + 1) / float(n + 1)
        levels = []
        if vmin < 0:
            levels += list(vmin * k[::-1])
        if vmax > 0:
            levels += list(vmax * k)
        step = max(vmax, -vmin) / float(n + 1)
        levels = np.round(levels, 12)
        return [lv for lv in levels if np.min(np.abs(cv - lv)) > 1e-6 * step], step

    def _draw_zero_level(self, ax, X, Y, Z, color, lw, fmt, geo):
        """The 0 level of a +/- driven pair (odd mode, wire pair): the
        symmetry plane, a real equipotential / H line that separates the two
        families of lines (and runs on along the ground). Behind a ground
        plane the potential is ~0 too, where its contour would only trace
        noise, so it is drawn only where the field is at least 0.1% of the
        strongest in view (the E arrows' cut-off); one label, placed on the
        mid-plane high in the view (left to itself clabel may put it on the
        stretch along the ground surface)."""
        gy, gx = np.gradient(Z.filled(np.nan), Y[:, 0], X[0])
        grad = np.hypot(gx, gy)
        if not np.any(np.isfinite(grad)):
            return
        weak = ~np.isfinite(grad) | (grad < 1e-3 * np.nanmax(grad))
        c0 = ax.contour(X, Y, np.ma.masked_where(weak, Z), levels=[0.0], colors=color,
                        linewidths=lw, linestyles="solid", zorder=2.55)
        self._field_artists.append(c0)
        segs = [s for seg in c0.allsegs for s in seg if len(s)]
        if segs:
            pts = np.vstack(segs)
            (x0, x1), (y0, y1) = self._current_view()
            # candidates: in the inner 90% of the view and not inside metal
            # (the line also runs along / inside the ground planes, where a
            # label would be hidden under the ground)
            ok = ((pts[:, 0] > x0 + 0.05 * (x1 - x0)) & (pts[:, 0] < x1 - 0.05 * (x1 - x0)) &
                  (pts[:, 1] > y0 + 0.05 * (y1 - y0)) & (pts[:, 1] < y1 - 0.05 * (y1 - y0)))
            for cond in geo.conductors:
                ok &= ~MplPath(np.asarray(cond.polygon)).contains_points(pts, radius=0.0)
            # nor where another 0-level label already sits (the 0 V
            # equipotential and the 0 % H line coincide in a homogeneous
            # dielectric)
            for px, py in self._zero_label_spots:
                ok &= np.hypot((pts[:, 0] - px) / (x1 - x0), (pts[:, 1] - py) / (y1 - y0)) > 0.12
            if np.any(ok):
                pts = pts[ok]
                # the point farthest from the driven conductors: clear of
                # the crowd of lines and labels around them
                cs_ = np.array([np.mean(np.asarray(geo.conductors[i].polygon), axis=0)
                                for i in geo.signal_indices()])
                d = np.min(np.hypot((pts[:, None, 0] - cs_[None, :, 0]) / (x1 - x0),
                                    (pts[:, None, 1] - cs_[None, :, 1]) / (y1 - y0)), axis=1)
                spot = tuple(pts[np.argmax(d)])
                labels = ax.clabel(c0, fmt=fmt, fontsize=7, inline=True, manual=[spot])
                self._field_artists.extend(labels or [])
                self._zero_label_spots.append(spot)

    def _draw_field_overlay(self):
        """Equipotential contours, E-field arrows and/or H-field lines over
        the current view of the drawn geometry, from one electrostatic BEM
        solve with the chosen excitation (plus one air-filled solve for the
        H lines; both cached per geometry, so only the grids are
        re-evaluated when you zoom/pan)."""
        geo = self.last_geo
        if geo is None:
            return
        ax = self.ax
        try:
            self.config(cursor="watch")
            self.update_idletasks()
            # the dielectric-filled solve is only needed for equipotentials /
            # E arrows (H lines alone use just the air-filled one)
            cmap_mode = self.colour_map_var.get()
            fs = (self._field_solution(geo)[0]
                  if self.show_equipot_var.get() or self.show_efield_var.get()
                  or cmap_mode != COLOUR_MAPS[0] else None)
            (x0, x1), (y0, y1) = self._current_view()
            w, h = x1 - x0, y1 - y0
            msgs = []
            legend = []

            def contour_grid(sol):
                nx = 110
                ny = int(np.clip(round(nx * h / w), 30, 110))
                X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
                phi, _ = sol.potential(np.c_[X.ravel(), Y.ravel()])
                return X, Y, np.ma.masked_invalid(phi.reshape(X.shape))

            self._zero_label_spots = []
            n_lines = self._n_lines() or self._lines_used
            self._lines_used = n_lines
            if cmap_mode != COLOUR_MAPS[0]:
                msgs.append(self._draw_colour_map(fs, cmap_mode, geo))
            if self.show_equipot_var.get():
                X, Y, Z = contour_grid(fs)
                levels, step = self._contour_levels(fs, n_lines)
                if levels:
                    vfmt = (lambda v: f"{round(v, 9):.4g} V")
                    # white over a colour map (navy is lost on its dark colours)
                    eq_col = "#1a237e" if cmap_mode == COLOUR_MAPS[0] else "#ffffff"
                    cs = ax.contour(X, Y, Z, levels=levels, colors=eq_col,
                                    linewidths=0.8, zorder=2.5)
                    self._field_artists.append(cs)
                    labels = ax.clabel(cs, self._label_every(cs.levels, n_lines),
                                       fmt=vfmt, fontsize=7, inline=True)
                    self._field_artists.extend(labels or [])
                    cv = list(fs.voltages.values())
                    if min(cv) < 0 < max(cv):
                        self._draw_zero_level(ax, X, Y, Z, eq_col, 0.8,
                                              lambda v: "0 V", geo)
                    msgs.append(f"{n_lines} equipotential(s) per conductor, every "
                                f"{step:.4g} V")
                    legend.append(("Equipotential (V)", dict(
                        color="#1a237e" if eq_col == "#ffffff" else eq_col, lw=0.8)))
            if self.show_hfield_var.get():
                # H lines = contours of A_z, which is proportional to the
                # air-filled potential (see bem_core.solve_field): solid
                # green, equal flux between neighbouring lines, labelled
                # with flux fractions (see _flux_fraction_label)
                fs0, _ = self._field_solution(geo, vacuum=True)
                X, Y, Z = contour_grid(fs0)
                levels, _ = self._contour_levels(fs0, n_lines)
                fmt = self._flux_fraction_label(fs0)
                if levels:
                    hs = ax.contour(X, Y, Z, levels=levels, colors="#2e7d32",
                                    linewidths=0.9, linestyles="solid", zorder=2.55)
                    self._field_artists.append(hs)
                    labels = ax.clabel(hs, self._label_every(hs.levels, n_lines), fmt=fmt,
                                       fontsize=7, inline=True)
                    self._field_artists.extend(labels or [])
                    cv = list(fs0.voltages.values())
                    if min(cv) < 0 < max(cv):
                        self._draw_zero_level(ax, X, Y, Z, "#2e7d32", 0.9, fmt, geo)
                    msgs.append("H lines: equal magnetic flux between neighbours (closer = "
                                "stronger H); a line's % = share of the conductor-to-ground "
                                "flux passing between that line and ground")
                    legend.append(("H-field line (% of flux)", dict(color="#2e7d32", lw=0.9)))
            if self.show_efield_var.get():
                nx = 30
                ny = int(np.clip(round(nx * h / w), 8, 30))
                xs = np.linspace(x0, x1, nx + 2)[1:-1]
                ys = np.linspace(y0, y1, ny + 2)[1:-1]
                X, Y = np.meshgrid(xs, ys)
                Ex, Ey, region = fs.efield(np.c_[X.ravel(), Y.ravel()])
                mag = np.hypot(Ex, Ey)
                ok = (region >= 0) & np.isfinite(mag) & (mag > 0)
                if np.any(ok):
                    # hide negligible field (e.g. the leakage around the edges
                    # of a finite ground plane, ~1e-4 of the field at the trace)
                    ok &= mag >= 1e-3 * mag[ok].max()
                    u, v = Ex[ok] / mag[ok], Ey[ok] / mag[ok]
                    lo, hi = float(mag[ok].min()), float(mag[ok].max())
                    norm = LogNorm(vmin=lo, vmax=hi if hi > lo else lo * 1.0001)
                    q = ax.quiver(X.ravel()[ok], Y.ravel()[ok], u, v, mag[ok], cmap="plasma",
                                  norm=norm, angles="xy", pivot="middle", scale=nx * 1.15,
                                  scale_units="width", width=0.0028, zorder=2.6)
                    self._field_artists.append(q)
                    self._field_artists.append(self._add_field_key(q))
                    msgs.append(f"E arrows show direction, colour = |E| (see key; up to "
                                f"{hi:.3g} V/m in view; arrows below 0.1% of that are hidden)")
            if self.show_hfield_var.get() and legend:
                # name the line styles once H lines join the plot (with only
                # labelled equipotentials there is nothing to tell apart)
                handles = [Line2D([], [], **kw) for _, kw in legend]
                leg = ax.legend(handles, [t for t, _ in legend], loc="upper left",
                                fontsize=7, framealpha=0.88, handlelength=1.8)
                leg.set_zorder(6)
                self._field_artists.append(leg)
            self._field_view = self._current_view()
            self.canvas.draw_idle()
            self._field_msg = (f"Field for {self.excitation_var.get()}: " + "; ".join(msgs) + "."
                               if msgs else "")
            if msgs:
                self._set_status(self._field_msg)
        except Exception as e:           # never let the overlay break the GUI
            traceback.print_exc()
            self._set_status(f"Could not compute the field overlay: {e}", error=True)
        finally:
            self.config(cursor="")

    def _field_label(self, key):
        return self.param_label_widgets.get(key, (None, key))[1]

    def on_preview(self):
        """Rebuild and redraw the cross-section from the current inputs.
        Called automatically (see _on_input_changed); never pops up a
        dialog -- a half-typed number or an impossible geometry is reported
        in the status line and the last good drawing stays up."""
        fields = [(self._field_label(k), v) for k, (v, _) in self.param_vars.items()]
        fields += [("Er1 (relative permittivity)", self.er_var),
                   ("tan(delta) (loss tangent)", self.tand_var)]
        for label, var in fields:
            try:
                var.get()
            except tk.TclError:
                self._set_status(f"Waiting for a valid number in \"{label}\" "
                                 f"-- drawing not updated.", error=True)
                return False
        try:
            geo = self._build_current_geometry()
        except (tk.TclError, ValueError, ZeroDivisionError) as e:
            self._set_status(f"Cannot draw this geometry: {e}", error=True)
            return False
        except Exception as e:          # unexpected: keep the GUI alive
            traceback.print_exc()
            self._set_status(f"Cannot draw this geometry: {e}", error=True)
            return False
        self.last_geo = geo
        self._draw_geometry(geo)
        note = getattr(geo, "trace_width_note", None)
        msg = (f"{self.preset_var.get()}: {geo.num_conductors()} conductors, "
               f"{geo.num_regions()} region(s), {len(geo.segments)} boundary segments. "
               f"Press Solve to compute RLGC.")
        if note:
            msg = f"Note: {note}\n" + msg
        if self._field_overlay_on() and self._field_msg:
            msg += "\n" + self._field_msg
        self._set_status(msg)
        return True

    def _inputs_match_last_solve(self):
        if self.last_meta is None:
            return True
        try:
            now = self._snapshot_meta()
        except (tk.TclError, ValueError):
            return False
        return now == self.last_meta

    def _update_stale_flag(self):
        """Mark the results panel when the inputs no longer match what was
        last solved (and clear it again if they're edited back)."""
        if self.last_result is None or self._inputs_match_last_solve():
            self.stale_var.set("")
            self.derived_lbl.config(foreground=SUMMARY_FG)
        else:
            self.stale_var.set("-- inputs changed since this Solve; press Solve to update")
            self.derived_lbl.config(foreground="#9a9a9a")   # old Z0 etc.: greyed out

    def on_solve(self):
        try:
            self.solve_btn.config(state="disabled")
            self.status_var.set("Building geometry & mesh...")
            self.update_idletasks()
            self._cancel_pending_preview()
            geo = self._build_current_geometry()
            meta = self._snapshot_meta()
            self.last_geo = geo
            self._draw_geometry(geo)

            n_seg = len(geo.segments)
            self.status_var.set(f"Solving BEM system ({n_seg} boundary segments)... this can take "
                                 f"a few seconds for fine meshes.")
            self.update_idletasks()

            freq_hz = meta["freq_ghz"] * 1e9
            result = compute_rlgc(geo, freq_hz=freq_hz)
            # only now (solve succeeded) do the inputs describe the shown results
            self.last_meta = meta
            self.last_result = result
            self._show_results(result, geo)
            self.derived_var.set(self._format_derived_summary(result))
            self.save_btn.config(state="normal")
            self.sparam_btn.config(state="normal")
            self._update_stale_flag()
            self._set_status("Solve complete." + (f"\n{self._field_msg}" if
                                                  self._field_overlay_on() and self._field_msg
                                                  else ""))
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Solve error", str(e))
            self.status_var.set("Solve failed -- see error dialog.")
        finally:
            self.solve_btn.config(state="normal")

    # ------------------------------------------------------------
    def _build_report_text(self, res, geo, meta):
        lines = []
        lines.append(f"{APP_NAME} v{APP_VERSION} ({APP_DATE}) -- results")
        lines.append(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}")
        lines.append(f"Geometry preset: {meta['preset']}")
        lines.append(f"Length units: {meta.get('length_unit', 'mm')}")
        lines.append("")
        lines.append("Input parameters:")
        for label, val, unit in meta["param_display"]:
            if unit == "bool":
                lines.append(f"  {label}: {bool(val)}")
            else:
                lines.append(f"  {label}: {val:g} {unit}".rstrip())
        lines.append(f"  Dielectric: {meta['dielectric_name']}  "
                      f"(er={meta['er']:g}, tan_delta={meta['tand']:g})")
        lines.append(f"  Conductor: {meta['conductor_name']}  "
                      f"(sigma={meta['sigma']:g} S/m)")
        lines.append(f"  Surface roughness: {meta.get('roughness', 'none (smooth conductors)')}")
        lines.append(f"  Frequency: {meta['freq_ghz']:g} GHz")
        lines.append("")
        lines.append(f"Conductors (non-ground / ports): {', '.join(res.names)}")
        lines.append(f"Boundary elements: {len(geo.segments)}")
        lines.append("")

        trap_lines = self._trapezoid_report_lines(res, geo, meta.get("length_unit", "mm"))
        if trap_lines:
            lines.extend(trap_lines)
            lines.append("")
        if getattr(geo, "trace_width_note", None):
            lines.append(f"Note: {geo.trace_width_note}")
            lines.append("")

        stack_lines = self._stripline_stack_report_lines(geo, meta.get("length_unit", "mm"))
        if stack_lines:
            lines.extend(stack_lines)
            lines.append("")

        mask_lines = self._soldermask_report_lines(res, geo, meta.get("length_unit", "mm"))
        if mask_lines:
            lines.extend(mask_lines)
            lines.append("")

        def fmt_mat(mat, unit):
            n = mat.shape[0]
            out = []
            for i in range(n):
                row = "  ".join(f"{mat[i,j]:>13.6g}" for j in range(n))
                out.append(row)
            return "\n".join(out) + f"   [{unit}]"

        lines.append("R matrix (series resistance; skin-effect surface current from the BEM "
                     "solve, blended with DC -- see note):")
        lines.append(fmt_mat(res.R, "ohm/m"))
        lines.append("")
        lines.extend(self._conductor_loss_report_lines(res, fmt_mat, meta.get("sigma")))
        lines.append("L matrix (inductance, from vacuum-geometry BEM):")
        lines.append(fmt_mat(res.L, "H/m"))
        lines.append("")
        lines.append("G matrix (dielectric-loss conductance):")
        lines.append(fmt_mat(res.G, "S/m"))
        lines.append("")
        lines.append("C matrix (capacitance):")
        lines.append(fmt_mat(res.C, "F/m"))
        lines.append("")
        lines.append("C0 matrix (vacuum capacitance, used for L):")
        lines.append(fmt_mat(res.C0, "F/m"))
        lines.append("")
        lines.append("Derived (per line, diagonal-based, informational):")
        for i, name in enumerate(res.names):
            lines.append(f"  {name:20s}  Z0~={res.Z0_single[i]:8.3f} ohm   "
                          f"eps_eff={np.real(res.eps_eff[i]):6.4f}   "
                          f"vp={1.0/np.sqrt(res.L[i,i]*res.C[i,i]):.4e} m/s")
        lines.append("")
        if len(res.names) == 2:
            modal = sparams.modal_quantities(res.R, res.L, res.G, res.C, res.freq_hz,
                                             L_int=res.L_int)
            if modal.valid:
                lines.append(sparams.format_modal_summary(modal))
                lines.append("")
        lines.extend(CONDUCTOR_LOSS_NOTE)
        lines.append("L, G, C come from the boundary-element electrostatic solve.")
        return "\n".join(lines)

    @staticmethod
    def _conductor_loss_report_lines(res, fmt_mat, sigma=None):
        """The pieces of R: DC, skin-effect limit (with roughness), internal
        inductance, skin depth."""
        out = []
        if getattr(res, "R_dc", None) is None:
            return out
        f = res.freq_hz
        out.append("  R_dc (DC: 1/(sigma A) per conductor, grounds in parallel as the shared return):")
        out.append(fmt_mat(res.R_dc, "ohm/m"))
        k = f" x roughness factor K = {res.rough_K:.4g}" if res.rough_K is not None else ""
        out.append(f"  R_hf (skin-effect limit at {f / 1e9:g} GHz{k}):")
        out.append(fmt_mat(res.R_hf, "ohm/m"))
        out.append(f"  L_int (internal inductance at {f / 1e9:g} GHz; added to the external L "
                   "below in the lossy quantities):")
        out.append(fmt_mat(res.L_int, "H/m"))
        if sigma:
            delta = 1.0 / np.sqrt(np.pi * max(f, 1e-30) * MU0 * sigma)
            out.append(f"  Skin depth at {f / 1e9:g} GHz: {delta * 1e6:.4g} um "
                       f"(sigma = {sigma:g} S/m)")
        out.append("")
        return out

    def _show_results(self, res, geo):
        self.results_text.delete("1.0", tk.END)
        self.results_text.insert(tk.END, self._build_report_text(res, geo, self.last_meta))

    def on_save_results(self):
        if self.last_result is None or self.last_geo is None or self.last_meta is None:
            messagebox.showinfo("No results", "Run Solve (BEM) first.")
            return
        preset_slug = self.last_meta["preset"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        default_name = f"rlgc_{preset_slug}.txt"
        path = filedialog.asksaveasfilename(
            title="Save RLGC results",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            text = self._build_report_text(self.last_result, self.last_geo, self.last_meta)
            with open(path, "w") as f:
                f.write(text + "\n")
            self.status_var.set(f"Results saved to {path}")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Save error", str(e))

    def on_about(self):
        self._about_dialog = AboutDialog(self)

    def on_parameter_sweep(self):
        """Open the parameter-sweep window (needs no prior Solve: it solves
        every sweep point itself)."""
        self._sweep_dialog = SweepDialog(self)

    def on_monte_carlo(self):
        """Open the Monte Carlo tolerance-analysis window (solves every trial
        itself)."""
        self._mc_dialog = MonteCarloDialog(self)

    def on_generate_sparams(self):
        if self.last_result is None or self.last_geo is None or self.last_meta is None:
            messagebox.showinfo("No results", "Run Solve (BEM) first.")
            return
        SParamDialog(self, self.last_geo, self.last_result, self.last_meta)


# ----------------------------------------------------------------------
# S-parameter dialog: line length + frequency sweep -> S-parameters,
# with Touchstone export. Reuses the already-solved BEM geometry
# (self.last_geo) to evaluate R(f)/L/G(f)/C efficiently across the sweep
# via bem_core.compute_rlgc_vs_freq (one BEM solve, not one per frequency
# point -- see that function's docstring), then sparams.py turns those
# per-unit-length matrices plus a line length into S-parameters.
# ----------------------------------------------------------------------
SPARAM_LENGTH_UNITS = list(sparams.LENGTH_UNITS.keys())
SPARAM_FREQ_UNITS = list(sparams.FREQ_UNITS.keys())


class SParamDialog(tk.Toplevel):
    def __init__(self, parent, geo, base_result, meta):
        super().__init__(parent)
        self.parent_app = parent
        self.geo = geo
        self.base_result = base_result
        self.meta = meta
        self.last_sparam = None     # populated by compute(): (freqs, s, n_ports, names, length_m, z0)

        n = len(base_result.names)
        self.title(f"S-parameters -- {meta['preset']} ({n} signal conductor{'s' if n != 1 else ''}, "
                   f"{2 * n}-port)")
        self.geometry("980x720")
        self.minsize(820, 560)

        self.length_var = tk.DoubleVar(value=10.0)
        self.length_unit_var = tk.StringVar(value="mm")
        f_center = max(meta.get("freq_ghz", 1.0), 0.01)
        self.f_start_var = tk.DoubleVar(value=round(max(f_center / 100.0, 0.001), 6))
        self.f_stop_var = tk.DoubleVar(value=round(f_center * 20.0, 6))
        self.f_unit_var = tk.StringVar(value="GHz")
        self.n_points_var = tk.IntVar(value=201)
        self.sweep_var = tk.StringVar(value="linear")
        self.z0_var = tk.DoubleVar(value=50.0)
        self.fmt_var = tk.StringVar(value="MA")
        self.ts_unit_var = tk.StringVar(value="GHz")

        self._build_layout()
        self.compute()

    # ------------------------------------------------------------
    def _build_layout(self):
        outer = ttk.Frame(self, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(outer)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(outer)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))

        lf = ttk.LabelFrame(left, text="Line length", padding=8)
        lf.pack(fill="x")
        ttk.Label(lf, text="Length").grid(row=0, column=0, sticky="w")
        ttk.Entry(lf, textvariable=self.length_var, width=12).grid(row=0, column=1, sticky="w", padx=(4, 4))
        ttk.Combobox(lf, textvariable=self.length_unit_var, values=SPARAM_LENGTH_UNITS,
                     width=6, state="readonly").grid(row=0, column=2, sticky="w")

        sf = ttk.LabelFrame(left, text="Frequency sweep", padding=8)
        sf.pack(fill="x", pady=(8, 0))
        ttk.Label(sf, text="Start").grid(row=0, column=0, sticky="w")
        ttk.Entry(sf, textvariable=self.f_start_var, width=12).grid(row=0, column=1, sticky="w", padx=(4, 4))
        ttk.Label(sf, text="Stop").grid(row=1, column=0, sticky="w")
        ttk.Entry(sf, textvariable=self.f_stop_var, width=12).grid(row=1, column=1, sticky="w", padx=(4, 4))
        ttk.Combobox(sf, textvariable=self.f_unit_var, values=SPARAM_FREQ_UNITS,
                     width=6, state="readonly").grid(row=0, column=2, rowspan=2, sticky="w")
        ttk.Label(sf, text="Points").grid(row=2, column=0, sticky="w")
        ttk.Entry(sf, textvariable=self.n_points_var, width=12).grid(row=2, column=1, sticky="w", padx=(4, 4))
        spac = ttk.Frame(sf)
        spac.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(spac, text="Spacing:").pack(side="left", padx=(0, 6))
        for txt in ("linear", "log"):
            ttk.Radiobutton(spac, text=txt, value=txt, variable=self.sweep_var).pack(side="left", padx=(0, 8))

        of = ttk.LabelFrame(left, text="Output", padding=8)
        of.pack(fill="x", pady=(8, 0))
        ttk.Label(of, text="Reference Z0 (ohm)").grid(row=0, column=0, sticky="w")
        ttk.Entry(of, textvariable=self.z0_var, width=12).grid(row=0, column=1, sticky="w", padx=(4, 4))
        ttk.Label(of, text="Data format").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(of, textvariable=self.fmt_var, values=["MA", "DB", "RI"], width=6,
                     state="readonly").grid(row=1, column=1, sticky="w", padx=(4, 4), pady=(4, 0))
        ttk.Label(of, text="File freq unit").grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(of, textvariable=self.ts_unit_var, values=SPARAM_FREQ_UNITS, width=6,
                     state="readonly").grid(row=2, column=1, sticky="w", padx=(4, 4), pady=(4, 0))

        btn_frame = ttk.Frame(left, padding=(0, 10))
        btn_frame.pack(fill="x")
        ttk.Button(btn_frame, text="Compute", command=self.compute).pack(fill="x")
        self.export_btn = ttk.Button(btn_frame, text="Export Touchstone...",
                                      command=self.export, state="disabled")
        self.export_btn.pack(fill="x", pady=(6, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.status_var, foreground="#555555", wraplength=260,
                 justify="left").pack(fill="x", pady=(8, 0))

        note = ("R(f)/G(f) follow the same skin-effect/dielectric-loss model used by the "
                "main Solve; L and C are frequency-independent (quasi-TEM).")
        ttk.Label(left, text=note, foreground="#777777", wraplength=260, justify="left",
                  font=("", 8)).pack(fill="x", pady=(8, 0))

        right_paned = ttk.Panedwindow(right, orient=tk.VERTICAL)
        right_paned.pack(fill=tk.BOTH, expand=True)
        plot_frame = ttk.Frame(right_paned)
        info_frame = ttk.Frame(right_paned)
        right_paned.add(plot_frame, weight=3)
        right_paned.add(info_frame, weight=1)

        self.fig = Figure(figsize=(6.4, 4.2))
        self.ax_mag = self.fig.add_subplot(1, 1, 1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        tb = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)   # toolbar first,
        tb.update()                                                              # so the plot is
        tb.pack(side=tk.BOTTOM, fill=tk.X)                                       # what shrinks
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        ttk.Label(info_frame, text="Derived quantities", font=("", 10, "bold")).pack(anchor="w")
        info_text_frame = ttk.Frame(info_frame)
        info_text_frame.pack(fill=tk.BOTH, expand=True)
        self.info_text = tk.Text(info_text_frame, height=8, font=("Courier New", 9), wrap="none")
        info_vsb = ttk.Scrollbar(info_text_frame, orient=tk.VERTICAL, command=self.info_text.yview)
        self.info_text.configure(yscrollcommand=info_vsb.set)
        self.info_text.grid(row=0, column=0, sticky="nsew")
        info_vsb.grid(row=0, column=1, sticky="ns")
        info_text_frame.rowconfigure(0, weight=1)
        info_text_frame.columnconfigure(0, weight=1)

    # ------------------------------------------------------------
    def _parse_inputs(self):
        length = float(self.length_var.get()) * sparams.LENGTH_UNITS[self.length_unit_var.get()]
        if length <= 0:
            raise ValueError("Line length must be greater than zero.")
        fu = sparams.FREQ_UNITS[self.f_unit_var.get()]
        f_start = float(self.f_start_var.get()) * fu
        f_stop = float(self.f_stop_var.get()) * fu
        n_points = int(self.n_points_var.get())
        log = (self.sweep_var.get() == "log")
        freqs = sparams.make_frequencies(f_start, f_stop, n_points, log=log)
        z0 = float(self.z0_var.get())
        if z0 <= 0:
            raise ValueError("Reference impedance must be greater than zero.")
        return length, freqs, z0

    def compute(self):
        try:
            length_m, freqs, z0 = self._parse_inputs()
            mf = compute_rlgc_vs_freq(self.geo, freqs)
            result = sparams.compute_sparams_from_rlgc(
                mf.freq_hz, mf.R, mf.L, mf.G, mf.C, mf.names, length_m, z0=z0, L_int=mf.L_int)
            self.last_sparam = result
            self._mf = mf
            self._draw(result)
            self._show_info(mf, length_m)
            self.export_btn.config(state="normal")
            self.status_var.set(f"Computed {len(freqs)} points, {freqs[0]:.6g} Hz to {freqs[-1]:.6g} Hz, "
                                 f"{result.n_ports}-port, Z0={z0:g} ohm.")
        except Exception as e:
            traceback.print_exc()
            self.status_var.set(f"Error: {e}")
            messagebox.showerror("S-parameter error", str(e))

    def _draw(self, result):
        f = result.freq_hz
        unit = self.f_unit_var.get()
        x = f / sparams.FREQ_UNITS[unit]
        n = result.n_conductors
        self.ax_mag.clear()

        def db(v):
            return 20.0 * np.log10(np.maximum(np.abs(v), 1e-30))

        for k in range(n):
            label = result.names[k] if n > 1 else result.names[0]
            self.ax_mag.plot(x, db(result.s[:, n + k, k]), lw=1.4,
                             label=f"|S{n + k + 1}{k + 1}| thru ({label})")
            self.ax_mag.plot(x, db(result.s[:, k, k]), lw=1.2, ls="--",
                             label=f"|S{k + 1}{k + 1}| return ({label})")
        self.ax_mag.set_xlabel(f"frequency [{unit}]")
        self.ax_mag.set_ylabel("magnitude [dB]")
        self.ax_mag.set_xscale("log" if (self.sweep_var.get() == "log" and x[0] > 0) else "linear")
        self.ax_mag.grid(True, which="both", alpha=0.3)
        self.ax_mag.legend(loc="best", fontsize=8)
        self.ax_mag.set_title(f"l = {self.length_var.get():g} {self.length_unit_var.get()}, "
                              f"Z0ref = {result.z0:g} ohm, {result.n_ports}-port", fontsize=10)
        self.canvas.draw()

    def _show_info(self, mf, length_m):
        n = len(mf.names)
        mid = len(mf.freq_hz) // 2
        lines = [f"Port order: near-end = ports 1..{n}, far-end = ports {n + 1}..{2 * n} "
                 f"(same conductor order)."]
        for i, nm in enumerate(mf.names):
            lines.append(f"  conductor {i + 1} ({nm}): near-end port {i + 1}, far-end port {n + i + 1}")
        lines.append("")
        for idx, label in ((0, "start"), (mid, "mid"), (len(mf.freq_hz) - 1, "stop")):
            if idx == mid and len(mf.freq_hz) <= 2:
                continue
            lines.append(sparams.derived_summary(mf.R[idx], mf.L, mf.G[idx], mf.C,
                                                  mf.freq_hz[idx], length_m,
                                                  L_int=mf.L_int[idx]))
            lines.append("")
        self.info_text.configure(state="normal")
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", "\n".join(lines))
        self.info_text.configure(state="disabled")

    def export(self):
        if self.last_sparam is None:
            messagebox.showinfo("No results", "Click Compute first.")
            return
        result = self.last_sparam
        ext = sparams.touchstone_extension(result.n_ports)
        preset_slug = self.meta["preset"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        default_name = f"sparams_{preset_slug}{ext}"
        path = filedialog.asksaveasfilename(
            title="Write Touchstone file",
            defaultextension=ext,
            initialfile=default_name,
            filetypes=[(f"Touchstone {result.n_ports}-port", f"*{ext}"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            model_label = (f"BEM solve: preset={self.meta['preset']}, "
                           f"dielectric={self.meta.get('dielectric_name', '?')} "
                           f"(er={self.meta.get('er', float('nan')):g}, "
                           f"tand={self.meta.get('tand', float('nan')):g}), "
                           f"conductor={self.meta.get('conductor_name', '?')} "
                           f"(sigma={self.meta.get('sigma', float('nan')):g} S/m), "
                           f"roughness={self.meta.get('roughness', 'none')}")
            comments = sparams.model_comments(result, model_label, self.sweep_var.get())
            sparams.write_touchstone(path, result.freq_hz, result.s, z0=result.z0,
                                     freq_unit=self.ts_unit_var.get(), fmt=self.fmt_var.get(),
                                     comments=comments)
            self.status_var.set(f"Touchstone written to {path}")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Export error", str(e))


# ----------------------------------------------------------------------
# Parameter sweep: vary one input over a range, re-solve at every point,
# and plot any derived output against it (Z0, eps_eff, loss, R/L/G/C, or
# the even/odd-mode quantities of a coupled pair).
# ----------------------------------------------------------------------

_NEPER_TO_DB = 20.0 * np.log10(np.e)      # 8.686 dB per neper

# (key, label, unit shown on the plot/CSV, multiplier from SI to that unit)
SWEEP_OUTPUTS_SINGLE = [
    ("re_z0", "Re(Z0)", "ohm", 1.0),
    ("im_z0", "Im(Z0)", "ohm", 1.0),
    ("z0_ll", "Z0 lossless, sqrt(L/C)", "ohm", 1.0),
    ("eps_eff", "Effective permittivity", "", 1.0),
    ("loss", "Loss", "dB/m", 1.0),
    ("loss_c", "Conductor loss (low-loss approx.)", "dB/m", 1.0),
    ("loss_d", "Dielectric loss (low-loss approx.)", "dB/m", 1.0),
    ("delay", "Propagation delay", "ps/m", 1e12),
    ("R", "R", "ohm/m", 1.0),
    ("L", "L", "nH/m", 1e9),
    ("C", "C", "pF/m", 1e12),
    ("G", "G", "mS/m", 1e3),
]
SWEEP_OUTPUTS_COUPLED = [
    ("re_zdiff", "Re(Z_diff), differential", "ohm", 1.0),
    ("im_zdiff", "Im(Z_diff), differential", "ohm", 1.0),
    ("re_zcomm", "Re(Z_common), common-mode", "ohm", 1.0),
    ("im_zcomm", "Im(Z_common), common-mode", "ohm", 1.0),
    ("z0_odd", "Z0 odd-mode, lossless", "ohm", 1.0),
    ("z0_even", "Z0 even-mode, lossless", "ohm", 1.0),
    ("eps_odd", "Effective permittivity, odd mode", "", 1.0),
    ("eps_even", "Effective permittivity, even mode", "", 1.0),
    ("loss_odd", "Loss, odd (differential) mode", "dB/m", 1.0),
    ("loss_even", "Loss, even (common) mode", "dB/m", 1.0),
    ("re_z0", "Re(Z0), single-ended line 1", "ohm", 1.0),
    ("R", "R11 (self)", "ohm/m", 1.0),
    ("L", "L11 (self)", "nH/m", 1e9),
    ("L12", "L12 (mutual)", "nH/m", 1e9),
    ("C", "C11 (self)", "pF/m", 1e12),
    ("C12", "C12 (mutual, Maxwell: negative)", "pF/m", 1e12),
    ("G", "G11 (self)", "mS/m", 1e3),
]


# A floating pair (two conductors, no ground: Parallel Wires) is solved as
# ONE differential line (1x1 R, L, G, C -- see
# bem_core._compute_rlgc_floating_pair), so it gets the single-line outputs,
# labelled as the pair quantities they are: its Z0 IS the differential
# (pair) impedance.
SWEEP_OUTPUTS_FLOATING_PAIR = [
    ("re_z0", "Re(Z_diff), pair impedance", "ohm", 1.0),
    ("im_z0", "Im(Z_diff), pair impedance", "ohm", 1.0),
    ("z0_ll", "Z_diff lossless, sqrt(L/C)", "ohm", 1.0),
    ("eps_eff", "Effective permittivity", "", 1.0),
    ("loss", "Loss", "dB/m", 1.0),
    ("loss_c", "Conductor loss (low-loss approx.)", "dB/m", 1.0),
    ("loss_d", "Dielectric loss (low-loss approx.)", "dB/m", 1.0),
    ("delay", "Propagation delay", "ps/m", 1e12),
    ("R", "R (loop: both wires)", "ohm/m", 1.0),
    ("L", "L (loop)", "nH/m", 1e9),
    ("C", "C (wire to wire)", "pF/m", 1e12),
    ("G", "G (wire to wire)", "mS/m", 1e3),
]


def sweep_line_count(geo):
    """(n_lines, floating_pair) of a cross-section, as the solver reports
    it: the number of signal conductors when there is a ground; a floating
    pair (no ground) is solved as one differential line."""
    if not geo.ground_indices():
        return 1, True
    return len(geo.signal_indices()), False


def sweep_output_catalog(n_lines, floating_pair=False):
    """Outputs offered for a cross-section with n_lines lines in the
    solver's result (see sweep_line_count)."""
    if floating_pair:
        return SWEEP_OUTPUTS_FLOATING_PAIR
    return SWEEP_OUTPUTS_COUPLED if n_lines == 2 else SWEEP_OUTPUTS_SINGLE


def sweep_output_values(R, L, G, C, C0, freq_hz, L_int=None):
    """Every output in sweep_output_catalog() for one solved cross-section
    at one frequency (R, L, G, C, C0: (n, n) matrices, SI units). Values
    are in SI; the catalog's multiplier converts them for display. Z0 /
    loss are the exact lossy-line values, sqrt((R+jwL)/(G+jwC)) and
    20*log10(e)*Re(gamma); the conductor/dielectric split uses the usual
    low-loss approximations R/(2 Z0) and G Z0/2. L is the external
    inductance (Z0 lossless, delay); the internal inductance L_int, if
    given, joins it in the lossy quantities (Z0, loss, Z_diff ...)."""
    R, L, G, C, C0 = (np.atleast_2d(np.asarray(m, dtype=float)) for m in (R, L, G, C, C0))
    Li = np.zeros_like(L) if L_int is None else np.atleast_2d(np.asarray(L_int, dtype=float))
    w = 2.0 * np.pi * freq_hz
    n = R.shape[0]
    out = {}
    z = R[0, 0] + 1j * w * (L[0, 0] + Li[0, 0])
    y = G[0, 0] + 1j * w * C[0, 0]
    zc = np.sqrt(z / y)
    if zc.real < 0:
        zc = -zc
    gamma = np.sqrt(z * y)
    if gamma.real < 0:
        gamma = -gamma
    z0_ll = float(np.sqrt(L[0, 0] / C[0, 0]))
    out.update(re_z0=zc.real, im_z0=zc.imag, z0_ll=z0_ll, eps_eff=C[0, 0] / C0[0, 0],
               loss=_NEPER_TO_DB * gamma.real,
               loss_c=_NEPER_TO_DB * R[0, 0] / (2.0 * z0_ll),
               loss_d=_NEPER_TO_DB * G[0, 0] * z0_ll / 2.0,
               delay=float(np.sqrt(L[0, 0] * C[0, 0])),
               R=R[0, 0], L=L[0, 0], C=C[0, 0], G=G[0, 0])
    if n == 2:
        out.update(L12=L[0, 1], C12=C[0, 1])
        modal = sparams.modal_quantities(R, L, G, C, freq_hz, L_int=Li)
        if modal.valid:
            out.update(re_zdiff=modal.Z_diff[0].real, im_zdiff=modal.Z_diff[0].imag,
                       re_zcomm=modal.Z_common[0].real, im_zcomm=modal.Z_common[0].imag,
                       z0_odd=modal.Z0_odd, z0_even=modal.Z0_even,
                       eps_odd=(C[0, 0] - C[0, 1]) / (C0[0, 0] - C0[0, 1]),
                       eps_even=(C[0, 0] + C[0, 1]) / (C0[0, 0] + C0[0, 1]),
                       loss_odd=_NEPER_TO_DB * modal.gamma_odd[0].real,
                       loss_even=_NEPER_TO_DB * modal.gamma_even[0].real)
        else:   # not a mirror-symmetric pair: even/odd modes undefined
            for k, *_ in SWEEP_OUTPUTS_COUPLED:
                out.setdefault(k, float("nan"))
    return out


def sweep_parameter_catalog(preset, length_unit, rough_model=None):
    """Parameters that can be swept for a preset: its numeric geometry
    fields (plus a combined top-&-bottom trace width), then the materials,
    the surface-roughness parameters of rough_model (the main window's
    roughness model; none for "None") and the frequency. Each entry:
    dict(key, label, unit, to_si, kind, log) -- `unit`/`to_si` describe how
    values are entered/plotted."""
    lu = UNIT_SCALES.get(length_unit, MM)
    specs = GEOM_PARAMS[preset]
    keys = [k for k, *_ in specs]
    out = []
    if "w_t" in keys and "w_b" in keys:
        each = " (each)" if "(each)" in dict((k, l) for k, l, *_ in specs)["w_t"] else ""
        out.append(dict(key="w_both", label=f"Trace width, top & bottom W2 & W1{each}", unit=length_unit,
                        to_si=lu, kind="width_both", log=False))
    for key, label, default, scale, unit in specs:
        if unit == "bool":
            continue
        if scale == LEN:
            out.append(dict(key=key, label=label, unit=length_unit, to_si=lu, kind="geom", log=False))
        else:
            out.append(dict(key=key, label=label, unit="", to_si=float(scale), kind="geom",
                            log=False, integer=(key == "mesh_density")))
    out += [dict(key="er", label="Permittivity Er1 (main dielectric)", unit="", to_si=1.0,
                 kind="er", log=False),
            dict(key="tand", label="Loss tangent (main dielectric)", unit="", to_si=1.0,
                 kind="tand", log=False),
            dict(key="sigma", label="Conductivity sigma", unit="S/m", to_si=1.0,
                 kind="sigma", log=True)]
    for key in ROUGH_MODEL_KEYS.get(rough_model, ()):
        spec = dict(ROUGH_PARAM_SPECS[key])
        if key == "rough_rq":
            spec["label"] = f"Roughness Rq ({rough_model})"
        out.append(spec)
    out.append(dict(key="freq", label="Frequency", unit="GHz", to_si=1e9, kind="freq", log=True))
    return out


def target_search(lo, hi, target, log=False, ftol_rel=1e-5, xtol_rel=1e-7,
                  max_evals=40, scan_points=8):
    """Find x in [lo, hi] where output(x) == target, as a generator so the
    caller can do the (slow) evaluations one at a time between GUI events:

        gen = target_search(lo, hi, target)
        x = next(gen)
        while True:
            try:
                x = gen.send(output_at(x))      # None if x is infeasible
            except StopIteration as done:
                result = done.value; break

    1. Bracket: evaluate both ends; if the output doesn't cross the target
       between them, scan up to `scan_points` interior points (log-spaced if
       `log`) looking for a crossing -- this also copes with outputs that
       aren't monotonic and with ranges whose ends are infeasible.
    2. Refine the bracket with Brent's method (inverse quadratic /
       secant steps, falling back to bisection, so the root always stays
       bracketed -- typically a handful of solves), working in log(x) when
       `log` is set; a step that lands on an infeasible point retries the
       bracket middle. Stops when |output - target| <= ftol_rel*|target|
       or the bracket is narrower than xtol_rel (relative).

    Returns dict(status, x, value, n_evals, message, evals, multiple):
    status 'found', 'not_bracketed' (target outside the outputs reached;
    x/value are then the closest point found), or 'max_evals'."""
    if not hi > lo:
        raise ValueError("Max must be greater than Min")
    if log and lo <= 0:
        raise ValueError("Log spacing needs Min > 0")
    scale = abs(target) if target != 0 else 1.0
    ftol = ftol_rel * scale
    evals = []                       # (x, value or None) in evaluation order

    def g(v):
        return None if v is None else v - target

    def result(status, x, v, msg, multiple=False):
        return dict(status=status, x=x, value=v, n_evals=len(evals), message=msg,
                    evals=evals, multiple=multiple)

    def best():
        ok = [(x, v) for x, v in evals if v is not None]
        return min(ok, key=lambda e: abs(e[1] - target)) if ok else (None, None)

    def brackets():
        ok = sorted((x, v) for x, v in evals if v is not None)
        out = []
        for (x0, v0), (x1, v1) in zip(ok[:-1], ok[1:]):
            if (v0 - target) * (v1 - target) <= 0:
                out.append(((x0, v0), (x1, v1)))
        return out

    # ---- 1. bracket -----------------------------------------------------
    for x in (lo, hi):
        v = yield x
        evals.append((x, v))
        if v is not None and abs(v - target) <= ftol:
            return result("found", x, v, "Target met at the end of the range.")
    if not brackets():
        grid = (np.geomspace(lo, hi, scan_points + 2) if log
                else np.linspace(lo, hi, scan_points + 2))[1:-1]
        # visit the interior points coarse-to-fine (middle first) so a
        # crossing is usually found early
        order = sorted(range(len(grid)), key=lambda i: abs(i - (len(grid) - 1) / 2))
        for i in order:
            x = float(grid[i])
            v = yield x
            evals.append((x, v))
            if v is not None and abs(v - target) <= ftol:
                return result("found", x, v, "Target met.")
            if brackets():
                break
    br = brackets()
    if not br:
        bx, bv = best()
        if bx is None:
            return result("not_bracketed", None, None,
                          "No point in the range could be solved (impossible geometry).")
        vals = [v for _, v in evals if v is not None]
        return result("not_bracketed", bx, bv,
                      f"The target is not reached within this range: the output only spans "
                      f"{min(vals):.6g} to {max(vals):.6g}. Widen Min/Max (closest point "
                      f"shown).")
    multiple = len(br) > 1
    (xa, va), (xb, vb) = br[0]

    # ---- 2. refine (Brent's method, in log(x) if log spacing) -----------
    to_u = (lambda x: float(np.log(x))) if log else (lambda x: float(x))
    to_x = (lambda u: float(np.exp(u))) if log else (lambda u: float(u))
    utol = xtol_rel if log else xtol_rel * max(abs(lo), abs(hi))
    a, b = to_u(xa), to_u(xb)
    fa, fb = va - target, vb - target
    c, fc = b, fb
    d = e = b - a
    eps = np.finfo(float).eps
    while len(evals) < max_evals:
        if (fb > 0) == (fc > 0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2 * eps * abs(b) + 0.5 * utol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0:
            break
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:                                   # secant
                p, q = 2 * xm * s, 1 - s
            else:                                        # inverse quadratic
                q, r = fa / fc, fb / fc
                p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)
            if p > 0:
                q = -q
            p = abs(p)
            if 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = xm                               # bisection
        else:
            d = e = xm
        a, fa = b, fb
        b = b + d if abs(d) > tol1 else b + (tol1 if xm > 0 else -tol1)
        v = yield to_x(b)
        evals.append((to_x(b), v))
        if v is None:                                    # infeasible inside the bracket:
            b = 0.5 * (a + c)                            # fall back to the bracket middle
            v = yield to_x(b)
            evals.append((to_x(b), v))
            if v is None:
                bx, bv = best()
                return result("max_evals", bx, bv, "Part of the bracket can't be solved "
                              "(impossible geometry); closest point shown.", multiple)
        fb = v - target
        if abs(fb) <= ftol:
            return result("found", to_x(b), v, "Target met.", multiple)
    bx, bv = best()
    if abs(bv - target) <= ftol:
        return result("found", bx, bv, "Target met.", multiple)
    if len(evals) < max_evals:
        return result("found", bx, bv, "Converged in x; the output changes in a small step "
                      "here (the mesh changes with the dimension), so this is as close as it "
                      "gets.", multiple)
    return result("max_evals", bx, bv, "Stopped after the maximum number of solves; closest "
                  "point shown.", multiple)


class SweepDialog(tk.Toplevel):
    """Parameter sweep window: pick a parameter, a range and a number of
    points; every point is a full geometry build + BEM solve using the main
    window's other inputs as they were when Run was pressed (a frequency
    sweep needs only one solve, via compute_rlgc_vs_freq). All outputs are
    kept for every point, so switching the plotted output is instant, and
    the whole table can be exported as CSV."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Parameter sweep")
        self.geometry("1000x640")
        self.minsize(820, 520)
        self.param_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.min_var = tk.StringVar()
        self.max_var = tk.StringVar()
        self.points_var = tk.StringVar(value="10")
        self.freq_var = tk.StringVar(value=f"{float(app.freq_var.get()):g}")
        self.log_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="")
        self.results = None          # dict(param, xs, rows, errors, n_lines, context)
        self.search = None           # target search state / result (see find_target)
        self._job = None
        self._stop = False
        self._build_layout()
        self._load_preset()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ---------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Parameter").grid(row=0, column=0, sticky="w")
        self.param_combo = ttk.Combobox(top, textvariable=self.param_var, state="readonly", width=42)
        self.param_combo.grid(row=1, column=0, sticky="w", padx=(0, 10))
        self.param_combo.bind("<<ComboboxSelected>>", lambda e: self._on_param_change())
        ttk.Label(top, text="Output").grid(row=0, column=1, sticky="w")
        self.output_combo = ttk.Combobox(top, textvariable=self.output_var, state="readonly", width=40)
        self.output_combo.grid(row=1, column=1, sticky="w")
        self.output_combo.bind("<<ComboboxSelected>>", lambda e: self._on_output_change())

        rng = ttk.Frame(self, padding=(8, 0, 8, 8))
        rng.pack(fill="x")
        self.min_lbl = ttk.Label(rng, text="Min")
        self.min_lbl.grid(row=0, column=0, sticky="w")
        ttk.Entry(rng, textvariable=self.min_var, width=12).grid(row=1, column=0, sticky="w", padx=(0, 10))
        self.max_lbl = ttk.Label(rng, text="Max")
        self.max_lbl.grid(row=0, column=1, sticky="w")
        ttk.Entry(rng, textvariable=self.max_var, width=12).grid(row=1, column=1, sticky="w", padx=(0, 10))
        ttk.Label(rng, text="Points").grid(row=0, column=2, sticky="w")
        ttk.Entry(rng, textvariable=self.points_var, width=7).grid(row=1, column=2, sticky="w", padx=(0, 10))
        self.freq_lbl = ttk.Label(rng, text="Frequency (GHz)")
        self.freq_lbl.grid(row=0, column=3, sticky="w")
        self.freq_entry = ttk.Entry(rng, textvariable=self.freq_var, width=10)
        self.freq_entry.grid(row=1, column=3, sticky="w", padx=(0, 10))
        ttk.Checkbutton(rng, text="Log spacing", variable=self.log_var,
                        command=self._replot).grid(row=1, column=4, sticky="w", padx=(0, 14))
        self.run_btn = ttk.Button(rng, text="Run sweep", command=self.run)
        self.run_btn.grid(row=1, column=5, sticky="w", padx=(0, 6))
        self.stop_btn = ttk.Button(rng, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=1, column=6, sticky="w", padx=(0, 6))
        self.csv_btn = ttk.Button(rng, text="Export CSV...", command=self.export_csv, state="disabled")
        self.csv_btn.grid(row=1, column=7, sticky="w")

        tgt = ttk.Frame(self, padding=(8, 0, 8, 6))
        tgt.pack(fill="x")
        ttk.Label(tgt, text="Target for the selected output:").pack(side="left")
        self.target_var = tk.StringVar(value="50")
        ttk.Entry(tgt, textvariable=self.target_var, width=10).pack(side="left", padx=(6, 2))
        self.target_unit_lbl = ttk.Label(tgt, text="")
        self.target_unit_lbl.pack(side="left", padx=(0, 10))
        self.find_btn = ttk.Button(tgt, text="Find parameter value", command=self.find_target)
        self.find_btn.pack(side="left", padx=(0, 6))
        self.apply_btn = ttk.Button(tgt, text="Apply to main window", command=self.apply_target,
                                    state="disabled")
        self.apply_btn.pack(side="left")
        ttk.Label(tgt, text="(searches between Min and Max)", foreground="#777777").pack(
            side="left", padx=(10, 0))

        ttk.Label(self, text="Each point re-solves the cross-section with every other input "
                             "taken from the main window when Run is pressed (a frequency sweep "
                             "needs only one solve). Points whose geometry is impossible are "
                             "skipped. Switching Output re-plots without re-solving.",
                  foreground="#777777", font=("", 8), padding=(8, 0), wraplength=950,
                  justify="left").pack(fill="x")
        self.status_lbl = ttk.Label(self, textvariable=self.status_var, foreground="#555555",
                                    padding=(8, 2), wraplength=950, justify="left")
        self.status_lbl.pack(fill="x")

        plot_frame = ttk.Frame(self, padding=8)
        plot_frame.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(7, 4))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        tb = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)   # toolbar first,
        tb.update()                                                              # so the plot is
        tb.pack(side="bottom", fill="x")                                         # what shrinks
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def _set_status(self, text, error=False):
        self.status_var.set(text)
        self.status_lbl.config(foreground="#b00020" if error else "#555555")

    # -- parameter / output lists ---------------------------------------
    def _load_preset(self):
        """(Re)build the parameter and output lists for the main window's
        current preset."""
        self.preset = self.app.preset_var.get()
        self.length_unit = self.app.length_unit_var.get()
        self.rough_model = self.app.rough_model_var.get()
        self.params = sweep_parameter_catalog(self.preset, self.length_unit, self.rough_model)
        self.param_combo["values"] = [p["label"] for p in self.params]
        self.param_var.set(self.params[0]["label"])
        try:
            n, floating = sweep_line_count(
                build_geometry(self.preset, self.app._collect_vals(), 1.0, 0.0, 1.0))
        except Exception:
            n, floating = (2 if "Coupled" in self.preset else 1), self.preset in (
                "Parallel Wires", "Twin-Lead")
        self.n_lines = n
        self.floating_pair = floating
        self.outputs = sweep_output_catalog(n, floating)
        self.output_combo["values"] = [self._output_title(o) for o in self.outputs]
        self.output_var.set(self._output_title(self.outputs[0]))
        self.target_unit_lbl.config(text=self.outputs[0][2])
        self.target_var.set("100" if n == 2 or floating else "50")   # Z_diff / Z0 targets
        self.search = None
        self.apply_btn.config(state="disabled")
        self.title(f"Parameter sweep -- {self.preset}")
        self._on_param_change()

    @staticmethod
    def _output_title(o):
        return f"{o[1]} ({o[2]})" if o[2] else o[1]

    def _param(self):
        return next(p for p in self.params if p["label"] == self.param_var.get())

    def _current_value(self, p):
        """The parameter's present value in the main window, in its own
        display unit."""
        a = self.app
        if p["kind"] == "width_both":
            return a.param_vars["w_t"][0].get()
        if p["kind"] == "geom":
            return a.param_vars[p["key"]][0].get()
        if p["kind"] == "er":
            return a.er_var.get()
        if p["kind"] == "tand":
            return a.tand_var.get()
        if p["kind"] == "sigma":
            return a.sigma_var.get()
        if p["kind"] == "rough":
            return float(a._rough_param_vars()[p["key"]].get())
        return a.freq_var.get()

    def _on_param_change(self):
        p = self._param()
        u = f" ({p['unit']})" if p["unit"] else ""
        self.min_lbl.config(text=f"Min{u}")
        self.max_lbl.config(text=f"Max{u}")
        is_freq = p["kind"] == "freq"
        self.freq_entry.config(state="disabled" if is_freq else "normal")
        self.log_var.set(p["log"])
        try:
            v = float(self._current_value(p))
        except (tk.TclError, ValueError):
            v = 0.0
        if is_freq:
            lo, hi = max(v / 10.0, 0.01), max(v * 10.0, 0.1)
        elif p["kind"] == "sigma":
            lo, hi = v / 10.0, v
        elif p.get("integer"):
            lo, hi = max(1, round(v / 2)), max(2, round(v * 2))
        elif p["kind"] == "er" and v > 0:
            lo, hi = max(1.0, v / 2), v * 2
        elif v > 0:
            lo, hi = v / 2.0, v * 2.0
        else:
            lo, hi = 0.0, 0.0
        self.min_var.set(f"{lo:.6g}")
        self.max_var.set(f"{hi:.6g}")
        if v == 0 and not is_freq:
            self._set_status(f"\"{p['label']}\" is 0 in the main window -- enter a Min/Max range.")
        else:
            self._set_status("")

    # -- running --------------------------------------------------------
    def _sweep_values(self, p):
        lo, hi = float(self.min_var.get()), float(self.max_var.get())
        n = int(float(self.points_var.get()))
        if n < 2:
            raise ValueError("Use at least 2 points")
        if n > 500:
            raise ValueError("At most 500 points")
        if hi == lo:
            raise ValueError("Min and Max must differ")
        if self.log_var.get():
            if lo <= 0 or hi <= 0:
                raise ValueError("Log spacing needs Min and Max > 0")
            xs = np.geomspace(lo, hi, n)
        else:
            xs = np.linspace(lo, hi, n)
        if p.get("integer"):
            xs = np.unique(np.round(xs).astype(int)).astype(float)
            if np.any(xs < 1):
                raise ValueError("Mesh density must be >= 1")
        return xs

    def _preset_still_current(self, what):
        if (self.app.preset_var.get() != self.preset
                or self.app.length_unit_var.get() != self.length_unit
                or self.app.rough_model_var.get() != self.rough_model):
            self._load_preset()
            self._set_status("The main window's preset, length unit or roughness model changed, "
                             f"so the parameter list was refreshed -- check the parameter and "
                             f"range, then {what} again.", error=True)
            return False
        return True

    def _snapshot_context(self, p):
        """The main window's inputs (SI) at the moment a sweep/search starts."""
        f_fixed = None if p["kind"] == "freq" else float(self.freq_var.get()) * 1e9
        if f_fixed is not None and f_fixed <= 0:
            raise ValueError("Frequency must be > 0")
        return dict(vals=self.app._collect_vals_with_roughness(), er=float(self.app.er_var.get()),
                    tand=float(self.app.tand_var.get()), sigma=float(self.app.sigma_var.get()),
                    f_fixed=f_fixed, length_unit=self.length_unit,
                    roughness=self.app._roughness())

    @staticmethod
    def _inputs_for(p, c, x):
        """(vals, er, tand, sigma, f) with parameter p set to x (display unit)."""
        vals = dict(c["vals"])
        er, tand, sigma, f = c["er"], c["tand"], c["sigma"], c["f_fixed"]
        si = x * p["to_si"]
        if p["kind"] == "width_both":
            vals["w_t"] = vals["w_b"] = si
        elif p["kind"] in ("geom", "rough"):
            vals[p["key"]] = si
        elif p["kind"] == "er":
            er = si
        elif p["kind"] == "tand":
            tand = si
        elif p["kind"] == "sigma":
            sigma = si
        elif p["kind"] == "freq":
            f = si
        return vals, er, tand, sigma, f

    def _solve_point(self, preset, p, c, x):
        """All outputs (SI) at parameter value x; raises ValueError etc. for
        an impossible geometry."""
        vals, er, tand, sigma, f = self._inputs_for(p, c, x)
        geo = build_geometry(preset, vals, er, tand, sigma, roughness=c.get("roughness"))
        res = compute_rlgc(geo, freq_hz=f)
        return sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f, L_int=res.L_int)

    def _set_busy(self, busy):
        st = "disabled" if busy else "normal"
        self.run_btn.config(state=st)
        self.find_btn.config(state=st)
        self.stop_btn.config(state="normal" if busy else "disabled")

    def run(self):
        if self._job is not None:
            return
        if not self._preset_still_current("Run"):
            return
        p = self._param()
        try:
            xs = self._sweep_values(p)
            ctx = self._snapshot_context(p)
        except (tk.TclError, ValueError) as e:
            self._set_status(f"Cannot run: {e}", error=True)
            return
        self.search = None
        self.apply_btn.config(state="disabled")
        self.results = dict(param=p, xs=xs, rows=[None] * len(xs), errors={},
                            n_lines=self.n_lines, preset=self.preset, context=ctx)
        self._stop = False
        self._set_busy(True)
        self.csv_btn.config(state="disabled")
        if p["kind"] == "freq":
            self._run_frequency_sweep()
        else:
            self._job = self.after(10, self._step, 0)

    def _point_inputs(self, x):
        """(vals, er, tand, sigma, f) for one sweep point."""
        r = self.results
        return self._inputs_for(r["param"], r["context"], x)

    def _step(self, i):
        self._job = None
        r = self.results
        if self._stop or i >= len(r["xs"]):
            self._finish()
            return
        vals, er, tand, sigma, f = self._point_inputs(r["xs"][i])
        try:
            geo = build_geometry(r["preset"], vals, er, tand, sigma,
                                 roughness=r["context"].get("roughness"))
            res = compute_rlgc(geo, freq_hz=f)
            r["rows"][i] = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f,
                                               L_int=res.L_int)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            r["errors"][i] = str(e)
        self._set_status(f"Solving point {i + 1} of {len(r['xs'])}...")
        self._replot()
        # short gap between solves so clicks (Stop, Close) get handled
        self._job = self.after(10, self._step, i + 1)

    def _run_frequency_sweep(self):
        """Frequency sweep: geometry, L and C don't change with frequency,
        so one solve gives R(f), G(f) at every point (compute_rlgc_vs_freq)."""
        r = self.results
        c = r["context"]
        try:
            geo = build_geometry(r["preset"], c["vals"], c["er"], c["tand"], c["sigma"],
                                 roughness=c.get("roughness"))
            fs = r["xs"] * 1e9
            mf = compute_rlgc_vs_freq(geo, fs)
            for i, f in enumerate(fs):
                r["rows"][i] = sweep_output_values(mf.R[i], mf.L, mf.G[i], mf.C, mf.C0, f,
                                                   L_int=mf.L_int[i])
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            for i in range(len(r["xs"])):
                r["errors"][i] = str(e)
        self._finish()

    def _finish(self):
        r = self.results
        self._set_busy(False)
        done = sum(row is not None for row in r["rows"])
        self.csv_btn.config(state="normal" if done else "disabled")
        self._replot()
        msg = f"Done: {done} of {len(r['xs'])} points solved."
        if self._stop and done + len(r["errors"]) < len(r["xs"]):
            msg = f"Stopped: {done} of {len(r['xs'])} points solved."
        if r["errors"]:
            first = min(r["errors"])
            msg += (f" {len(r['errors'])} point(s) skipped (impossible geometry), e.g. at "
                    f"{r['xs'][first]:.6g}: {r['errors'][first]}")
        self._set_status(msg, error=bool(r["errors"]) and not done)

    # -- target search --------------------------------------------------
    def _on_output_change(self):
        o = self._output()
        self.target_unit_lbl.config(text=o[2])
        self._replot()

    def find_target(self):
        """Search the Min..Max range of the selected parameter for the value
        that makes the selected output equal the target (see target_search;
        one BEM solve per step, run between GUI events)."""
        if self._job is not None:
            return
        if not self._preset_still_current("Find"):
            return
        p = self._param()
        out = self._output()
        if p.get("integer"):
            self._set_status("Mesh density is a resolution setting, not a design parameter -- "
                             "pick another parameter to solve for.", error=True)
            return
        try:
            target = float(self.target_var.get())
            lo, hi = float(self.min_var.get()), float(self.max_var.get())
            ctx = self._snapshot_context(p)
            gen = target_search(lo, hi, target, log=bool(self.log_var.get()))
            x0 = next(gen)
        except (tk.TclError, ValueError) as e:
            self._set_status(f"Cannot search: {e}", error=True)
            return
        self.search = dict(param=p, out=out, target=target, preset=self.preset, context=ctx,
                           gen=gen, evals=[], result=None)
        self.apply_btn.config(state="disabled")
        self._stop = False
        self._set_busy(True)
        self._job = self.after(10, self._search_step, x0)

    def _search_step(self, x):
        self._job = None
        s = self.search
        if self._stop:
            bx = min((e for e in s["evals"] if e[1] is not None),
                     key=lambda e: abs(e[1] - s["target"]), default=(None, None))
            s["result"] = dict(status="stopped", x=bx[0], value=bx[1], n_evals=len(s["evals"]),
                               message="Stopped; closest point so far shown.", multiple=False)
            return self._search_done()
        key, _, _, mult = s["out"]
        try:
            row = self._solve_point(s["preset"], s["param"], s["context"], x)
            v = row[key] * mult if key in row and np.isfinite(row[key]) else None
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            v = None
        s["evals"].append((x, v))
        self._set_status(f"Searching... solve {len(s['evals'])}: "
                         f"{s['param']['label']} = {x:.6g} -> "
                         + (f"{v:.6g}" if v is not None else "impossible geometry"))
        self._replot()
        try:
            nxt = s["gen"].send(v)
        except StopIteration as done:
            s["result"] = done.value
            return self._search_done()
        self._job = self.after(10, self._search_step, nxt)

    def _search_done(self):
        s = self.search
        r = s["result"]
        p, out = s["param"], s["out"]
        self._set_busy(False)
        unit = f" {p['unit']}" if p["unit"] else ""
        ounit = f" {out[2]}" if out[2] else ""
        if r["x"] is None:
            self._set_status(f"Target search failed: {r['message']}", error=True)
        elif r["status"] == "found":
            msg = (f"{p['label']} = {r['x']:.6g}{unit} gives {out[1]} = {r['value']:.6g}{ounit} "
                   f"(target {s['target']:g}; {r['n_evals']} solves).")
            if r["message"] != "Target met.":
                msg += " " + r["message"]
            if r.get("multiple"):
                msg += (" Note: the output crosses the target more than once in this range; "
                        "narrow Min/Max to pick another solution.")
            self._set_status(msg + " Use 'Apply to main window' to adopt it.")
            self.apply_btn.config(state="normal")
        else:
            self._set_status(f"{r['message']} Closest: {p['label']} = {r['x']:.6g}{unit} gives "
                             f"{out[1]} = {r['value']:.6g}{ounit} ({r['n_evals']} solves).",
                             error=True)
            self.apply_btn.config(state="normal" if r["status"] == "stopped" else "disabled")
        self._replot()

    def apply_target(self):
        """Copy the found parameter value into the main window's field."""
        s = self.search
        if not s or not s["result"] or s["result"]["x"] is None:
            return
        p, x = s["param"], float(f"{s['result']['x']:.6g}")
        a = self.app
        if p["kind"] in ("width_both", "geom") and p["unit"] and \
                a.length_unit_var.get() != s["context"]["length_unit"]:
            x = float(f"{x * p['to_si'] / UNIT_SCALES[a.length_unit_var.get()]:.6g}")
        if a.preset_var.get() != s["preset"]:
            self._set_status("The main window's preset changed since the search; not applied.",
                             error=True)
            return
        if p["kind"] == "width_both":
            a.param_vars["w_t"][0].set(x)
            a.param_vars["w_b"][0].set(x)
        elif p["kind"] == "geom":
            a.param_vars[p["key"]][0].set(x)
        elif p["kind"] == "er":
            a.er_var.set(x)
        elif p["kind"] == "tand":
            a.tand_var.set(x)
        elif p["kind"] == "sigma":
            a.sigma_var.set(x)
        elif p["kind"] == "rough":
            a._rough_param_vars()[p["key"]].set(f"{x:g}")
        else:
            a.freq_var.set(x)
        self._set_status(f"Applied {p['label']} = {x:g} to the main window -- press Solve there "
                         f"for the full results.")

    def stop(self):
        self._stop = True

    def _on_close(self):
        self._stop = True
        if self.search is not None and self.search.get("gen") is not None:
            self.search["gen"].close()
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self.destroy()

    # -- plotting / export ----------------------------------------------
    def _output(self):
        title = self.output_var.get()
        return next(o for o in self.outputs if self._output_title(o) == title)

    def _xy(self, out):
        r = self.results
        key, _, _, mult = out
        xs, ys = [], []
        for x, row in zip(r["xs"], r["rows"]):
            xs.append(x)
            ys.append(row[key] * mult if row is not None and key in row else np.nan)
        return np.array(xs), np.array(ys, dtype=float)

    def _replot(self):
        ax = self.ax
        ax.clear()
        out = self._output()
        p = None
        if self.results is not None:
            p = self.results["param"]
            xs, ys = self._xy(out)
            ax.plot(xs, ys, "o-", ms=4, color="#1f77b4", label="sweep")
        s = self.search
        if s is not None and s["out"] == out and (p is None or p["key"] == s["param"]["key"]):
            p = s["param"]
            ev = [(x, v) for x, v in s["evals"] if v is not None]
            if ev:
                ax.plot([e[0] for e in ev], [e[1] for e in ev], "x", color="#d62728", ms=7,
                        label="target search solves")
            ax.axhline(s["target"], color="#d62728", ls="--", lw=1, label=f"target {s['target']:g}")
            r = s["result"]
            if r is not None and r["x"] is not None:
                ax.plot([r["x"]], [r["value"]], "*", color="#2ca02c", ms=15, zorder=5,
                        label=f"result: {r['x']:.6g}")
                ax.axvline(r["x"], color="#2ca02c", ls=":", lw=1)
            ax.legend(fontsize=8, loc="best")
        if p is not None:
            ax.set_xlabel(f"{p['label']}" + (f" ({p['unit']})" if p["unit"] else ""))
            if self.log_var.get() and (self.results is None or np.all(self.results["xs"] > 0)):
                ax.set_xscale("log")
        ax.set_ylabel(self._output_title(out))
        ax.grid(True, alpha=0.4)
        ax.set_title(f"{self.preset}: {out[1]}", fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw()

    def write_csv(self, path):
        r = self.results
        p = r["param"]
        c = r["context"]
        cols = [o for o in self.outputs]
        with open(path, "w", newline="") as fh:
            fh.write(f"# {APP_NAME} v{APP_VERSION} ({APP_DATE})\n")
            fh.write(f"# Parameter sweep -- {r['preset']}\n")
            fh.write(f"# Swept: {p['label']}" + (f" ({p['unit']})" if p["unit"] else "") + "\n")
            if c["f_fixed"] is not None:
                fh.write(f"# Frequency: {c['f_fixed'] / 1e9:g} GHz\n")
            fh.write(f"# Other inputs as in the main window when the sweep was run "
                     f"(er={c['er']:g}, tan_delta={c['tand']:g}, sigma={c['sigma']:g} S/m; "
                     f"roughness {c['roughness'].describe() if c.get('roughness') else 'none'})\n")
            head = [p["label"] + (f" ({p['unit']})" if p["unit"] else "")]
            head += [self._output_title(o) for o in cols]
            fh.write(",".join(f'"{h}"' for h in head) + "\n")
            for i, (x, row) in enumerate(zip(r["xs"], r["rows"])):
                if row is None:
                    why = r["errors"].get(i, "not solved").replace('"', "'")
                    fh.write(f'{x:.9g},"skipped: {why}"\n')
                    continue
                vals = [f"{row.get(o[0], np.nan) * o[3]:.9g}" for o in cols]
                fh.write(f"{x:.9g}," + ",".join(vals) + "\n")

    def export_csv(self):
        if not self.results:
            return
        slug = self.results["param"]["key"]
        path = filedialog.asksaveasfilename(parent=self, title="Export sweep as CSV",
                                            defaultextension=".csv",
                                            initialfile=f"sweep_{slug}.csv",
                                            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if path:
            self.write_csv(path)
            self._set_status(f"Sweep written to {path}")


# ----------------------------------------------------------------------
# Monte Carlo tolerance analysis
# ----------------------------------------------------------------------

# Parameters of the sweep catalog that are numerical model settings, not
# physical tolerances -- not offered for Monte Carlo.
MC_EXCLUDED_KEYS = {"mesh_density", "wsub_factor"}
# parameters selected by default (when their nominal value is not 0)
MC_DEFAULT_KEYS = {"w_both", "h", "b", "t", "s", "gc", "g_w", "a", "d", "er", "h1", "h2",
                   "ins_t", "web_t", "foam_t"}
MC_DISTRIBUTIONS = ["Uniform within +/-%", "Gaussian, +/-% = 3 sigma"]
MC_MAX_TRIALS = 5000
# short names for the Pareto chart's bars
_MC_SHORT = {"w_both": "W1 & W2", "tand": "tan d", "sigma": "sigma", "freq": "f",
             "rough_rq": "Rq", "rough_r": "Nodule r", "rough_sr": "SR",
             "tand2": "tan d2", "mask_tand": "CEr tan d", "etchback": "Etchback",
             "undercut": "Undercut", "etch_factor": "Etch factor"}
_MC_SYMBOL_RE = re.compile(r"\b(W1|W2|H1|H2|T1|S1|D1|G1|B|R1|R2|C1|C2|CEr|Er1|Er2|Er3|Er4|O1|Ti|Tw|Tf)\b")


def monte_carlo_parameters(preset, length_unit, rough_model=None):
    """Parameters that can be toleranced: the parameter sweep's list minus
    the numerical model settings (mesh density, model half-width)."""
    return [p for p in sweep_parameter_catalog(preset, length_unit, rough_model)
            if p["key"] not in MC_EXCLUDED_KEYS]


def monte_carlo_short_name(p):
    """Short bar label for the Pareto chart: the drawing symbol (W1, H1,
    Er1 ...) where the field has one."""
    if p["key"] in _MC_SHORT:
        return _MC_SHORT[p["key"]]
    m = _MC_SYMBOL_RE.search(p["label"])
    return m.group(1) if m else p["label"][:14]


def monte_carlo_deltas(pcts, n_trials, distribution, rng):
    """(n_trials, k) relative deviations for k parameters with tolerances
    pcts (percent): uniform in [-pct, +pct], or Gaussian with sigma = pct/3
    (so +/-pct covers 99.7% of the trials)."""
    tol = np.asarray(pcts, dtype=float) / 100.0
    if distribution == MC_DISTRIBUTIONS[0]:
        u = rng.uniform(-1.0, 1.0, size=(n_trials, len(tol)))
    else:
        u = rng.normal(0.0, 1.0 / 3.0, size=(n_trials, len(tol)))
    return u * tol


def monte_carlo_inputs(ctx, params, deltas_row):
    """(vals, er, tand, sigma, f) for one trial: every varied parameter
    scaled by (1 + delta) from its nominal value in ctx (SI). The combined
    top-&-bottom width scales both widths (so they stay equal and the
    etchback / undercut still apply)."""
    vals = dict(ctx["vals"])
    er, tand, sigma, f = ctx["er"], ctx["tand"], ctx["sigma"], ctx["f"]
    for p, d in zip(params, deltas_row):
        k = 1.0 + float(d)
        if p["kind"] == "width_both":
            vals["w_t"] *= k
            vals["w_b"] *= k
        elif p["kind"] in ("geom", "rough"):
            vals[p["key"]] *= k
        elif p["kind"] == "er":
            er *= k
        elif p["kind"] == "tand":
            tand *= k
        elif p["kind"] == "sigma":
            sigma *= k
        elif p["kind"] == "freq":
            f *= k
    return vals, er, tand, sigma, f


def monte_carlo_check(params, inputs):
    """Raise ValueError if a trial's drawn values are unphysical: a length,
    conductivity or frequency <= 0, a permittivity < 1 or a loss tangent
    < 0 (large tolerances, or Gaussian tails, can get there; the geometry
    builders would accept some of them)."""
    vals, er, tand, sigma, f = inputs
    for p in params:
        if p["kind"] == "width_both":
            v, name, ok = vals["w_b"], "trace width", vals["w_b"] > 0 and vals["w_t"] > 0
        elif p["kind"] == "geom":
            v, name = vals[p["key"]], p["label"]
            ok = (v >= 1.0) if p["key"] in ("er2", "mask_er", "ins_er", "web_er", "foam_er") else (
                v >= 0 if p["key"] in ("tand2", "mask_tand", "ins_tand", "web_tand", "foam_tand")
                else v > 0)
        elif p["kind"] == "er":
            v, name, ok = er, "Er1", er >= 1.0
        elif p["kind"] == "tand":
            v, name, ok = tand, "loss tangent", tand >= 0
        elif p["kind"] == "sigma":
            v, name, ok = sigma, "conductivity", sigma > 0
        elif p["kind"] == "rough":
            v, name, ok = vals[p["key"]], p["label"], vals[p["key"]] > 0
        else:
            v, name, ok = f, "frequency", f > 0
        if not ok:
            raise ValueError(f"drawn value out of physical range ({name} = {v:.4g})")


def variance_contributions(X, y, sigma=None):
    """Pareto data from Monte Carlo samples: the share of var(y) due to
    each (independently drawn) input column of X, from a linear least-
    squares fit y ~ b0 + sum(b_i x_i). For independent inputs the variance
    from input i is (b_i sigma_i)^2; each share is that over the total
    (all the terms + the variance the linear model leaves unexplained), in
    percent -- so the shares add up to about 100 R^2. sigma = the inputs'
    standard deviations: pass the ones the samples were drawn with (exact,
    so the shares don't carry the sampling noise of the inputs' spread);
    default = the samples' own. Returns (percent[k], sign[k], r2) -- sign +1
    if the output rises with the input; r2 = how much of the variation the
    linear model explains (close to 1: the shares are reliable; low: strong
    nonlinearity or interaction)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    if n < k + 2:
        raise ValueError(f"needs at least {k + 2} successful trials for {k} parameters")
    if not y.std() > 0:
        return np.zeros(k), np.zeros(k), 1.0
    sig = X.std(axis=0) if sigma is None else np.asarray(sigma, dtype=float)
    b, share, r2, _ = _mc_fit(X, y, sig)
    return 100.0 * share, np.sign(b), r2


def monte_carlo_sigmas(pcts, distribution):
    """Standard deviations of the relative deviations monte_carlo_deltas()
    draws: pct/sqrt(3) for uniform +/-pct, pct/3 for the Gaussian."""
    tol = np.asarray(pcts, dtype=float) / 100.0
    return tol / np.sqrt(3.0) if distribution == MC_DISTRIBUTIONS[0] else tol / 3.0


def monte_carlo_stats(y, lo=None, hi=None):
    """Summary of the output samples y (display units): mean, std, min,
    max, 0.135% / 99.865% percentiles (the +/-3 sigma points of a normal
    distribution) and, with spec limits, the yield in percent."""
    y = np.asarray(y, dtype=float)
    st = dict(n=len(y), mean=float(np.mean(y)), std=float(np.std(y, ddof=1)) if len(y) > 1
              else 0.0, min=float(np.min(y)), max=float(np.max(y)),
              p_lo=float(np.percentile(y, 0.135)), p_hi=float(np.percentile(y, 99.865)))
    if lo is not None or hi is not None:
        ok = np.ones(len(y), dtype=bool)
        if lo is not None:
            ok &= y >= lo
        if hi is not None:
            ok &= y <= hi
        st["yield"] = 100.0 * ok.mean()
        st["n_pass"] = int(ok.sum())
    return st


# --- parameter sensitivity (from the Monte Carlo trials) -----------------
# Views: which outputs are shown side by side (one bar panel each).
MC_SENS_VIEWS_SINGLE = (("main", "Z0, eps_eff, delay", ("re_z0", "eps_eff", "delay")),
                        ("loss", "Loss", ("loss", "loss_c", "loss_d")),
                        ("rlgc", "R, L, C, G", ("R", "L", "C", "G")),
                        ("selected", "Selected output", ()))
MC_SENS_VIEWS_COUPLED = (("main", "Z_diff, Z_common, eps_eff", ("re_zdiff", "re_zcomm", "eps_odd",
                                                               "eps_even")),
                         ("modes", "Z0 odd / even, single", ("z0_odd", "z0_even", "re_z0")),
                         ("loss", "Loss, odd / even", ("loss_odd", "loss_even")),
                         ("rlgc", "L, C self & mutual", ("L", "L12", "C", "C12")),
                         ("selected", "Selected output", ()))
MC_SENS_VALUES = (("effect", "Effect (1 sigma)"), ("share", "Share of variance"),
                  ("slope", "Slope per +1 %"))
# short output names for the sensitivity panels / table
MC_SENS_SHORT = {"re_z0": "Re(Z0)", "im_z0": "Im(Z0)", "z0_ll": "Z0 lossless",
                 "eps_eff": "eps_eff", "loss": "Loss", "loss_c": "Conductor loss",
                 "loss_d": "Dielectric loss", "delay": "Delay", "re_zdiff": "Re(Z_diff)",
                 "im_zdiff": "Im(Z_diff)", "re_zcomm": "Re(Z_common)", "im_zcomm": "Im(Z_common)",
                 "z0_odd": "Z0 odd", "z0_even": "Z0 even", "eps_odd": "eps_eff odd",
                 "eps_even": "eps_eff even", "loss_odd": "Loss odd", "loss_even": "Loss even",
                 "L12": "L12", "C12": "C12"}
MC_SENS_COLORS = ("#1f5fbf", "#2e7d32", "#c0392b", "#7b3fa0", "#ef6c00")
MC_SENS_LENGTH_INVARIANT = {"re_z0", "z0_ll", "eps_eff", "delay", "L", "C", "re_zdiff",
                            "re_zcomm", "z0_odd", "z0_even", "eps_odd", "eps_even", "L12", "C12"}


def monte_carlo_sens_views(n_lines):
    return MC_SENS_VIEWS_COUPLED if n_lines == 2 else MC_SENS_VIEWS_SINGLE


def _mc_fit(D, y, sigma):
    """Least-squares fit y ~ y_mean + sum(b_i d_i) over the trials (rows of
    D = drawn relative deviations). Returns (b, share, r2, sigma_y): share_i
    = (b_i sigma_i)^2 / ((sum of those) + residual variance), sigma_i = the
    spread parameter i was drawn with, so the shares add up to about R^2
    and the rest is what the linear model doesn't explain."""
    D = np.asarray(D, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = D.shape
    Dc = D - D.mean(axis=0)
    yc = y - y.mean()
    b, *_ = np.linalg.lstsq(Dc, yc, rcond=None)
    b = np.where(D.std(axis=0) > 0, b, 0.0)
    res = yc - Dc @ b
    ss = float(yc @ yc)
    r2 = 1.0 - float(res @ res) / ss if ss > 0 else 1.0
    terms = (b * np.asarray(sigma, dtype=float)) ** 2
    total = terms.sum() + float(res @ res) / max(n - 1, 1)
    share = terms / total if total > 0 else np.zeros(k)
    return b, share, r2, float(np.sqrt(ss / max(n - 1, 1)))


def monte_carlo_sensitivity(results, outputs):
    """Parameter sensitivities of every output, from a Monte Carlo run
    (MonteCarloDialog.results). Each output y (display units) is fitted to
    all the drawn deviations d_i at once, y ~ y0 + sum(b_i d_i), and per
    varied parameter:
      slope  -- for +1 % on the parameter: the normalized sensitivity
                (dy/y)/(dx/x) in %/%, or, for an output that can be ~0
                (the imaginary parts), the change in its own unit per +1 %;
      effect -- the 1-sigma change of y that the parameter causes on its
                own, |b_i| sigma_i (output unit);
      share  -- its fraction of var(y) (the shares add up to about R^2).
    Also sigma (spread of y), R^2, the nominal value and, for outputs that
    don't change when every dimension scales together (Z0, eps_eff, L, C,
    delay ...), the sum of the slopes of the varied length parameters,
    which should be ~0 when all of them are varied. Returns None if there
    are too few solved trials."""
    params = results["params"]
    k = len(params)
    D = np.asarray(results["deltas"], dtype=float)
    sig = monte_carlo_sigmas(results["pcts"], results["dist"])
    is_len = np.array([p["kind"] == "width_both" or (p["kind"] == "geom" and
                                                     p["unit"] == results["length_unit"])
                       for p in params])
    out = dict(params=params, names=[monte_carlo_short_name(p) for p in params],
               pcts=list(results["pcts"]), n=0, metrics={}, is_len=is_len)
    for key, label, unit, mult in outputs:
        idx = [i for i, row in enumerate(results["rows"])
               if row is not None and np.isfinite(row.get(key, np.nan))]
        if len(idx) < k + 2:
            continue
        y = np.array([results["rows"][i][key] * mult for i in idx])
        y0 = results["nominal"].get(key, np.nan) * mult
        b, share, r2, sy = _mc_fit(D[idx], y, sig)
        relative = not key.startswith("im_") and np.isfinite(y0) and abs(y0) > 1e-12 * max(
            abs(y).max(), 1e-300)
        slope = b / y0 if relative else b * 0.01
        short = MC_SENS_SHORT.get(key, label.split(" (")[0].split(",")[0])
        if key in ("R", "L", "C", "G"):
            short = key + ("11" if results.get("n_lines") == 2 else "")
        if results.get("floating_pair") and "Z_diff" in label:     # wire pair: Z0 = Z_diff
            short = label.split(",")[0]
        m = dict(label=label, short=short, unit=unit, slope=slope,
                 slope_unit="%/%" if relative else (f"{unit}/%" if unit else "/%"),
                 effect=np.abs(b) * sig, share=share, r2=r2, sigma=sy, nominal=y0, n=len(idx),
                 sum_len_slope=(float(slope[is_len].sum()) if relative and is_len.any()
                                and key in MC_SENS_LENGTH_INVARIANT else None))
        out["metrics"][key] = m
        out["n"] = max(out["n"], len(idx))
    return out if out["metrics"] else None


def monte_carlo_sensitivity_text(sens, keys):
    """Text table: one row per varied parameter, a slope / share column
    pair per output in keys (like the filter designer's component
    sensitivity table)."""
    keys = [k for k in keys if sens and k in sens["metrics"]]
    if not keys:
        return ""
    m = sens["metrics"]
    lines = [f"Parameter sensitivity, {sens['n']} trials: each output fitted to all parameter "
             "deviations at once.",
             "slope: change for +1 % on the parameter -- %/% = percent change of the output "
             "per percent (normalized sensitivity).",
             "share: the parameter's fraction of the output's variance (the shares add up to "
             "about R^2).", "",
             f"{'':24}" + "".join(f"{m[k]['short'][:18]:>20}" for k in keys),
             f"{'Parameter':24}" + "".join(f"{'slope':>12}{'share':>7} " for k in keys)]
    for i, p in enumerate(sens["params"]):
        row = f"{sens['names'][i][:12]:12} +/-{sens['pcts'][i]:g} %".ljust(24)[:24]
        for k in keys:
            big = m[k]["share"][i] == np.max(m[k]["share"])
            row += f"{m[k]['slope'][i]:+12.4f}{100 * m[k]['share'][i]:7.1f}{'*' if big else ' '}"
        lines.append(row)
    lines.append(f"{'slope unit':24}" + "".join(f"{m[k]['slope_unit']:>12}{'':8}" for k in keys))
    lines.append(f"{'nominal':24}" + "".join(
        f"{m[k]['nominal']:>12.5g} {m[k]['unit'][:6]:<7}" for k in keys))
    lines.append(f"{'sigma of output':24}" + "".join(
        f"{m[k]['sigma']:>12.4g} {m[k]['unit'][:6]:<7}" for k in keys))
    lines.append(f"{'Fit R^2':24}" + "".join(f"{m[k]['r2']:>12.4f}{'':8}" for k in keys))
    sums = [m[k]["sum_len_slope"] for k in keys]
    if any(v is not None for v in sums):
        lines.append(f"{'sum, length slopes':24}" + "".join(
            (f"{v:+12.4f}" if v is not None else f"{'':12}") + f"{'':8}" for v in sums))
    lines += ["", "* = largest contributor."]
    if any(v is not None for v in sums):
        lines.append("sum, length slopes: Z0, eps_eff, L, C and the delay don't change when "
                     "every dimension scales together, so when ALL the")
        lines.append("dimensions are varied their slopes should add up to ~0 (a check on "
                     "the fit; the losses, R and G do scale).")
    low = [m[k]["short"] for k in keys if m[k]["r2"] < 0.9]
    if low:
        lines.append(f"R^2 < 0.9 for {', '.join(low)}: at these tolerances the output is "
                     "clearly nonlinear in the parameters, so the shares are approximate.")
    lines += ["", "Largest contributors --"]
    for k in keys:
        order = np.argsort(m[k]["share"])[::-1][:3]
        lines.append(f"  {m[k]['short']}: " + ", ".join(
            f"{sens['names'][i]} {100 * m[k]['share'][i]:.0f} %" for i in order))
    return "\n".join(lines)


def _mc_sens_value_text(m, value, v):
    if value == "share":
        return f"{100 * v:.1f} %"
    if value == "slope":
        return f"{v:+.3f} {m['slope_unit']}"
    return f"{v:.3g} {m['unit']}".rstrip()


def monte_carlo_draw_sensitivity(fig, sens, keys, value="effect", title=None):
    """Bar panels of the parameter sensitivities, one per output in keys: a
    rounded bar per parameter on a light track, scaled to the largest in
    that panel, with the value at the right (largest in bold).
      value = "effect": the 1-sigma change each parameter causes on its own,
              "share" : its fraction of the output's variance,
              "slope" : the change for +1 % on it."""
    fig.clear()
    keys = [k for k in keys if sens and k in sens["metrics"]]
    if not keys:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Run more trials to see the sensitivities\n(at least the number of "
                          "varied parameters + 2)." if not sens else
                "None of these outputs is available for this run.",
                ha="center", va="center", fontsize=11, color="#555555")
        return []
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False)[0]
    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.07, wspace=0.45)
    names = sens["names"]
    n = len(names)
    yy = np.arange(n)
    fig_h = fig.get_size_inches()[1] * fig.dpi
    lw = float(np.clip(0.45 * fig_h / (n + 3), 3.0, 11.0))      # bar thickness (points)
    for j, (ax, k) in enumerate(zip(axes, keys)):
        m = sens["metrics"][k]
        color = MC_SENS_COLORS[j % len(MC_SENS_COLORS)]
        raw = np.asarray(m[value], dtype=float)
        mag = np.abs(raw)
        top = float(mag.max()) or 1.0
        frac = mag / top
        big = int(np.argmax(mag))
        for yi in yy:
            ax.plot([0, 1], [yi, yi], color="#e6eaf0", lw=lw, solid_capstyle="round", zorder=1)
            if frac[yi] > 0:
                ax.plot([0, max(frac[yi], 1e-3)], [yi, yi], color=color, lw=lw,
                        solid_capstyle="round", zorder=2, alpha=1.0 if yi == big else 0.75)
            ax.annotate(_mc_sens_value_text(m, value, raw[yi]), (1.0, yi),
                        xytext=(lw / 2 + 4, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=7.5, color="#333333",
                        fontweight="bold" if yi == big else "normal")
        ax_px = ax.get_position().width * fig.get_size_inches()[0] * fig.dpi
        text_px = 78 + lw
        ax.set_xlim(-lw / max(ax_px - text_px, 40), 1 + text_px / max(ax_px - text_px, 40))
        ax.set_ylim(n - 0.4, -0.6)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        sub = (f"total sigma {m['sigma']:.3g} {m['unit']}".rstrip() if value == "effect"
               else f"R² = {m['r2']:.3f}")
        ax.set_title(f"{m['short']}\n{sub}", fontsize=8.5 if len(keys) > 3 else 9,
                     color=color, loc="left")
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([f"{nm} ±{p:g}%" for nm, p in zip(names, sens["pcts"])])
    for lab in axes[0].get_yticklabels():
        lab.set_color("#1f4e9c")
        lab.set_fontweight("bold")
    fig.suptitle((f"{title} -- parameter sensitivity" if title else "Parameter sensitivity")
                 + f", {sens['n']} trials", fontsize=10, y=0.985)
    notes = {"effect": "Effect: the 1σ change each parameter causes on its own.",
             "share": "Share: each parameter's fraction of the variance of the output.",
             "slope": "Slope: change for +1 % on the parameter (%/% = normalized)."}
    fig.text(0.5, 0.005, notes[value] + "  Bars: relative to the largest parameter.",
             ha="center", va="bottom", fontsize=7.5, color="#555555")
    return list(axes)


def monte_carlo_statistics_text(results, outputs, spec_key=None, spec=(None, None)):
    """Statistics of every output over the solved trials (display units),
    with the yield for spec_key when spec limits are given."""
    n_all = len(results["rows"])
    lines = [f"Monte Carlo statistics -- {results['preset']}, {n_all} trials "
             f"({results['dist']}, seed {results['seed']}).", "",
             f"{'Output':38}{'unit':>8}{'nominal':>12}{'mean':>12}{'sigma':>11}{'min':>12}"
             f"{'max':>12}{'N':>6}"]
    for key, label, unit, mult in outputs:
        y = np.array([row[key] * mult for row in results["rows"]
                      if row is not None and np.isfinite(row.get(key, np.nan))])
        if not len(y):
            continue
        st = monte_carlo_stats(y)
        nom = results["nominal"].get(key, np.nan) * mult
        lines.append(f"{label[:37]:38}{unit[:8]:>8}{nom:>12.5g}{st['mean']:>12.5g}"
                     f"{st['std']:>11.4g}{st['min']:>12.5g}{st['max']:>12.5g}{st['n']:>6}")
    lo, hi = spec
    if spec_key and (lo is not None or hi is not None):
        o = next(o for o in outputs if o[0] == spec_key)
        y = np.array([row[o[0]] * o[3] for row in results["rows"]
                      if row is not None and np.isfinite(row.get(o[0], np.nan))])
        if len(y):
            st = monte_carlo_stats(y, lo, hi)
            lines += ["", f"Yield for {o[1]} within [{'' if lo is None else f'{lo:g}'} .. "
                          f"{'' if hi is None else f'{hi:g}'}] {o[2]}: {st['yield']:.1f} % "
                          f"({st['n_pass']} of {st['n']})"]
    skipped = len(results["errors"])
    if skipped:
        lines += ["", f"{skipped} trial(s) skipped (impossible geometry or unphysical value)."]
    return "\n".join(lines)



class MonteCarloDialog(tk.Toplevel):
    """Monte Carlo tolerance analysis: tick the parameters to vary and give
    each a +/- percent tolerance; every trial draws all of them at random
    around the main window's values and re-solves the cross-section. Shows
    the distribution of the selected output and a Pareto chart of which
    parameters its variation comes from. All outputs are kept for every
    trial, so switching the output re-plots without re-solving."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Monte Carlo")
        self.geometry("1280x860")
        self.minsize(1000, 660)
        self.display_var = tk.StringVar(value="pareto")
        self.sens_view_var = tk.StringVar()
        self.sens_value_var = tk.StringVar(value=MC_SENS_VALUES[0][1])
        self.sens = None
        self.output_var = tk.StringVar()
        self.freq_var = tk.StringVar(value=f"{float(app.freq_var.get()):g}")
        self.trials_var = tk.StringVar(value="200")
        self.dist_var = tk.StringVar(value=MC_DISTRIBUTIONS[0])
        self.seed_var = tk.StringVar(value="")
        self.spec_lo_var = tk.StringVar(value="")
        self.spec_hi_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="")
        self.results = None
        self._job = None
        self._stop = False
        self.rows = []               # per parameter: dict(p, use, pct, check, entry, nominal)
        self._build_layout()
        self._load_preset()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- layout ---------------------------------------------------------
    def _build_layout(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Output to analyze").grid(row=0, column=0, sticky="w")
        self.output_combo = ttk.Combobox(top, textvariable=self.output_var, state="readonly",
                                         width=38)
        self.output_combo.grid(row=1, column=0, sticky="w", padx=(0, 10))
        self.output_combo.bind("<<ComboboxSelected>>", lambda e: self._on_output_change())
        ttk.Label(top, text="Frequency (GHz)").grid(row=0, column=1, sticky="w")
        ttk.Entry(top, textvariable=self.freq_var, width=9).grid(row=1, column=1, sticky="w",
                                                                  padx=(0, 10))
        ttk.Label(top, text="Trials").grid(row=0, column=2, sticky="w")
        ttk.Entry(top, textvariable=self.trials_var, width=7).grid(row=1, column=2, sticky="w",
                                                                    padx=(0, 10))
        ttk.Label(top, text="Distribution").grid(row=0, column=3, sticky="w")
        ttk.Combobox(top, textvariable=self.dist_var, values=MC_DISTRIBUTIONS, state="readonly",
                     width=24).grid(row=1, column=3, sticky="w", padx=(0, 10))
        ttk.Label(top, text="Seed (blank = random)").grid(row=0, column=4, sticky="w")
        ttk.Entry(top, textvariable=self.seed_var, width=12).grid(row=1, column=4, sticky="w",
                                                                   padx=(0, 14))
        self.run_btn = ttk.Button(top, text="Run Monte Carlo", command=self.run)
        self.run_btn.grid(row=1, column=5, sticky="w", padx=(0, 6))
        self.stop_btn = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=1, column=6, sticky="w", padx=(0, 6))
        self.csv_btn = ttk.Button(top, text="Export CSV...", command=self.export_csv,
                                  state="disabled")
        self.csv_btn.grid(row=1, column=7, sticky="w")

        spec = ttk.Frame(self, padding=(8, 0, 8, 4))
        spec.pack(fill="x")
        ttk.Label(spec, text="Spec limits for yield (optional):  lower").pack(side="left")
        ttk.Entry(spec, textvariable=self.spec_lo_var, width=9).pack(side="left", padx=(4, 8))
        ttk.Label(spec, text="upper").pack(side="left")
        ttk.Entry(spec, textvariable=self.spec_hi_var, width=9).pack(side="left", padx=(4, 4))
        self.spec_unit_lbl = ttk.Label(spec, text="")
        self.spec_unit_lbl.pack(side="left", padx=(0, 8))
        for v in (self.spec_lo_var, self.spec_hi_var):
            v.trace_add("write", lambda *a: self._replot())
        ttk.Separator(spec, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Label(spec, text="Display:").pack(side="left")
        for key, txt in (("pareto", "Histogram + Pareto"), ("sens", "Sensitivity")):
            ttk.Radiobutton(spec, text=txt, variable=self.display_var, value=key,
                            command=self._replot).pack(side="left", padx=(4, 4))
        self.sens_view_combo = ttk.Combobox(spec, textvariable=self.sens_view_var,
                                            state="readonly", width=24)
        self.sens_view_combo.pack(side="left", padx=(6, 4))
        self.sens_value_combo = ttk.Combobox(spec, textvariable=self.sens_value_var,
                                             state="readonly", width=17,
                                             values=[v for _, v in MC_SENS_VALUES])
        self.sens_value_combo.pack(side="left")
        for cb in (self.sens_view_combo, self.sens_value_combo):
            cb.bind("<<ComboboxSelected>>", lambda e: self._show_sensitivity())

        self.status_lbl = ttk.Label(self, textvariable=self.status_var, foreground="#555555",
                                    padding=(8, 2), wraplength=1200, justify="left")
        self.status_lbl.pack(fill="x")

        body = ttk.Frame(self, padding=(8, 0, 8, 8))
        body.pack(fill="both", expand=True)

        # parameter table (scrollable): Vary | Parameter | Nominal | +/- %
        left = ttk.LabelFrame(body, text="Parameters to vary", padding=4)
        left.pack(side="left", fill="y")
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=(0, 4))
        ttk.Button(btns, text="Select all", command=lambda: self._select_all(True)).pack(
            side="left", padx=(0, 4))
        ttk.Button(btns, text="Clear", command=lambda: self._select_all(False)).pack(side="left")
        ttk.Label(btns, text="  set all to").pack(side="left")
        self.all_pct_var = tk.StringVar(value="5")
        ttk.Entry(btns, textvariable=self.all_pct_var, width=5).pack(side="left", padx=(4, 2))
        ttk.Button(btns, text="%", width=3, command=self._set_all_pct).pack(side="left")
        holder = ttk.Frame(left)
        holder.pack(fill="both", expand=True)
        self.table_canvas = tk.Canvas(holder, width=430, highlightthickness=0)
        vsb = ttk.Scrollbar(holder, orient="vertical", command=self.table_canvas.yview)
        self.table_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.table_canvas.pack(side="left", fill="both", expand=True)
        self.table = ttk.Frame(self.table_canvas)
        self.table_canvas.create_window((0, 0), window=self.table, anchor="nw")
        self.table.bind("<Configure>", lambda e: self.table_canvas.configure(
            scrollregion=self.table_canvas.bbox("all")))
        ttk.Label(left, text="Each ticked parameter varies around its main-window value "
                             "by up to +/- the given percent; widths vary top and bottom "
                             "together via \"W1 & W2\".", foreground="#777777",
                  font=("", 8), wraplength=420, justify="left").pack(fill="x", pady=(4, 0))

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.fig = Figure(figsize=(8, 4.2))
        self.ax_hist = self.fig.add_subplot(121)
        self.ax_par = self.fig.add_subplot(122)
        self.ax_cum = None
        self.sens_axes = []
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        # text tables under the plot: statistics of every output, and the
        # sensitivity table of the chosen view (packed first: the plot is
        # what shrinks)
        tables = ttk.Frame(plot_frame)
        tables.pack(side="bottom", fill="x")
        self.text_tabs = ttk.Notebook(tables)
        self.text_tabs.pack(side="top", fill="x")
        boxes = []
        self._mono = tkfont.nametofont("TkFixedFont").copy()
        self._mono.configure(size=9)
        for title in ("Statistics", "Parameter sensitivity"):
            tf = ttk.Frame(self.text_tabs)
            tf.columnconfigure(0, weight=1)
            self.text_tabs.add(tf, text=f"  {title}  ")
            txt = tk.Text(tf, height=9, wrap="none", font=self._mono, relief="solid",
                          borderwidth=1)
            txt.grid(row=0, column=0, sticky="ew")
            vs = ttk.Scrollbar(tf, orient="vertical", command=txt.yview)
            vs.grid(row=0, column=1, sticky="ns")
            hs = ttk.Scrollbar(tf, orient="horizontal", command=txt.xview)
            hs.grid(row=1, column=0, sticky="ew")
            txt.configure(yscrollcommand=vs.set, xscrollcommand=hs.set, state="disabled")
            boxes.append(txt)
        self.stats_text, self.sens_text = boxes
        ttk.Button(tables, text="Copy table", command=self.copy_table).pack(side="top",
                                                                         anchor="w", pady=(4, 0))
        tb = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def _set_status(self, text, error=False):
        self.status_var.set(text)
        self.status_lbl.config(foreground="#b00020" if error else "#555555")

    # -- parameter table / outputs --------------------------------------
    def _load_preset(self):
        self.preset = self.app.preset_var.get()
        self.length_unit = self.app.length_unit_var.get()
        self.rough_model = self.app.rough_model_var.get()
        self.params = monte_carlo_parameters(self.preset, self.length_unit, self.rough_model)
        for w in self.table.winfo_children():
            w.destroy()
        for c, text in enumerate(("Vary", "Parameter", "Nominal", "+/- %")):
            ttk.Label(self.table, text=text, font=("", 9, "bold")).grid(
                row=0, column=c, sticky="w", padx=(0, 6))
        self.rows = []
        try:
            no_coating = not self.app._collect_vals().get("mask_c1", 1.0) > 0
            no_layer2 = not self.app._collect_vals().get("er2", 1.0) > 0
            no_jacket = not self.app._collect_vals().get("ins_t", 1.0) > 0
            no_web = not self.app._collect_vals().get("web_t", 1.0) > 0
            no_foam = not self.app._collect_vals().get("foam_t", 1.0) > 0
        except (tk.TclError, ValueError):
            no_coating = no_layer2 = no_jacket = no_web = no_foam = False
        for i, p in enumerate(self.params, start=1):
            try:
                nom = float(SweepDialog._current_value(self, p))
            except (tk.TclError, ValueError):
                nom = 0.0
            # tolerancing a material that isn't in the model changes nothing
            inert = ((no_coating and p["key"] in ("mask_c2", "mask_er", "mask_tand")) or
                     (no_layer2 and p["key"] == "tand2") or
                     (no_jacket and p["key"] in ("ins_er", "ins_tand")) or
                     (no_web and p["key"] in ("web_er", "web_tand")) or
                     (no_foam and p["key"] in ("foam_er", "foam_tand")))
            if inert:
                nom = 0.0
            # preselect the usual tolerances -- but not Er1 = 1 (air has none, and
            # any draw below 1 would be skipped as unphysical)
            use = tk.BooleanVar(value=p["key"] in MC_DEFAULT_KEYS and nom != 0 and
                                not (p["kind"] == "er" and nom <= 1.0))
            pct = tk.StringVar(value="5")
            chk = ttk.Checkbutton(self.table, variable=use)
            chk.grid(row=i, column=0, sticky="w")
            ttk.Label(self.table, text=p["label"], wraplength=250).grid(row=i, column=1,
                                                                        sticky="w", padx=(0, 6))
            unit = f" {p['unit']}" if p["unit"] else ""
            ttk.Label(self.table, text=(f"{nom:.6g}{unit}" if nom != 0 else
                                        "not in model" if inert else "0 (fixed)")).grid(
                row=i, column=2, sticky="w", padx=(0, 6))
            ent = ttk.Entry(self.table, textvariable=pct, width=6)
            ent.grid(row=i, column=3, sticky="w")
            if nom == 0:     # +/- % of zero is zero: nothing to vary
                chk.state(["disabled"])
                ent.state(["disabled"])
            self.rows.append(dict(p=p, use=use, pct=pct, check=chk, entry=ent, nominal=nom))
        try:
            n, floating = sweep_line_count(
                build_geometry(self.preset, self.app._collect_vals(), 1.0, 0.0, 1.0))
        except Exception:
            n, floating = (2 if "Coupled" in self.preset else 1), self.preset in (
                "Parallel Wires", "Twin-Lead")
        self.n_lines = n
        self.floating_pair = floating
        self.outputs = sweep_output_catalog(n, floating)
        self.output_combo["values"] = [SweepDialog._output_title(o) for o in self.outputs]
        self.output_var.set(SweepDialog._output_title(self.outputs[0]))
        self.spec_unit_lbl.config(text=self.outputs[0][2])
        self.sens_views = monte_carlo_sens_views(n)
        self.sens_view_combo["values"] = [v[1] for v in self.sens_views]
        self.sens_view_var.set(self.sens_views[0][1])
        self.title(f"Monte Carlo -- {self.preset}")

    def _select_all(self, on):
        for r in self.rows:
            if r["nominal"] != 0:
                r["use"].set(on)

    def _set_all_pct(self):
        for r in self.rows:
            r["pct"].set(self.all_pct_var.get())

    def _output(self):
        return next(o for o in self.outputs
                    if SweepDialog._output_title(o) == self.output_var.get())

    def _on_output_change(self):
        self.spec_unit_lbl.config(text=self._output()[2])
        self.spec_lo_var.set("")
        self.spec_hi_var.set("")
        self._replot()

    # -- running --------------------------------------------------------
    def _selection(self):
        """[(param, pct)] of the ticked rows; raises ValueError if a
        tolerance isn't a number in (0, 100]."""
        sel = []
        for r in self.rows:
            if not r["use"].get() or r["nominal"] == 0:
                continue
            try:
                pct = float(r["pct"].get())
            except ValueError:
                raise ValueError(f"+/- % for \"{r['p']['label']}\" is not a number")
            if not 0 < pct <= 100:
                raise ValueError(f"+/- % for \"{r['p']['label']}\" must be > 0 and <= 100")
            sel.append((r["p"], pct))
        if not sel:
            raise ValueError("tick at least one parameter to vary")
        return sel

    def _set_busy(self, busy):
        self.run_btn.config(state="disabled" if busy else "normal")
        self.stop_btn.config(state="normal" if busy else "disabled")

    def run(self):
        if self._job is not None:
            return
        if (self.app.preset_var.get() != self.preset
                or self.app.length_unit_var.get() != self.length_unit
                or self.app.rough_model_var.get() != self.rough_model):
            self._load_preset()
            self._set_status("The main window's preset, length unit or roughness model changed, "
                             "so the parameter list was refreshed -- check the selection, then "
                             "Run again.", error=True)
            return
        try:
            sel = self._selection()
            n = int(float(self.trials_var.get()))
            if not len(sel) + 2 <= n <= MC_MAX_TRIALS:
                raise ValueError(f"Trials must be between {len(sel) + 2} (the number of "
                                 f"varied parameters + 2) and {MC_MAX_TRIALS}")
            f = float(self.freq_var.get()) * 1e9
            if not f > 0:
                raise ValueError("Frequency must be > 0")
            seed_txt = self.seed_var.get().strip()
            seed = int(seed_txt) if seed_txt else int(np.random.SeedSequence().entropy % 2**31)
            ctx = dict(vals=self.app._collect_vals_with_roughness(), er=float(self.app.er_var.get()),
                       tand=float(self.app.tand_var.get()),
                       sigma=float(self.app.sigma_var.get()), f=f,
                       roughness=self.app._roughness())
            geo = build_geometry(self.preset, ctx["vals"], ctx["er"], ctx["tand"], ctx["sigma"],
                                 roughness=ctx["roughness"])
            res = compute_rlgc(geo, freq_hz=f)
            nominal = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f, L_int=res.L_int)
        except (tk.TclError, ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            self._set_status(f"Cannot run: {e}", error=True)
            return
        params = [p for p, _ in sel]
        pcts = [pct for _, pct in sel]
        rng = np.random.default_rng(seed)
        deltas = monte_carlo_deltas(pcts, n, self.dist_var.get(), rng)
        self.results = dict(params=params, pcts=pcts, dist=self.dist_var.get(), seed=seed,
                            deltas=deltas, rows=[None] * n, errors={}, nominal=nominal,
                            preset=self.preset, context=ctx, n_lines=self.n_lines,
                            floating_pair=self.floating_pair, length_unit=self.length_unit)
        self._stop = False
        self._set_busy(True)
        self.csv_btn.config(state="disabled")
        self._job = self.after(10, self._step, 0)

    def _step(self, i):
        self._job = None
        r = self.results
        n = len(r["rows"])
        if self._stop or i >= n:
            self._finish()
            return
        vals, er, tand, sigma, f = monte_carlo_inputs(r["context"], r["params"], r["deltas"][i])
        try:
            monte_carlo_check(r["params"], (vals, er, tand, sigma, f))
            geo = build_geometry(r["preset"], vals, er, tand, sigma,
                                 roughness=r["context"].get("roughness"))
            res = compute_rlgc(geo, freq_hz=f)
            r["rows"][i] = sweep_output_values(res.R, res.L, res.G, res.C, res.C0, f,
                                               L_int=res.L_int)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            r["errors"][i] = str(e)
        if (i + 1) % 10 == 0 or i + 1 == n:
            self._set_status(f"Trial {i + 1} of {n} (seed {r['seed']})...")
            self._replot()
        self._job = self.after(1, self._step, i + 1)

    def _finish(self):
        r = self.results
        self._set_busy(False)
        done = sum(row is not None for row in r["rows"])
        self.csv_btn.config(state="normal" if done else "disabled")
        self._replot()
        total = len(r["rows"])
        msg = (f"{'Stopped' if self._stop and done + len(r['errors']) < total else 'Done'}: "
               f"{done} of {total} trials solved (seed {r['seed']} -- enter it as Seed to "
               f"repeat this run).")
        if r["errors"]:
            first = min(r["errors"])
            msg += (f" {len(r['errors'])} trial(s) skipped (impossible geometry or "
                    f"unphysical value), e.g. trial "
                    f"{first + 1}: {r['errors'][first]}")
        self._set_status(msg + (" " + self._fit_note if getattr(self, "_fit_note", "") else ""),
                         error=bool(r["errors"]) and not done)

    def stop(self):
        self._stop = True

    def _on_close(self):
        self._stop = True
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None
        self.destroy()

    # -- results --------------------------------------------------------
    def _samples(self, out=None):
        """(indices of solved trials, output values in display units)."""
        r = self.results
        key, _, _, mult = out or self._output()
        idx = [i for i, row in enumerate(r["rows"])
               if row is not None and np.isfinite(row.get(key, np.nan))]
        return np.array(idx, dtype=int), np.array([r["rows"][i][key] * mult for i in idx])

    def _spec(self):
        def num(s):
            s = s.get().strip()
            try:
                return float(s) if s else None
            except ValueError:
                return None
        return num(self.spec_lo_var), num(self.spec_hi_var)

    def pareto(self, out=None):
        """(order, percent, sign, r2) for the solved trials, or None if
        there are too few: order = parameter indices, largest share first."""
        r = self.results
        idx, y = self._samples(out)
        if len(idx) < len(r["params"]) + 2:
            return None
        pct, sign, r2 = variance_contributions(r["deltas"][idx], y,
                                               monte_carlo_sigmas(r["pcts"], r["dist"]))
        order = np.argsort(-pct, kind="stable")
        return order, pct, sign, r2

    # -- sensitivity ----------------------------------------------------
    def _sens_keys(self):
        """Output keys of the chosen sensitivity view."""
        view = next((v for v in self.sens_views if v[1] == self.sens_view_var.get()),
                    self.sens_views[0])
        return [self._output()[0]] if view[0] == "selected" else list(view[2])

    def _sens_value(self):
        return next(k for k, v in MC_SENS_VALUES if v == self.sens_value_var.get())

    def _show_sensitivity(self):
        """Choosing a sensitivity view / value also switches the plot to it."""
        self.display_var.set("sens")
        self._replot()
        self.text_tabs.select(1)

    def _update_tables(self):
        r = self.results
        if not r:
            texts = ("", "")
        else:
            stats = monte_carlo_statistics_text(r, self.outputs, self._output()[0], self._spec())
            sens = (monte_carlo_sensitivity_text(self.sens, self._sens_keys()) if self.sens else
                    f"Sensitivities need at least {len(r['params']) + 2} solved trials (the "
                    f"number of varied parameters + 2).")
            texts = (stats, sens)
        for box, t in zip((self.stats_text, self.sens_text), texts):
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", t)
            box.configure(state="disabled")

    def copy_table(self):
        """Copy the shown table (Statistics or Parameter sensitivity)."""
        box = self.sens_text if self.text_tabs.index(self.text_tabs.select()) == 1 \
            else self.stats_text
        text = box.get("1.0", "end").strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self._set_status("Table copied to the clipboard.")

    def _replot(self):
        r = self.results
        self.sens = monte_carlo_sensitivity(r, self.outputs) if r else None
        self._update_tables()
        if self.display_var.get() == "sens":
            self.ax_hist = self.ax_par = self.ax_cum = None
            self.sens_axes = monte_carlo_draw_sensitivity(
                self.fig, self.sens if r else None, self._sens_keys(), self._sens_value(),
                r["preset"] if r else None) if r else []
            if not r:
                self.fig.clear()
            self.canvas.draw_idle()
            return
        self.sens_axes = []
        self._replot_pareto()

    def _replot_pareto(self):
        self.fig.clear()
        self.ax_hist = self.fig.add_subplot(121)
        self.ax_par = self.fig.add_subplot(122)
        self.ax_cum = None
        self._fit_note = ""
        r = self.results
        if not r:
            self.canvas.draw_idle()
            return
        key, label, unit, mult = self._output()
        u = f" ({unit})" if unit else ""
        idx, y = self._samples()
        ax = self.ax_hist
        if len(y):
            lo, hi = self._spec()
            st = monte_carlo_stats(y, lo, hi)
            ax.hist(y, bins="auto" if len(y) >= 20 else max(3, len(y) // 2),
                    color="#90a4c8", edgecolor="#3f5175", linewidth=0.5)
            nom = r["nominal"].get(key, np.nan) * mult
            ax.axvline(nom, color="black", ls="--", lw=1, label=f"nominal {nom:.4g}")
            ax.axvline(st["mean"], color="#1a237e", lw=1.2, label=f"mean {st['mean']:.4g}")
            for lim in (lo, hi):
                if lim is not None:
                    ax.axvline(lim, color="#c62828", lw=1.4)
            txt = (f"N = {st['n']}\nmean = {st['mean']:.4g}\nsigma = {st['std']:.3g}\n"
                   f"min = {st['min']:.4g}\nmax = {st['max']:.4g}")
            if "yield" in st:
                txt += f"\nyield = {st['yield']:.1f}% ({st['n_pass']}/{st['n']})"
            ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.9))
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel(label + u)
        ax.set_ylabel("Trials")
        ax.set_title(f"Distribution of {label}", fontsize=10)

        ax = self.ax_par
        par = self.pareto()
        names = [monte_carlo_short_name(p) for p in r["params"]]
        if par is not None:
            order, pct, sign, r2 = par
            xs = np.arange(len(order))
            colors = ["#1565c0" if sign[i] >= 0 else "#ef6c00" for i in order]
            ax.bar(xs, pct[order], color=colors, edgecolor="#333333", linewidth=0.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{names[i]}\n+/-{r['pcts'][i]:g}%" for i in order],
                               fontsize=8, rotation=0 if len(order) <= 6 else 35,
                               ha="center" if len(order) <= 6 else "right")
            ax.set_ylabel("Share of output variance (%)")
            ax.set_ylim(0, 105)
            cum = np.cumsum(pct[order])
            self.ax_cum = ax.twinx()
            self.ax_cum.plot(xs, cum, color="#c62828", marker="o", ms=4, lw=1.2)
            self.ax_cum.axhline(80, color="#c62828", ls=":", lw=0.8)
            self.ax_cum.set_ylim(0, 105)
            self.ax_cum.set_ylabel("Cumulative (%)", color="#c62828")
            self.ax_cum.tick_params(axis="y", colors="#c62828")
            for x_, v in zip(xs, pct[order]):     # value inside tall bars (clear of the
                inside = v > 12                    # cumulative markers), above short ones
                ax.text(x_, 0.5 * v if inside else v + 1.5, f"{v:.1f}", ha="center",
                        va="center" if inside else "bottom", fontsize=7,
                        color="white" if inside else "black")
            ax.legend(handles=[MplPolygon([[0, 0]], closed=True, fc="#1565c0"),
                               MplPolygon([[0, 0]], closed=True, fc="#ef6c00")],
                      labels=["output rises with it", "output falls with it"],
                      loc="center right", fontsize=7)
            ax.set_title(f"Pareto: what drives {label}\n(linear fit R² = {r2:.3f})",
                         fontsize=10)
            if r2 < 0.9:
                self._fit_note = (f"Note: the linear model explains only {100 * r2:.0f}% of "
                                  f"the variation (R² = {r2:.2f}), so the Pareto shares are "
                                  f"approximate -- the output responds nonlinearly to these "
                                  f"tolerances.")
        else:
            ax.text(0.5, 0.5, f"Pareto chart after {len(r['params']) + 2} solved trials",
                    transform=ax.transAxes, ha="center", va="center", color="#777777")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("Pareto", fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def write_csv(self, path):
        r = self.results
        c = r["context"]
        lu = r["length_unit"]
        with open(path, "w", newline="") as fh:
            fh.write(f"# {APP_NAME} v{APP_VERSION} ({APP_DATE})\n")
            fh.write(f"# Monte Carlo -- {r['preset']}; {len(r['rows'])} trials; "
                     f"{r['dist']}; seed {r['seed']}\n")
            fh.write(f"# Frequency: {c['f'] / 1e9:g} GHz; other inputs as in the main window "
                     f"when run (er={c['er']:g}, tan_delta={c['tand']:g}, "
                     f"sigma={c['sigma']:g} S/m; roughness "
                     f"{c['roughness'].describe() if c.get('roughness') else 'none'}); "
                     f"length unit {lu}\n")
            for p, pct in zip(r["params"], r["pcts"]):
                fh.write(f"# Varied: {p['label']} +/-{pct:g}%\n")
            out = self._output()
            par = self.pareto()
            if par is not None:
                order, pct, sign, r2 = par
                fh.write(f"# Pareto for {SweepDialog._output_title(out)} "
                         f"(share of variance, linear fit R^2 = {r2:.4f}):\n")
                for i in order:
                    fh.write(f"#   {r['params'][i]['label']}: {pct[i]:.2f}% "
                             f"({'+' if sign[i] >= 0 else '-'})\n")
            head = ["trial"]
            for p in r["params"]:
                head.append(p["label"] + (f" ({p['unit']})" if p["unit"] else ""))
            head += [SweepDialog._output_title(o) for o in self.outputs]
            fh.write(",".join(f'"{h}"' for h in head) + "\n")
            for i, row in enumerate(r["rows"]):
                vals, er, tand, sigma, f = monte_carlo_inputs(c, r["params"], r["deltas"][i])
                xs = []
                for p in r["params"]:
                    si = {"width_both": vals.get("w_b"), "er": er, "tand": tand,
                          "sigma": sigma, "freq": f}.get(p["kind"], vals.get(p["key"]))
                    xs.append(f"{si / p['to_si']:.9g}")
                line = f"{i + 1}," + ",".join(xs)
                if row is None:
                    why = r["errors"].get(i, "not solved").replace('"', "'")
                    fh.write(line + f',"skipped: {why}"\n')
                    continue
                fh.write(line + "," + ",".join(f"{row.get(o[0], np.nan) * o[3]:.9g}"
                                               for o in self.outputs) + "\n")
            sens = monte_carlo_sensitivity(r, self.outputs)
            if sens:
                fh.write("\n# Parameter sensitivity (all outputs): slope for +1 % on the "
                         "parameter, effect = 1-sigma change it causes alone, share of the "
                         "output's variance\n")
                head = ['"output"', '"unit"', '"slope unit"', '"fit R^2"']
                for nm in sens["names"]:
                    head += [f'"{nm} slope"', f'"{nm} effect"', f'"{nm} share (%)"']
                fh.write(",".join(head) + "\n")
                for o in self.outputs:
                    m = sens["metrics"].get(o[0])
                    if m is None:
                        continue
                    cells = [f'"{m["label"]}"', f'"{m["unit"]}"', f'"{m["slope_unit"]}"',
                             f"{m['r2']:.6f}"]
                    for i in range(len(sens["names"])):
                        cells += [f"{m['slope'][i]:.6g}", f"{m['effect'][i]:.6g}",
                                  f"{100 * m['share'][i]:.3f}"]
                    fh.write(",".join(cells) + "\n")

    def export_csv(self):
        if not self.results:
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
                                            title="Export Monte Carlo results")
        if path:
            self.write_csv(path)
            self._set_status(f"Saved {path}")



def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
