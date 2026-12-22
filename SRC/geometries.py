# geometries.py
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
geometries.py
=============

Parametric cross-section generators for common transmission-line
structures, built on top of bem_core.Geometry.

Sign / orientation convention used throughout (see bem_core.py docstring
for the full derivation):

  * A boundary segment's stored normal is always the *owning region's own
    outward normal* (pointing away from that region's material).
  * For a conductor that is fully surrounded by a region (an "island" /
    hole, e.g. a suspended trace, a wire, a ground plane as seen from the
    air around it, coax inner conductor) the correct point order, when
    walking the conductor's rectangle corners BL->TL->TR->BR->BL (i.e.
    clockwise on screen), gives that region's correct outward normal
    directly.
  * For a conductor that instead forms part of a region's own simple outer
    perimeter (e.g. a ground plane's top face as seen from the substrate
    sitting on it, or a coax outer shield as seen from the dielectric it
    contains) the correct order is the region's own standard
    counter-clockwise perimeter direction BL->BR->TR->TL->BL.
  * Dielectric-dielectric interface edges are given in region_a's own
    natural CCW perimeter direction; bem_core automatically reverses them
    for region_b.

All of this is implemented once in the small helpers below so the geometry
builders themselves just describe *which side faces which region*.
"""

from __future__ import annotations

import functools

import numpy as np
from bem_core import Geometry

COPPER_SIGMA = 5.8e7   # S/m


# ----------------------------------------------------------------------
# Low level helpers
# ----------------------------------------------------------------------

def circle_pts(center, radius, n=72):
    """CCW list of n points around a circle (angle 0 -> 2*pi)."""
    cx, cy = center
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cx + radius * np.cos(t), cy + radius * np.sin(t)) for t in theta]


def rect_poly_ccw(xmin, xmax, ymin, ymax):
    return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]


def _add_quad_conductor(geo: Geometry, conductor_idx, BL, TL, TR, BR, side_regions, mesh_len):
    """Shared implementation: add the 4 edges of a (possibly trapezoidal,
    not necessarily axis-aligned) quadrilateral conductor given its 4
    corners, walked clockwise (BL->TL->TR->BR->BL) which gives the correct
    "into the conductor" outward normal for whichever region borders each
    side -- this works for a slanted left/right edge exactly as well as an
    axis-aligned one, since the outward normal is computed from each edge's
    own direction vector (see bem_core._rotate_normal), not assumed to be
    horizontal/vertical.

    side_regions: dict with any of the keys 'left','top','right','bottom'
    mapped to a region index. A side with no entry is skipped (used when
    that face is not on the outer boundary of the modeled domain, which
    should not normally happen for a simple quadrilateral but is allowed).
    """
    edges = [('left', BL, TL), ('top', TL, TR), ('right', TR, BR), ('bottom', BR, BL)]
    for name, p1, p2 in edges:
        r = side_regions.get(name)
        if r is not None:
            geo.add_conductor_boundary(r, conductor_idx, [p1, p2], max_len=mesh_len, closed=False)


def add_rect_conductor(geo: Geometry, conductor_idx, xmin, xmax, ymin, ymax,
                        side_regions, mesh_len):
    """Add the 4 edges of an axis-aligned rectangular conductor. See
    _add_quad_conductor() for the edge/normal convention."""
    BL, TL, TR, BR = (xmin, ymin), (xmin, ymax), (xmax, ymax), (xmax, ymin)
    _add_quad_conductor(geo, conductor_idx, BL, TL, TR, BR, side_regions, mesh_len)


def trapezoid_top_width(w_bottom, t, etch_factor):
    """Top width of a subtractive-etch trapezoidal trace, given its base
    (bottom) width `w_bottom`, thickness `t`, and `etch_factor`.

    Subtractive PCB etching undercuts a copper trace from the sides as it
    etches down through the thickness. In the standard case the
    cross-section narrows from a wider base (at the original copper/
    laminate interface) to a narrower top (the etched, exposed face) --
    the usual trapezoid model used by PCB impedance/field-solver tools.
    "Etch factor" EF is the industry-standard way to parametrize how much:
    EF = t / b, where b is the lateral undercut *per side*, so

        w_top = w_bottom - 2 * t / EF

    A large positive EF (steep, nearly vertical sidewalls) means w_top ~
    w_bottom (close to rectangular); a small positive EF (shallow, sloped
    sidewalls) means more undercut and a more pronounced narrow-top
    trapezoid. EF around 1.5-4 is typical for standard PCB fabrication.

    A **negative** EF reverses the taper direction -- w_top > w_bottom, a
    wider top than bottom -- for processes where the undercut goes the
    other way (e.g. etch undercutting from beneath a resist/plating mask).
    The same formula handles it: with EF < 0, `-2*t/EF` is positive, so
    w_top comes out larger than w_bottom. The magnitude `|EF|` still
    controls how pronounced the taper is, the same way in either direction.

    `etch_factor == 0` is the sentinel for "disabled" (an ideal rectangular
    cross-section, i.e. w_top == w_bottom) and is handled by the caller,
    which should not call this function in that case; it's accepted here
    too (returning w_bottom unchanged) purely so callers can call it
    unconditionally if that's more convenient.
    """
    if etch_factor == 0:
        return w_bottom
    w_top = w_bottom - 2.0 * t / etch_factor
    if w_top <= 0:
        raise ValueError(
            f"Etch factor {etch_factor:g} with thickness {t:g} m etches away the entire "
            f"top of a {w_bottom:g} m wide trace (computed top width would be <= 0); use a "
            f"smaller-magnitude (less negative) etch factor, a thinner trace, or a wider trace.")
    return w_top


def resolve_trapezoid_top_width(w_bottom, t, etch_factor=0.0, w_top=0.0):
    """Resolve the actual top width to build a signal trace with, combining
    the two ways a trapezoid can be specified:

      - `w_top` > 0: use it directly as the top width, overriding
        `etch_factor` entirely. Works equally well for a narrower top
        (w_top < w_bottom, standard etchback) or a wider top (w_top >
        w_bottom, undercut) -- any positive value is a valid trapezoid.
      - otherwise, if `etch_factor` != 0: derive the top width from it via
        trapezoid_top_width() (positive EF narrows the top, negative EF
        widens it).
      - otherwise (both at their default/disabled value): return
        `w_bottom` unchanged -- an ideal rectangle.
    """
    if w_top > 0:
        return w_top
    if etch_factor != 0:
        return trapezoid_top_width(w_bottom, t, etch_factor)
    return w_bottom


def resolve_trace_widths(w, t, etch_factor=0.0, w_top=0.0, etchback=0.0, undercut=0.0):
    """(w_bottom, w_top) of a trace with nominal (artwork) width w.

      - TOP: reduced per edge by `etchback` (>= 0), or equivalently by
        t/etch_factor when an etch factor is given instead (a negative
        etch factor widens the top); giving both raises ValueError.
      - BOTTOM: reduced per edge by `undercut` (>= 0).
      - `w_top` > 0 (explicit top width) overrides all of the above for the
        top and keeps the bottom at w; it can't be combined with
        etchback/undercut.

    So top = w - 2*etchback (or w - 2*t/EF), bottom = w - 2*undercut.
    A width reduced to <= 0 raises ValueError. Nothing set -> (w, w)."""
    if etchback < 0 or undercut < 0:
        raise ValueError("Etchback and undercut are per-edge reductions and must be >= 0 "
                         "(enter different top/bottom widths for a trace that widens)")
    if w_top > 0:
        if etchback > 0 or undercut > 0:
            raise ValueError("An explicit top width can't be combined with etchback/undercut")
        return w, w_top
    if etch_factor != 0 and etchback > 0:
        raise ValueError("Give either an etch factor or an etchback dimension for the top "
                         "of the trace, not both")
    wt = trapezoid_top_width(w, t, etch_factor) if etch_factor != 0 else w - 2.0 * etchback
    wb = w - 2.0 * undercut
    for name, val, red in (("top", wt, (w - wt) / 2), ("bottom", wb, undercut)):
        if val <= 0:
            raise ValueError(f"A {red:g} m per-edge reduction leaves no {name} width on a "
                             f"{w:g} m wide trace ({name} width {val:g} m)")
    return wb, wt


def trapezoid_enabled(etch_factor=0.0, w_top=0.0):
    """True if either trapezoid-shape input (see resolve_trapezoid_top_width)
    is actually set, i.e. the trace should be built as a trapezoid rather
    than an ideal rectangle."""
    return (w_top > 0) or (etch_factor != 0)


def check_trapezoid_top_clearance(top_w, max_top_w, context):
    """Raise ValueError if a resolved top width would make a trace's top
    edge touch or overlap an adjacent conductor on the same copper layer
    (the other signal trace of a coupled pair, or a CPW ground finger) --
    only a concern for a *wider*-than-base top (an "undercut" taper, from a
    negative etch_factor or a w_top override larger than the base width);
    a narrower top only ever pulls the edge further away from a neighbor,
    so this never fires for the standard etchback direction."""
    if top_w >= max_top_w:
        raise ValueError(
            f"The resolved top width ({top_w:g} m) for {context} would make its top edge "
            f"touch or overlap an adjacent conductor on the same copper layer (needs a top "
            f"width less than {max_top_w:g} m). Use a smaller-magnitude (less negative) etch "
            f"factor, a smaller w_top override, or more spacing.")


def etched_ground_finger_top_width(g_w, w_nominal, w_etched, context="a CPW ground finger",
                                   where="top"):
    """Width (at its top or bottom) of a coplanar ground finger etched in
    the same process as its signal trace: the same per-edge reduction the
    signal trace got there, (w_nominal - w_etched)/2, applied to both of
    the finger's edges, i.e. g_w - (w_nominal - w_etched). Works for the
    top (etchback, or a legacy etch_factor / w_top) and for the bottom
    (undercut). Raises ValueError if that would remove the whole finger."""
    g = g_w - (w_nominal - w_etched)
    if g <= 0:
        raise ValueError(
            f"The etch applied to {context} ({(w_nominal - w_etched) / 2:g} m per edge) would "
            f"remove its entire {where} (finger width {g_w:g} m). Use a smaller etch "
            f"or wider ground fingers.")
    return g


def trapezoid_poly_ccw(x_center, w_bottom, w_top, ymin, ymax):
    """Corner points (BL, BR, TR, TL order, matching rect_poly_ccw) of a
    trapezoid centered at x_center, w_bottom wide at y=ymin, w_top wide at
    y=ymax. w_top == w_bottom reduces exactly to rect_poly_ccw's rectangle."""
    return [(x_center - w_bottom / 2.0, ymin), (x_center + w_bottom / 2.0, ymin),
            (x_center + w_top / 2.0, ymax), (x_center - w_top / 2.0, ymax)]


def add_trapezoid_conductor(geo: Geometry, conductor_idx, x_center, w_bottom, w_top, ymin, ymax,
                             side_regions, mesh_len):
    """Like add_rect_conductor, but the left/right edges slope inward from a
    wider w_bottom (at y=ymin) to a narrower w_top (at y=ymax) -- see
    trapezoid_top_width(). w_top == w_bottom reduces exactly to a
    rectangle (same 4 corner points add_rect_conductor would produce)."""
    BL = (x_center - w_bottom / 2.0, ymin)
    TL = (x_center - w_top / 2.0, ymax)
    TR = (x_center + w_top / 2.0, ymax)
    BR = (x_center + w_bottom / 2.0, ymin)
    _add_quad_conductor(geo, conductor_idx, BL, TL, TR, BR, side_regions, mesh_len)


def add_circle_conductor_hole(geo: Geometry, region_idx, conductor_idx, center, radius,
                               mesh_len, n=72):
    """Conductor fully surrounded by `region_idx` (a hole) -> CW order."""
    pts = circle_pts(center, radius, n=n)[::-1]
    geo.add_conductor_boundary(region_idx, conductor_idx, pts, max_len=mesh_len, closed=True)


def add_circle_conductor_outer(geo: Geometry, region_idx, conductor_idx, center, radius,
                                mesh_len, n=72):
    """Conductor that forms the region's own outer perimeter (region lives
    *inside* the conductor, e.g. a coax shield) -> CCW order."""
    pts = circle_pts(center, radius, n=n)
    geo.add_conductor_boundary(region_idx, conductor_idx, pts, max_len=mesh_len, closed=True)


def _param_along(p1, p2, t0, t1):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)
    a = p1 + (p2 - p1) * t0
    b = p1 + (p2 - p1) * t1
    return tuple(a), tuple(b)


def add_rect_region_interface(geo: Geometry, region_a, region_b, xmin, xmax, ymin, ymax,
                               sides, mesh_len, gaps=None):
    """Add the interface edges of region_a's own rectangle (CCW order
    BL->BR->TR->TL->BL) that border region_b, skipping fractional
    sub-intervals ("gaps", t in [0,1] along that particular edge) that are
    already covered by a conductor added separately.

    sides: iterable of side names among {'bottom','right','top','left'}
    gaps: optional dict side_name -> list of (t0, t1) sub-intervals to
          EXCLUDE from that edge (already-covered-by-conductor regions).
    """
    BL, BR, TR, TL = (xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)
    edge_defs = {'bottom': (BL, BR), 'right': (BR, TR), 'top': (TR, TL), 'left': (TL, BL)}
    gaps = gaps or {}
    for name in sides:
        p1, p2 = edge_defs[name]
        excl = sorted(gaps.get(name, []))
        # build the list of surviving [t0,t1] sub-intervals of [0,1]
        cursor = 0.0
        survive = []
        for (g0, g1) in excl:
            if g0 > cursor:
                survive.append((cursor, g0))
            cursor = max(cursor, g1)
        if cursor < 1.0:
            survive.append((cursor, 1.0))
        for (t0, t1) in survive:
            if t1 - t0 < 1e-9:
                continue
            a, b = _param_along(p1, p2, t0, t1)
            geo.add_interface_boundary(region_a, region_b, [a, b], max_len=mesh_len, closed=False)


# ----------------------------------------------------------------------
# Soldermask / conformal coating
# ----------------------------------------------------------------------
#
# A real PCB's exposed top copper (traces, and on CPW the coplanar ground
# fingers too) is normally covered by a thin dielectric layer -- soldermask
# (a.k.a. solder resist) on a bare board, or a conformal coating after
# assembly -- that sits between the copper/substrate surface and the open
# air above. Parametrized the same way as Polar Instruments' SI8000-style
# "coated" structures:
#
#   C1 (`mask_c1`) : coating thickness above the substrate, away from the
#                    conductors
#   C2 (`mask_c2`) : coating thickness above the top of each top-layer
#                    conductor
#   CEr / tan_delta (`mask_er`, `mask_tand`)
#
# C2 > 0 -> CONFORMAL model (see add_top_layer_surface()): the coating follows
# each conductor's contour. Its outer surface over a conductor is the
# conductor's trapezoid/rectangle offset outward by C2 (top face raised by
# C2, sidewalls pushed out by C2 along their own normals, mitered corners),
# extended down until it meets the flat C1-thick layer over the bare
# substrate. Where neighboring conductors are closer than ~2*C2 these
# "bumps" merge and the coating fills the gap. If C1 >= T + C2 the bumps
# disappear under the flat layer: the coating is planarized at thickness
# C1 everywhere (so the actual coating above the trace becomes C1 - T,
# reported as such). C1 = 0 is allowed: the coating then exists only as
# the bumps around the conductors, with bare substrate between them. An
# undercut (wider-top) trace's overhang is filled with coating beneath it
# (the bump's outer side drops vertically from the offset top corner).
#
# C2 = 0 -> FLAT-SLAB model (the original behavior of this feature): a
# single flat slab C1 thick over the whole substrate. A C1 thinner than the
# trace leaves the trace poking up through it ('partial' -- sides split at
# the slab's top surface, top face bare); a C1 thicker than the trace buries
# it ('full'). Both models, and the bare case, are built by
# add_top_layer_surface().
#
# C1 = C2 = 0 (the default) disables the feature entirely, reproducing the
# original mask-less behavior exactly.

DEFAULT_MASK_ER = 3.3     # typical PCB soldermask (e.g. LPI green) at ~1 GHz
DEFAULT_MASK_TAND = 0.020  # typical PCB soldermask loss tangent


def mask_enabled(mask_c1=0.0, mask_c2=0.0):
    """True if a soldermask/conformal-coating layer should actually be
    built (either thickness > 0); C1 == C2 == 0 (the default) disables it
    entirely."""
    return mask_c1 > 0 or mask_c2 > 0


def validate_coating(mask_c1, mask_c2):
    if mask_c1 < 0 or mask_c2 < 0:
        raise ValueError("Coating thicknesses C1 (above substrate) and C2 (above trace) "
                         "must be >= 0")


def mask_width_at(w_bottom, w_top, ymin, ymax, y):
    """Linearly-interpolated conductor cross-section width at height y, for
    a (possibly trapezoidal -- w_bottom==w_top for an untapered/rectangular
    conductor) profile that is w_bottom wide at y=ymin and w_top wide at
    y=ymax. Used to find a trace's or ground finger's width exactly at the
    soldermask's own top surface, for the 'partial' coverage case where the
    conductor pokes up through a too-thin mask."""
    if ymax <= ymin:
        return w_bottom
    frac = (y - ymin) / (ymax - ymin)
    frac = min(max(frac, 0.0), 1.0)
    return w_bottom + (w_top - w_bottom) * frac


# ---- conformal coating (C2 > 0) ---------------------------------------

def _coating_bump(x_center, w_bottom, w_top, ybase, t, c2):
    """Outer contour of the conformal coating around one trapezoidal (or
    rectangular) conductor sitting on y = ybase, as an x-monotone "mesa":
    returns (xa, xb, xc, xd, ytop) for the polyline
        (xa, ybase) -> (xb, ytop) -> (xc, ytop) -> (xd, ybase)
    i.e. each sidewall offset outward by c2 along its own normal, the top
    face raised by c2 (mitered corners), and the offset sidewalls extended
    down to the substrate surface. An overhanging (undercut, wider-top)
    side is replaced by a vertical drop from the offset top corner, so the
    contour stays a function of x (the overhang is coating-filled)."""
    BL = np.array([x_center - w_bottom / 2.0, ybase])
    TL = np.array([x_center - w_top / 2.0, ybase + t])
    TR = np.array([x_center + w_top / 2.0, ybase + t])
    BR = np.array([x_center + w_bottom / 2.0, ybase])
    ytop = ybase + t + c2

    dL = TL - BL
    nL = np.array([-dL[1], dL[0]]) / np.hypot(*dL)      # outward (left)
    P = BL + c2 * nL
    TLo = P + ((ytop - P[1]) / dL[1]) * dL
    FL = P + ((ybase - P[1]) / dL[1]) * dL

    dR = TR - BR
    nR = np.array([dR[1], -dR[0]]) / np.hypot(*dR)      # outward (right)
    Q = BR + c2 * nR
    TRo = Q + ((ytop - Q[1]) / dR[1]) * dR
    FR = Q + ((ybase - Q[1]) / dR[1]) * dR

    xb, xc = TLo[0], TRo[0]
    xa = min(FL[0], xb)
    xd = max(FR[0], xc)
    return xa, xb, xc, xd, ytop


def _coating_runs(xmin, xmax, ybase, c1, bumps):
    """Upper envelope of the flat C1 layer (y = ybase + c1) and every
    conductor's coating bump, split into "runs" where the coating has
    nonzero thickness (only more than one run when c1 == 0).

    Returns a list of polylines, one per run, each going left to right
    from (x_start, ybase) over the coating's outer surface to
    (x_end, ybase) -- i.e. exactly that run's coating/air boundary
    (including any vertical walls), with collinear points removed."""
    yflat = ybase + c1
    segs = [(xmin, yflat, xmax, yflat)]
    for (xa, xb, xc, xd, ytop) in bumps:
        if xb > xa:
            segs.append((xa, ybase, xb, ytop))
        segs.append((xb, ytop, xc, ytop))
        if xd > xc:
            segs.append((xc, ytop, xd, ybase))

    span = xmax - xmin
    tolx = 1e-12 * span
    heights = [b[4] - ybase for b in bumps] + [c1]
    toly = 1e-9 * max(max(heights), 1e-15)

    def val(s, x):
        x0, y0, x1, y1 = s
        if x < x0 - tolx or x > x1 + tolx:
            return None
        if x1 - x0 <= tolx:
            return max(y0, y1)
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    cands = {xmin, xmax}
    for s in segs:
        for x in (s[0], s[2]):
            if xmin <= x <= xmax:
                cands.add(x)
    for i in range(len(segs)):
        x0, y0, x1, y1 = segs[i]
        k1 = (y1 - y0) / (x1 - x0)
        for j in range(i + 1, len(segs)):
            u0, v0, u1, v1 = segs[j]
            k2 = (v1 - v0) / (u1 - u0)
            if abs(k1 - k2) < 1e-15:
                continue
            # y0 + k1 (x - x0) = v0 + k2 (x - u0)
            x = (v0 - y0 + k1 * x0 - k2 * u0) / (k1 - k2)
            if max(x0, u0) - tolx <= x <= min(x1, u1) + tolx and xmin <= x <= xmax:
                cands.add(x)
    xs = sorted(cands)
    merged = [xs[0]]
    for x in xs[1:]:
        if x - merged[-1] > tolx:
            merged.append(x)
    xs = merged

    intervals = []   # (xl, yl, xr, yr, coated)
    for xl, xr in zip(xs[:-1], xs[1:]):
        xm = 0.5 * (xl + xr)
        best, best_v = None, -np.inf
        for s in segs:
            v = val(s, xm)
            if v is not None and v > best_v:
                best, best_v = s, v
        x0, y0, x1, y1 = best
        k = (y1 - y0) / (x1 - x0)
        yl = y0 + k * (xl - x0)
        yr = y0 + k * (xr - x0)
        intervals.append((xl, yl, xr, yr, best_v > ybase + toly))

    runs, cur = [], None
    for (xl, yl, xr, yr, coated) in intervals:
        if coated:
            if cur is None:
                cur = [(xl, ybase)]
            cur.extend([(xl, yl), (xr, yr)])
        elif cur is not None:
            cur.append((cur[-1][0], ybase))
            runs.append(cur)
            cur = None
    if cur is not None:
        cur.append((cur[-1][0], ybase))
        runs.append(cur)

    def simplify(pts):
        out = []
        for p in pts:
            if out and abs(p[0] - out[-1][0]) <= tolx and abs(p[1] - out[-1][1]) <= toly:
                continue
            out.append(p)
        changed = True
        while changed and len(out) > 2:
            changed = False
            for i in range(1, len(out) - 1):
                (ax, ay), (bx, by), (cx, cy) = out[i - 1], out[i], out[i + 1]
                cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                scale = max(np.hypot(bx - ax, by - ay) * np.hypot(cx - ax, cy - ay), 1e-300)
                if abs(cross) / scale < 1e-12:
                    del out[i]
                    changed = True
                    break
        return out

    return [simplify(r) for r in runs]


def _graded_points(pts, size_fn, xbreaks=()):
    """Subdivide a polyline so that element length near a point p is about
    size_fn(p). Returns the refined vertex list (each consecutive pair
    becomes one boundary element).

    Each edge is first split at the given x positions (where size_fn's
    grading changes slope), then every piece is marched from its finer end
    toward its coarser end -- so the result depends only on the piece's
    geometry, not on the direction it's traversed in, and a mirror-
    symmetric structure gets a mirror-symmetric mesh (keeping e.g. a
    coupled pair's two self-capacitances exactly equal)."""
    def subdivide(p, q):
        L = float(np.hypot(*(q - p)))
        if size_fn(q) < size_fn(p):
            return [p + (q - p) * (1.0 - f) for f in subdivide_fracs(q, p, L)[::-1][1:]]
        return [p + (q - p) * f for f in subdivide_fracs(p, q, L)[1:]]

    def subdivide_fracs(p, q, L):
        ss = [0.0]
        while ss[-1] < L:
            ss.append(ss[-1] + size_fn(p + (q - p) * (ss[-1] / L)))
        if len(ss) > 2 and (ss[-1] - L) > 0.5 * (ss[-1] - ss[-2]):
            ss.pop()
        return [s / ss[-1] for s in ss]

    out = [np.asarray(pts[0], float)]
    for p, q in zip(pts[:-1], pts[1:]):
        p = np.asarray(p, float)
        q = np.asarray(q, float)
        if float(np.hypot(*(q - p))) <= 0:
            continue
        cut = [p]
        if abs(q[0] - p[0]) > 0:
            fr = sorted((xb - p[0]) / (q[0] - p[0]) for xb in xbreaks)
            cut += [p + (q - p) * f for f in fr if 1e-9 < f < 1 - 1e-9]
        cut.append(q)
        for c0, c1 in zip(cut[:-1], cut[1:]):
            if float(np.hypot(*(c1 - c0))) > 0:        # (coincident break points)
                out.extend(subdivide(c0, c1))
        out[-1] = q
    return [tuple(x) for x in out]


def add_top_layer_surface(geo: Geometry, sub_region, air_region, mask_region,
                          xmin, xmax, ybase, conductors, c1, c2, fine_len, coarse_len,
                          grow=0.25):
    """Build everything on and above the substrate's top surface y = ybase
    for the microstrip/CPW-family presets: the boundaries of every
    top-layer conductor, the substrate's own top-surface interface, and --
    if mask_region is not None -- the soldermask/coating with its outer
    surface. Three cases (see the section comment above):

      mask_region is None : bare -- conductor faces and the substrate top
                            border air.
      c2 > 0              : conformal coating (C1 over bare substrate, C2
                            over each conductor, following its contour).
      c2 == 0, c1 > 0     : flat slab C1 thick; a conductor taller than C1
                            pokes through it (sides split at y = ybase + C1,
                            top face bare), one exactly C1 tall is flush
                            (sides coated, top bare), a shorter one is buried.

    conductors : list of (conductor_idx, x_center, w_bottom, w_top, t),
                 each sitting on y = ybase.
    Mesh: conductor faces at fine_len; the substrate-top and coating-
    surface interfaces graded from fine_len within the conductors' overall
    x-span, growing linearly (by `grow` per unit distance) to coarse_len
    away from it -- so the strong fields right beside a conductor are
    resolved without meshing the whole truncated width finely.

    Sets and returns geo.coating_info: dict(mode, c1, c2, top_y,
    over_conductor={idx: coating thickness above that conductor's top
    (negative = conductor pokes through a flat slab)}, planarized)."""
    tolx = 1e-12 * (xmax - xmin)
    feet = sorted((xc - wb / 2.0, xc + wb / 2.0) for (_, xc, wb, wt, t) in conductors)

    if mask_region is None:
        mode = 'none'
    elif c2 > 0:
        mode = 'conformal'
    else:
        mode = 'flat'

    if mode == 'conformal':
        bumps = [_coating_bump(xc, wb, wt, ybase, t, c2) for (_, xc, wb, wt, t) in conductors]
        act_lo = min(b[0] for b in bumps)
        act_hi = max(b[3] for b in bumps)
    else:
        act_lo = min(a for a, b in feet)
        act_hi = max(b for a, b in feet)

    def size_fn(p):
        x = p[0]
        d = act_lo - x if x < act_lo else (x - act_hi if x > act_hi else 0.0)
        return min(coarse_len, fine_len + grow * d)

    def iface(region_a, region_b, pts):
        geo.add_interface_boundary(region_a, region_b,
                                   _graded_points(pts, size_fn, (act_lo, act_hi)), closed=False)

    # ---- conductor boundaries ----------------------------------------
    yf = ybase + c1
    for (idx, xc, wb, wt, t) in conductors:
        BL = (xc - wb / 2.0, ybase)
        TL = (xc - wt / 2.0, ybase + t)
        TR = (xc + wt / 2.0, ybase + t)
        BR = (xc + wb / 2.0, ybase)
        tol = 1e-9 * t
        if mode == 'none':
            sides = {'left': air_region, 'top': air_region, 'right': air_region}
        elif mode == 'conformal' or c1 > t + tol:
            sides = {'left': mask_region, 'top': mask_region, 'right': mask_region}
        elif abs(c1 - t) <= tol:
            sides = {'left': mask_region, 'top': air_region, 'right': mask_region}
        else:
            # flat slab thinner than the conductor: split each side at yf
            w_mid = mask_width_at(wb, wt, ybase, ybase + t, yf)
            ML = (xc - w_mid / 2.0, yf)
            MR = (xc + w_mid / 2.0, yf)
            for r, p, q in ((mask_region, BL, ML), (air_region, ML, TL), (air_region, TL, TR),
                            (air_region, TR, MR), (mask_region, MR, BR), (sub_region, BR, BL)):
                geo.add_conductor_boundary(r, idx, [p, q], max_len=fine_len, closed=False)
            continue
        sides['bottom'] = sub_region
        _add_quad_conductor(geo, idx, BL, TL, TR, BR, sides, fine_len)

    # ---- coating outer surface (coating <-> air) ----------------------
    # region_a = coating, walked right to left so its interior is on the
    # left (see bem_core._rotate_normal)
    if mode == 'conformal':
        runs = _coating_runs(xmin, xmax, ybase, c1, bumps)
        for run in runs:
            geo.add_region_fill(mask_region, run)
            iface(mask_region, air_region, run[::-1])
        coated_spans = [(r[0][0], r[-1][0]) for r in runs]
        top_y = max(max(p[1] for p in r) for r in runs)
    elif mode == 'flat':
        geo.add_region_fill(mask_region, rect_poly_ccw(xmin, xmax, ybase, yf))
        # the slab's top line, minus wherever a conductor passes through it
        holes = []
        for (idx, xc, wb, wt, t) in conductors:
            if c1 <= t + 1e-9 * t:
                w_mid = mask_width_at(wb, wt, ybase, ybase + t, min(yf, ybase + t))
                holes.append((xc - w_mid / 2.0, xc + w_mid / 2.0))
        holes.sort()
        pieces, cur = [], xmin
        for a, b in holes:
            if a - cur > tolx:
                pieces.append((cur, a))
            cur = max(cur, b)
        if xmax - cur > tolx:
            pieces.append((cur, xmax))
        for a, b in pieces[::-1]:
            pts = [(b, yf), (a, yf)]
            if abs(b - xmax) <= tolx:
                pts.insert(0, (xmax, ybase))
            if abs(a - xmin) <= tolx:
                pts.append((xmin, ybase))
            iface(mask_region, air_region, pts)
        coated_spans = [(xmin, xmax)]
        top_y = yf
    else:
        coated_spans = []
        top_y = ybase

    # ---- substrate top surface (y = ybase) ----------------------------
    # conductor footprints excluded; under the coating it borders the
    # coating, elsewhere bare air. region_a = substrate, walked right to
    # left (substrate interior below).
    cuts = {xmin, xmax}
    for a, b in feet + coated_spans:
        cuts.update((a, b))
    cuts = sorted(x for x in cuts if xmin <= x <= xmax)
    for xl, xr in zip(cuts[:-1], cuts[1:]):
        if xr - xl <= tolx:
            continue
        xm = 0.5 * (xl + xr)
        if any(a <= xm <= b for a, b in feet):
            continue
        coated = any(a <= xm <= b for a, b in coated_spans)
        iface(sub_region, mask_region if coated else air_region, [(xr, ybase), (xl, ybase)])

    # ---- bookkeeping --------------------------------------------------
    def env(x):
        v = ybase + c1
        if mode == 'conformal':
            for (xa, xb, xc_, xd, ytop) in bumps:
                if xb <= x <= xc_:
                    v = max(v, ytop)
                elif xa <= x < xb:
                    v = max(v, ybase + (ytop - ybase) * (x - xa) / (xb - xa))
                elif xc_ < x <= xd:
                    v = max(v, ytop + (ybase - ytop) * (x - xc_) / (xd - xc_))
        return v

    over = {} if mode == 'none' else {idx: env(xc) - (ybase + t)
                                      for (idx, xc, wb, wt, t) in conductors}
    planarized = mode == 'conformal' and all(c1 >= t + c2 - 1e-12 * t
                                             for (_, _, _, _, t) in conductors)
    info = dict(mode=mode, c1=c1, c2=c2, top_y=top_y, over_conductor=over,
                planarized=planarized)
    geo.coating_info = info
    return info

# ----------------------------------------------------------------------
# Microstrip
# ----------------------------------------------------------------------

def build_microstrip(w, h, t, er, tand, sigma=COPPER_SIGMA, gnd_t=None,
                      wsub_factor=14.0, mesh_density=24, etch_factor=0.0, w_top=0.0,
                      etchback=0.0, undercut=0.0,
                      mask_c1=0.0, mask_c2=0.0, mask_er=DEFAULT_MASK_ER,
                  mask_tand=DEFAULT_MASK_TAND):
    """Single trace over a ground plane, substrate of relative permittivity
    er and loss tangent tand. All dimensions in meters.

    w   : trace width at the base (the substrate footprint) -- unaffected
          by etch_factor/w_top; see below.
    h   : substrate thickness
    t   : trace (copper) thickness
    gnd_t: ground-plane thickness (defaults to same as trace)
    wsub_factor : substrate half-model width, as a multiple of (w + 2h),
                  wide enough that truncating it to air has negligible
                  effect on the field solution.
    mesh_density: elements across the trace width (finer -> more accurate,
                  slower).
    etch_factor : if != 0, the signal trace is modeled as a subtractive-etch
                  trapezoid instead of an ideal rectangle -- positive narrows
                  the top (away from the substrate) relative to the base,
                  negative widens it (undercut) -- see
                  geometries.trapezoid_top_width(). Ignored if w_top > 0.
                  0 (the default) is an ideal rectangular trace, unchanged
                  from this solver's original behavior.
    w_top       : if > 0, the top width directly (overriding etch_factor) --
                  may be smaller OR larger than w, i.e. either taper
                  direction. 0 (the default) derives the top width from
                  etch_factor instead (or leaves the trace rectangular if
                  etch_factor is also 0).
    mask_c1     : soldermask/conformal-coating thickness above the bare
                  substrate (Polar "C1").
    mask_c2     : coating thickness above the top of the trace (Polar
                  "C2"). C2 > 0 builds a conformal coating that follows the
                  trace contour; C2 = 0 builds a flat slab C1 thick (which
                  the trace pokes through if C1 < t). See geometries.py's
                  "Soldermask / conformal coating" section. C1 = C2 = 0
                  (the default) disables the coating entirely.
    mask_er, mask_tand : coating relative permittivity / loss tangent.
    """
    if gnd_t is None:
        gnd_t = t
    Wsub = wsub_factor * (w + 2 * h)
    Half = Wsub / 2.0

    fine = max(w, 1e-9) / mesh_density
    coarse = max(fine * 4.0, Half / (mesh_density * 3))

    geo = Geometry()
    air = geo.add_region('air', eps_r=1.0)
    sub = geo.add_region('substrate', eps_r=er, tan_delta=tand)
    geo.add_region_fill(sub, rect_poly_ccw(-Half, Half, 0.0, h))

    validate_coating(mask_c1, mask_c2)
    mask = None
    if mask_enabled(mask_c1, mask_c2):
        mask = geo.add_region('soldermask', eps_r=mask_er, tan_delta=mask_tand)
    top_conds = []   # (conductor_idx, x_center, w_bottom, w_top, t) on the top copper layer

    gnd_poly = rect_poly_ccw(-Half, Half, -gnd_t, 0.0)
    gnd = geo.add_conductor('ground', gnd_poly, is_ground=True, conductivity=sigma)

    # ground plane: top face touches substrate, other 3 faces touch air
    # (the mask, if any, sits above the substrate's top surface, well away
    # from the ground plane underneath it -- unaffected)
    add_rect_conductor(geo, gnd, -Half, Half, -gnd_t, 0.0,
                        {'left': air, 'right': air, 'bottom': air, 'top': sub},
                        mesh_len=coarse)

    # signal trace (its boundary is built by add_top_layer_surface() below)
    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    top_w_for_zoom = top_w
    sig_poly = trapezoid_poly_ccw(0.0, wb, top_w, h, h + t)
    sig = geo.add_conductor('signal', sig_poly, conductivity=sigma)
    top_conds.append((sig, 0.0, wb, top_w, t))

    # substrate's left & right sides are its own vertical truncation edges
    # -> always open air (any coating sits on top, with its own sides);
    # its top surface is built by add_top_layer_surface() below.
    add_rect_region_interface(geo, sub, air, -Half, Half, 0.0, h,
                               sides=('left', 'right'), mesh_len=coarse)

    # trace(s)/fingers, substrate top surface and soldermask/coating (if any)
    coat = add_top_layer_surface(geo, sub, air, mask, -Half, Half, h, top_conds,
                                 mask_c1, mask_c2, fine, coarse)
    mask_top_y_build = coat['top_y']

    zoom_x = max(4 * h, 3 * max(w, top_w_for_zoom))
    zoom_y_top = max(h + t, mask_top_y_build) + 0.7 * h
    geo.set_plot_focus(-zoom_x, zoom_x, -2.5 * gnd_t, zoom_y_top)
    return geo


def build_coupled_microstrip(w, s, h, t, er, tand, sigma=COPPER_SIGMA, gnd_t=None,
                              wsub_factor=14.0, mesh_density=24, etch_factor=0.0, w_top=0.0,
                              etchback=0.0, undercut=0.0,
                              mask_c1=0.0, mask_c2=0.0, mask_er=DEFAULT_MASK_ER,
                  mask_tand=DEFAULT_MASK_TAND):
    """Two identical parallel traces (edge-to-edge gap s) over a common
    ground plane -- e.g. a differential microstrip pair.

    etch_factor : if != 0, both signal traces are modeled as a subtractive-
                  etch trapezoid (see build_microstrip() /
                  geometries.trapezoid_top_width()) instead of an ideal
                  rectangle -- positive narrows the top, negative widens it
                  (undercut). Ignored if w_top > 0. 0 (the default) is the
                  original rectangular behavior. w is still the base
                  (footprint) width, s the base-to-base edge gap --
                  unaffected by etch_factor/w_top.
    w_top       : if > 0, the top width directly (overriding etch_factor);
                  may be smaller or larger than w. A top width too wide for
                  the gap (the two traces' tops would touch/overlap) raises
                  a clear error rather than building invalid geometry.
    mask_c1, mask_c2, mask_er, mask_tand : optional soldermask/conformal coating over
                  both signal traces -- see build_microstrip() and
                  geometries.py's "Soldermask / conformal coating" section.
                  C1 = C2 = 0 (the default) disables it.
    """
    if gnd_t is None:
        gnd_t = t
    Wsub = wsub_factor * (2 * w + s + 2 * h)
    Half = Wsub / 2.0

    fine = max(min(w, s), 1e-9) / mesh_density
    coarse = max(fine * 4.0, Half / (mesh_density * 3))

    x1a, x1b = -(s / 2 + w), -(s / 2)          # trace 1 (left)
    x2a, x2b = (s / 2), (s / 2 + w)             # trace 2 (right)
    x1c, x2c = (x1a + x1b) / 2.0, (x2a + x2b) / 2.0

    geo = Geometry()
    air = geo.add_region('air', eps_r=1.0)
    sub = geo.add_region('substrate', eps_r=er, tan_delta=tand)
    geo.add_region_fill(sub, rect_poly_ccw(-Half, Half, 0.0, h))

    validate_coating(mask_c1, mask_c2)
    mask = None
    if mask_enabled(mask_c1, mask_c2):
        mask = geo.add_region('soldermask', eps_r=mask_er, tan_delta=mask_tand)
    top_conds = []   # (conductor_idx, x_center, w_bottom, w_top, t) on the top copper layer

    gnd_poly = rect_poly_ccw(-Half, Half, -gnd_t, 0.0)
    gnd = geo.add_conductor('ground', gnd_poly, is_ground=True, conductivity=sigma)
    add_rect_conductor(geo, gnd, -Half, Half, -gnd_t, 0.0,
                        {'left': air, 'right': air, 'bottom': air, 'top': sub}, mesh_len=coarse)

    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    check_trapezoid_top_clearance(top_w, s + w, "the coupled signal traces (across gap s)")
    top_w_for_zoom = top_w
    sig1 = geo.add_conductor('signal_1', trapezoid_poly_ccw(x1c, wb, top_w, h, h + t),
                              conductivity=sigma)
    sig2 = geo.add_conductor('signal_2', trapezoid_poly_ccw(x2c, wb, top_w, h, h + t),
                              conductivity=sigma)
    top_conds.append((sig1, x1c, wb, top_w, t))
    top_conds.append((sig2, x2c, wb, top_w, t))

    add_rect_region_interface(geo, sub, air, -Half, Half, 0.0, h,
                               sides=('left', 'right'), mesh_len=coarse)

    # trace(s)/fingers, substrate top surface and soldermask/coating (if any)
    coat = add_top_layer_surface(geo, sub, air, mask, -Half, Half, h, top_conds,
                                 mask_c1, mask_c2, fine, coarse)
    mask_top_y_build = coat['top_y']

    zoom_x = max(4 * h, 1.8 * (2 * max(w, top_w_for_zoom) + s))
    zoom_y_top = max(h + t, mask_top_y_build) + 0.7 * h
    geo.set_plot_focus(-zoom_x, zoom_x, -2.5 * gnd_t, zoom_y_top)
    return geo


def build_cpw(w, s, g_w, h, t, er, tand, sigma=COPPER_SIGMA,
              backside_ground=False, gnd_t=None, wsub_factor=8.0, mesh_density=24,
              etch_factor=0.0, w_top=0.0, etchback=0.0, undercut=0.0,
              mask_c1=0.0, mask_c2=0.0, mask_er=DEFAULT_MASK_ER,
                  mask_tand=DEFAULT_MASK_TAND):
    """Coplanar waveguide: signal trace with two coplanar ground fingers,
    all on top of a (finite-width, finite-thickness) substrate.

    w   : signal trace width
    s   : gap, signal edge to ground finger edge
    g_w : ground finger width (each)
    h   : substrate thickness
    t   : metal thickness
    backside_ground: also add a full-width ground plane under the
                     substrate (a.k.a. CPWG / grounded CPW).
    wsub_factor: extra substrate width, as a multiple of the total top
                 metal span (w+2s+2g_w), added on each side beyond the
                 ground fingers' outer edges.
    etch_factor : if != 0, the signal trace AND both ground fingers are
                  modeled as subtractive-etch trapezoids (same lateral etch
                  t/EF on every copper edge, so each finger keeps its base
                  width g_w and base gap s) --
                  positive narrows the top, negative widens it (undercut).
                  Ignored if w_top > 0. 0 (the default) is the original
                  rectangular behavior.
    w_top       : if > 0, the signal trace's top width directly (overriding
                  etch_factor); may be smaller or larger than w. The ground
                  fingers get the same per-edge etch, (w - w_top)/2. A top
                  width that would close the top gap between the trace and
                  a (likewise etched) ground finger, or etch a finger away
                  entirely, raises a clear error rather than building
                  invalid geometry.
    mask_c1, mask_c2, mask_er, mask_tand : optional soldermask/conformal coating over
                  the signal trace AND the two coplanar ground fingers (all
                  on the same top copper layer) -- see build_microstrip()
                  and geometries.py's "Soldermask / conformal coating"
                  section. C1 = C2 = 0 (the default) disables it.
    """
    if gnd_t is None:
        gnd_t = t
    span = w + 2 * s + 2 * g_w
    extra = wsub_factor * span / 2.0
    outerL = -(span / 2.0) - extra
    outerR = (span / 2.0) + extra
    Wsub = outerR - outerL

    fine = max(min(w, s), 1e-9) / mesh_density
    coarse = max(fine * 4.0, Wsub / (mesh_density * 3))

    xlg_a, xlg_b = -(w / 2 + s + g_w), -(w / 2 + s)   # left ground finger
    xrg_a, xrg_b = (w / 2 + s), (w / 2 + s + g_w)     # right ground finger

    geo = Geometry()
    air = geo.add_region('air', eps_r=1.0)
    sub = geo.add_region('substrate', eps_r=er, tan_delta=tand)
    geo.add_region_fill(sub, rect_poly_ccw(outerL, outerR, 0.0, h))

    validate_coating(mask_c1, mask_c2)
    mask = None
    if mask_enabled(mask_c1, mask_c2):
        mask = geo.add_region('soldermask', eps_r=mask_er, tan_delta=mask_tand)
    top_conds = []   # (conductor_idx, x_center, w_bottom, w_top, t) on the top copper layer

    # etched (trapezoidal) cross-section: the signal trace and both ground
    # fingers are etched in the same process, so they get the same lateral
    # etch per edge (see etched_ground_finger_top_width())
    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    g_top = etched_ground_finger_top_width(g_w, w, top_w)
    g_bot = etched_ground_finger_top_width(g_w, w, wb, where="bottom")
    # top gap between the signal's and the finger's (both etched) top
    # edges is s + (w - top_w); must stay open if the top is wider than w
    check_trapezoid_top_clearance(top_w, w + s, "the signal trace (vs. its ground fingers)")
    top_w_for_zoom = top_w

    xlg_c, xrg_c = (xlg_a + xlg_b) / 2.0, (xrg_a + xrg_b) / 2.0
    gL = geo.add_conductor('ground_L', trapezoid_poly_ccw(xlg_c, g_bot, g_top, h, h + t),
                            is_ground=True, conductivity=sigma)
    gR = geo.add_conductor('ground_R', trapezoid_poly_ccw(xrg_c, g_bot, g_top, h, h + t),
                            is_ground=True, conductivity=sigma)
    top_conds.append((gL, xlg_c, g_bot, g_top, t))
    top_conds.append((gR, xrg_c, g_bot, g_top, t))

    sig = geo.add_conductor('signal', trapezoid_poly_ccw(0.0, wb, top_w, h, h + t),
                             conductivity=sigma)
    top_conds.append((sig, 0.0, wb, top_w, t))

    # substrate's own left/right truncation sides (and its underside, when
    # there's no backside ground) are always open air; its top surface,
    # the top-layer conductors and any coating are built by
    # add_top_layer_surface() below.
    if backside_ground:
        gnd_poly = rect_poly_ccw(outerL, outerR, -gnd_t, 0.0)
        gnd = geo.add_conductor('ground_back', gnd_poly, is_ground=True, conductivity=sigma)
        add_rect_conductor(geo, gnd, outerL, outerR, -gnd_t, 0.0,
                            {'left': air, 'right': air, 'bottom': air, 'top': sub}, mesh_len=coarse)
        add_rect_region_interface(geo, sub, air, outerL, outerR, 0.0, h,
                                   sides=('left', 'right'), mesh_len=coarse)
    else:
        add_rect_region_interface(geo, sub, air, outerL, outerR, 0.0, h,
                                   sides=('left', 'right', 'bottom'), mesh_len=coarse)

    # trace(s)/fingers, substrate top surface and soldermask/coating (if any)
    coat = add_top_layer_surface(geo, sub, air, mask, outerL, outerR, h, top_conds,
                                 mask_c1, mask_c2, fine, coarse)
    mask_top_y_build = coat['top_y']

    span_for_zoom = span + 2 * max(0.0, top_w_for_zoom - w)
    zoom_x = 1.6 * (span_for_zoom / 2.0 + extra * 0.15) if extra > 0 else 1.6 * span_for_zoom / 2.0
    zoom_x = max(zoom_x, 1.3 * span_for_zoom / 2.0)
    zoom_y_top = max(h + t, mask_top_y_build) + 0.7 * h
    geo.set_plot_focus(-zoom_x, zoom_x, -2.5 * gnd_t, zoom_y_top)
    return geo


def build_coupled_cpw(w, s, gc, g_w, h, t, er, tand, sigma=COPPER_SIGMA,
                       backside_ground=False, gnd_t=None, wsub_factor=8.0, mesh_density=24,
                       etch_factor=0.0, w_top=0.0, etchback=0.0, undercut=0.0,
                       mask_c1=0.0, mask_c2=0.0, mask_er=DEFAULT_MASK_ER,
                  mask_tand=DEFAULT_MASK_TAND):
    """Coupled (differential) coplanar waveguide: two coplanar signal traces
    with a center gap gc between them, flanked by two coplanar ground
    fingers (no separate center ground strip) -- the CPW analogue of
    coupled microstrip.

    w   : signal trace width (each)
    s   : gap, outer signal edge to its adjacent ground finger edge
    gc  : center gap between the two signal traces
    g_w : ground finger width (each)
    h   : substrate thickness
    t   : metal thickness
    backside_ground: also add a full-width ground plane under the
                     substrate (a.k.a. CPWG / grounded coupled CPW).
    etch_factor : if != 0, both signal traces AND both ground fingers
                  (same lateral etch on every copper edge) are modeled as a
                  subtractive-etch
                  trapezoid -- positive narrows the top, negative widens it
                  (undercut). Ignored if w_top > 0. 0 (the default) is the
                  original rectangular behavior.
    w_top       : if > 0, each signal trace's top width directly
                  (overriding etch_factor); may be smaller or larger than
                  w. The ground fingers get the same per-edge etch,
                  (w - w_top)/2. A top width that would close gap gc (the
                  two traces' tops) or the top gap between a trace and its
                  (likewise etched) ground finger, or etch a finger away,
                  raises a clear error rather than building invalid
                  geometry.
    mask_c1, mask_c2, mask_er, mask_tand : optional soldermask/conformal coating over
                  both signal traces AND the two ground fingers (all on the
                  same top copper layer) -- see build_microstrip() and
                  geometries.py's "Soldermask / conformal coating" section.
                  C1 = C2 = 0 (the default) disables it.
    """
    if gnd_t is None:
        gnd_t = t
    span = 2 * w + gc + 2 * s + 2 * g_w
    extra = wsub_factor * span / 2.0
    outerL = -(span / 2.0) - extra
    outerR = (span / 2.0) + extra
    Wsub = outerR - outerL

    fine = max(min(w, s, gc), 1e-9) / mesh_density
    coarse = max(fine * 4.0, Wsub / (mesh_density * 3))

    x1a, x1b = -(gc / 2 + w), -(gc / 2)               # signal 1 (left)
    x2a, x2b = (gc / 2), (gc / 2 + w)                 # signal 2 (right)
    x1c, x2c = (x1a + x1b) / 2.0, (x2a + x2b) / 2.0
    xlg_a, xlg_b = -(gc / 2 + w + s + g_w), -(gc / 2 + w + s)   # left ground finger
    xrg_a, xrg_b = (gc / 2 + w + s), (gc / 2 + w + s + g_w)     # right ground finger
    xlg_c, xrg_c = (xlg_a + xlg_b) / 2.0, (xrg_a + xrg_b) / 2.0

    geo = Geometry()
    air = geo.add_region('air', eps_r=1.0)
    sub = geo.add_region('substrate', eps_r=er, tan_delta=tand)
    geo.add_region_fill(sub, rect_poly_ccw(outerL, outerR, 0.0, h))

    validate_coating(mask_c1, mask_c2)
    mask = None
    if mask_enabled(mask_c1, mask_c2):
        mask = geo.add_region('soldermask', eps_r=mask_er, tan_delta=mask_tand)
    top_conds = []   # (conductor_idx, x_center, w_bottom, w_top, t) on the top copper layer

    # signal traces and ground fingers share the same lateral etch per edge
    # (see build_cpw() / etched_ground_finger_top_width())
    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    g_top = etched_ground_finger_top_width(g_w, w, top_w)
    g_bot = etched_ground_finger_top_width(g_w, w, wb, where="bottom")
    check_trapezoid_top_clearance(top_w, gc + w, "the coupled signal traces (across gap gc)")
    check_trapezoid_top_clearance(top_w, w + s,
                                   "a signal trace (vs. its adjacent ground finger)")
    top_w_for_zoom = top_w

    gL = geo.add_conductor('ground_L', trapezoid_poly_ccw(xlg_c, g_bot, g_top, h, h + t),
                            is_ground=True, conductivity=sigma)
    gR = geo.add_conductor('ground_R', trapezoid_poly_ccw(xrg_c, g_bot, g_top, h, h + t),
                            is_ground=True, conductivity=sigma)
    top_conds.append((gL, xlg_c, g_bot, g_top, t))
    top_conds.append((gR, xrg_c, g_bot, g_top, t))
    sig1 = geo.add_conductor('signal_1', trapezoid_poly_ccw(x1c, wb, top_w, h, h + t),
                              conductivity=sigma)
    sig2 = geo.add_conductor('signal_2', trapezoid_poly_ccw(x2c, wb, top_w, h, h + t),
                              conductivity=sigma)
    top_conds.append((sig1, x1c, wb, top_w, t))
    top_conds.append((sig2, x2c, wb, top_w, t))

    # see build_cpw()
    if backside_ground:
        gnd_poly = rect_poly_ccw(outerL, outerR, -gnd_t, 0.0)
        gnd = geo.add_conductor('ground_back', gnd_poly, is_ground=True, conductivity=sigma)
        add_rect_conductor(geo, gnd, outerL, outerR, -gnd_t, 0.0,
                            {'left': air, 'right': air, 'bottom': air, 'top': sub}, mesh_len=coarse)
        add_rect_region_interface(geo, sub, air, outerL, outerR, 0.0, h,
                                   sides=('left', 'right'), mesh_len=coarse)
    else:
        add_rect_region_interface(geo, sub, air, outerL, outerR, 0.0, h,
                                   sides=('left', 'right', 'bottom'), mesh_len=coarse)

    # trace(s)/fingers, substrate top surface and soldermask/coating (if any)
    coat = add_top_layer_surface(geo, sub, air, mask, outerL, outerR, h, top_conds,
                                 mask_c1, mask_c2, fine, coarse)
    mask_top_y_build = coat['top_y']

    span_for_zoom = span + 2 * max(0.0, top_w_for_zoom - w)
    zoom_x = 1.6 * (span_for_zoom / 2.0 + extra * 0.15) if extra > 0 else 1.6 * span_for_zoom / 2.0
    zoom_x = max(zoom_x, 1.3 * span_for_zoom / 2.0)
    zoom_y_top = max(h + t, mask_top_y_build) + 0.7 * h
    geo.set_plot_focus(-zoom_x, zoom_x, -2.5 * gnd_t, zoom_y_top)
    return geo


# ----------------------------------------------------------------------
# Stripline
# ----------------------------------------------------------------------
#
# Between two full-width ground planes spaced b apart there may be either
# one homogeneous dielectric (the classic stripline) or two stacked layers
# -- the usual PCB inner-layer build-up, e.g. a core below the trace and a
# prepreg above it, with different Er / loss tangent:
#
#    y = b   ===================== top ground =====================
#                 upper dielectric (er2, tand2), thickness b - H1
#    y = H1  - - - - - [ trace ] - - - - - - dielectric interface - - -
#                 lower dielectric (er, tand), thickness H1
#    y = 0   ===================== bottom ground ==================
#
# H1 is the lower layer's thickness (bottom ground to the interface). The
# trace either sits ON the interface, embedded in the upper layer (trace
# etched on the lower core, prepreg pressed over it -- the default,
# trace_in='upper'), or hangs FROM it, embedded in the lower layer
# (trace_in='lower', e.g. etched on the underside of the upper core). The
# same H1 also positions the trace in a single-dielectric stripline (an
# "offset" stripline). H1 = 0/None keeps the original centered trace
# (bottom at (b - t)/2), and er2 = 0/None keeps a single dielectric -- so
# the defaults reproduce the original homogeneous centered stripline
# exactly.

def resolve_stripline_stack(b, t, h1=None, er=1.0, tand=0.0, er2=None, tand2=None,
                            trace_in='upper'):
    """Validate the stripline stack-up parameters and work out where
    things go. Returns dict(dual, y0 (trace bottom), yi (interface y, or
    None if single-dielectric), er_up, tand_up, h_lower, h_upper)."""
    if trace_in not in ('upper', 'lower'):
        raise ValueError("trace_in must be 'upper' or 'lower'")
    if b <= t:
        raise ValueError("Ground-to-ground spacing b must exceed the trace thickness t")
    if er2 is not None and er2 != 0 and er2 < 1.0:
        raise ValueError("Upper dielectric Er2 must be >= 1 (or 0 = same as the lower dielectric)")
    dual = bool(er2)
    er_up = er2 if dual else er
    tand_up = (tand if tand2 is None else tand2) if dual else tand
    if dual and er_up == er and tand_up == tand:
        dual = False          # identical layers: no interface needed
    if not h1:
        y0 = b / 2.0 - t / 2.0                     # centered (original layout)
        yi = y0 if trace_in == 'upper' else y0 + t
    elif trace_in == 'upper':
        if not (0 < h1 and h1 + t < b):
            raise ValueError(f"H1 = {h1:g} puts the trace (on top of the lower dielectric) "
                             f"outside the 0..b = 0..{b:g} ground spacing: need 0 < H1 < b - t")
        y0, yi = h1, h1
    else:
        if not (t < h1 < b):
            raise ValueError(f"H1 = {h1:g} puts the trace (hanging below the interface, embedded "
                             f"in the lower dielectric) outside the ground spacing: need t < H1 < b")
        y0, yi = h1 - t, h1
    return dict(dual=dual, y0=y0, yi=yi if dual else None, er_up=er_up, tand_up=tand_up,
                h_lower=yi, h_upper=b - yi, trace_in=trace_in)


def _build_stripline_family(trace_xcs, names, w, top_w, b, t, er, tand, sigma, gnd_t,
                            Half, fine, coarse, h1, er2, tand2, trace_in, grow=0.25):
    """Shared body of build_stripline() / build_coupled_stripline():
    traces of base width w / top width top_w centered at trace_xcs."""
    st = resolve_stripline_stack(b, t, h1, er, tand, er2, tand2, trace_in)
    y0 = st['y0']

    geo = Geometry()
    if not st['dual']:
        lower = upper = geo.add_region('dielectric', eps_r=er, tan_delta=tand)
        air = geo.add_region('air', eps_r=1.0)
        geo.add_region_fill(lower, rect_poly_ccw(-Half, Half, 0.0, b))
    else:
        yi = st['yi']
        lower = geo.add_region('dielectric_lower', eps_r=er, tan_delta=tand)
        air = geo.add_region('air', eps_r=1.0)
        upper = geo.add_region('dielectric_upper', eps_r=st['er_up'], tan_delta=st['tand_up'])
        geo.add_region_fill(lower, rect_poly_ccw(-Half, Half, 0.0, yi))
        geo.add_region_fill(upper, rect_poly_ccw(-Half, Half, yi, b))
    geo.stack_info = dict(st, b=b, er=er, tand=tand)

    gnd_bot_poly = rect_poly_ccw(-Half, Half, -gnd_t, 0.0)
    gnd_top_poly = rect_poly_ccw(-Half, Half, b, b + gnd_t)
    gnd_bot = geo.add_conductor('ground_bottom', gnd_bot_poly, is_ground=True, conductivity=sigma)
    gnd_top = geo.add_conductor('ground_top', gnd_top_poly, is_ground=True, conductivity=sigma)

    # ground planes: the face toward the dielectric touches the adjacent
    # layer; the other faces touch outside air (idealized open edge).
    add_rect_conductor(geo, gnd_bot, -Half, Half, -gnd_t, 0.0,
                        {'left': air, 'right': air, 'bottom': air, 'top': lower}, mesh_len=coarse)
    add_rect_conductor(geo, gnd_top, -Half, Half, b, b + gnd_t,
                        {'left': air, 'right': air, 'top': air, 'bottom': upper}, mesh_len=coarse)

    # signal trace(s): embedded in one layer, with one face (bottom if
    # trace_in == 'upper', top if 'lower') on the other layer
    if not st['dual']:
        faces = {'left': lower, 'right': lower, 'top': lower, 'bottom': lower}
    elif trace_in == 'upper':
        faces = {'left': upper, 'right': upper, 'top': upper, 'bottom': lower}
    else:
        faces = {'left': lower, 'right': lower, 'top': upper, 'bottom': lower}
    for xc, name in zip(trace_xcs, names):
        if top_w != w:
            sig = geo.add_conductor(name, trapezoid_poly_ccw(xc, w, top_w, y0, y0 + t),
                                     conductivity=sigma)
            add_trapezoid_conductor(geo, sig, xc, w, top_w, y0, y0 + t, faces, mesh_len=fine)
        else:
            sig = geo.add_conductor(name, rect_poly_ccw(xc - w / 2, xc + w / 2, y0, y0 + t),
                                     conductivity=sigma)
            add_rect_conductor(geo, sig, xc - w / 2, xc + w / 2, y0, y0 + t, faces, mesh_len=fine)

    if not st['dual']:
        # dielectric slab's own left/right sides -> open to air (truncation)
        add_rect_region_interface(geo, lower, air, -Half, Half, 0.0, b,
                                   sides=('left', 'right'), mesh_len=coarse)
        return geo

    add_rect_region_interface(geo, lower, air, -Half, Half, 0.0, yi,
                               sides=('left', 'right'), mesh_len=coarse)
    add_rect_region_interface(geo, upper, air, -Half, Half, yi, b,
                               sides=('left', 'right'), mesh_len=coarse)

    # lower/upper interface at y = yi, minus each trace's footprint at that
    # height; meshed fine next to the traces (where the trace edge meets
    # the interface the field is strongly concentrated), graded to coarse
    # toward the truncation edges.
    w_at = w if trace_in == 'upper' else top_w
    feet = sorted((xc - w_at / 2.0, xc + w_at / 2.0) for xc in trace_xcs)
    halfmax = max(w, top_w) / 2.0
    act_lo = min(trace_xcs) - halfmax
    act_hi = max(trace_xcs) + halfmax

    def size_fn(p):
        x = p[0]
        d = act_lo - x if x < act_lo else (x - act_hi if x > act_hi else 0.0)
        return min(coarse, fine + grow * d)

    cuts = [-Half] + [x for ab in feet for x in ab] + [Half]
    for xl, xr in zip(cuts[0::2], cuts[1::2]):          # the gaps between feet
        if xr - xl <= 1e-12 * Half:
            continue
        # region_a = lower (interior below): walk right to left
        pts = _graded_points([(xr, yi), (xl, yi)], size_fn, (act_lo, act_hi))
        geo.add_interface_boundary(lower, upper, pts, closed=False)
    return geo


def _stripline_zoom(geo, b, gnd_t, zoom_x):
    geo.set_plot_focus(-zoom_x, zoom_x, -1.5 * gnd_t, b + 1.5 * gnd_t)
    return geo


STRIPLINE_STACK_DOC = """
    h1    : thickness of the lower dielectric layer (bottom ground to the
            dielectric interface). The trace sits on the interface
            (trace_in='upper', default) or hangs from it
            (trace_in='lower'). None/0 (default) = trace centered between
            the grounds, as originally.
    er2, tand2 : upper dielectric (between the interface and the top
            ground); er/tand are then the lower dielectric. er2 None/0
            (default) = one homogeneous dielectric (er, tand) throughout.
    trace_in : 'upper' (trace embedded in the upper dielectric, its bottom
            face on the lower one -- e.g. etched on a core with prepreg
            pressed over it) or 'lower' (embedded in the lower dielectric,
            its top face against the upper one).
"""


def build_stripline(w, b, t, er, tand, sigma=COPPER_SIGMA, gnd_t=None,
                     wsub_factor=14.0, mesh_density=24, etch_factor=0.0, w_top=0.0,
                     etchback=0.0, undercut=0.0,
                     h1=None, er2=None, tand2=None, trace_in='upper'):
    """Trace between two full-width ground planes spaced b apart, in one
    homogeneous dielectric or two stacked dielectric layers (see the
    "Stripline" section comment).

    w : trace width (base)
    b : total ground-to-ground spacing
    etch_factor : if != 0, the signal trace is modeled as a subtractive-etch
                  trapezoid (see geometries.trapezoid_top_width()): positive
                  narrower at its top than its bottom; negative wider at the
                  top (undercut). Ignored if w_top > 0. 0 (the default) is
                  the original rectangular behavior.
    w_top       : if > 0, the signal trace's top width directly (overriding
                  etch_factor); may be smaller or larger than w.
    """
    if gnd_t is None:
        gnd_t = t
    Wsub = wsub_factor * (w + 2 * b)
    Half = Wsub / 2.0
    fine = max(w, 1e-9) / mesh_density
    coarse = max(fine * 4.0, Half / (mesh_density * 3))

    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    geo = _build_stripline_family([0.0], ['signal'], wb, top_w, b, t, er, tand, sigma, gnd_t,
                                  Half, fine, coarse, h1, er2, tand2, trace_in)
    return _stripline_zoom(geo, b, gnd_t, max(3 * b, 3 * max(w, top_w)))


def build_coupled_stripline(w, s, b, t, er, tand, sigma=COPPER_SIGMA, gnd_t=None,
                             wsub_factor=14.0, mesh_density=24, etch_factor=0.0, w_top=0.0,
                             etchback=0.0, undercut=0.0,
                             h1=None, er2=None, tand2=None, trace_in='upper'):
    """Two identical traces (edge-to-edge gap s) at the same height between
    two full-width ground planes -- a differential/coupled stripline pair,
    in one homogeneous dielectric or two stacked layers (see the
    "Stripline" section comment).

    w : trace width (each, base)
    s : edge-to-edge gap between the two traces
    b : total ground-to-ground spacing
    etch_factor : if != 0, both signal traces are modeled as a subtractive-
                  etch trapezoid (see build_stripline() /
                  geometries.trapezoid_top_width()) -- positive narrows the
                  top, negative widens it (undercut). Ignored if w_top > 0.
    w_top       : if > 0, each signal trace's top width directly
                  (overriding etch_factor); may be smaller or larger than
                  w. A top width too wide for the gap s (the two traces'
                  tops would touch/overlap) raises a clear error.
    """
    if gnd_t is None:
        gnd_t = t
    Wsub = wsub_factor * (2 * w + s + 2 * b)
    Half = Wsub / 2.0
    fine = max(min(w, s), 1e-9) / mesh_density
    coarse = max(fine * 4.0, Half / (mesh_density * 3))
    x1c, x2c = -(s / 2 + w / 2), (s / 2 + w / 2)

    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    check_trapezoid_top_clearance(top_w, s + w, "the coupled signal traces (across gap s)")
    geo = _build_stripline_family([x1c, x2c], ['signal_1', 'signal_2'], wb, top_w, b, t, er, tand,
                                  sigma, gnd_t, Half, fine, coarse, h1, er2, tand2, trace_in)
    return _stripline_zoom(geo, b, gnd_t, max(3 * b, 1.8 * (2 * max(w, top_w) + s)))


build_stripline.__doc__ += STRIPLINE_STACK_DOC
build_coupled_stripline.__doc__ += STRIPLINE_STACK_DOC

TRACE_WIDTH_DOC = """
    etchback, undercut : per-edge reduction (>= 0) of the trace's TOP width
            and BOTTOM width respectively, relative to the nominal width w:
            top = w - 2*etchback, bottom = w - 2*undercut (e.g. w = 5 mil,
            etchback = 0.5 mil -> 4 mil top, 5 mil bottom). etch_factor is an
            alternative to etchback for the top (etchback = t/EF) and combines
            with undercut; etchback + etch_factor, or w_top with either
            etchback or undercut, raises ValueError. On CPW presets the ground fingers get the same
            per-edge reductions, and s / g_w are then the nominal (artwork)
            gap and finger width.
"""
for _f in (build_microstrip, build_coupled_microstrip, build_cpw, build_coupled_cpw,
           build_stripline, build_coupled_stripline):
    _f.__doc__ = (_f.__doc__ or "") + TRACE_WIDTH_DOC


# ----------------------------------------------------------------------
# Broadside-coupled stripline
# ----------------------------------------------------------------------
#
# Two traces stacked vertically between two ground planes -- one etched on
# each face of a core, prepreg pressed over both (Polar SI8000's
# "Broadside-Coupled Stripline 2S"):
#
#    y = B         ===================== top ground =====================
#                        prepreg (Er2, tand2), thickness H2
#    y = H2+H1     - - - - [ trace 1 ] - - - - core / prepreg interface - -
#                        core (Er1 = er, tand), thickness H1
#    y = H2        - - - - - - [ trace 2 ] - - core / prepreg interface - -
#                        prepreg (Er2, tand2), thickness H2
#    y = 0         ===================== bottom ground ==================
#
# B = H1 + 2 H2. Each trace's base -- the wide face (W1) that was against
# the copper foil -- lies on the core, and the trace stands out into the
# prepreg, its etched face (W2) away from the core: trace 1 upward, trace 2
# downward. H1 is the core thickness between the two traces' base faces;
# H2 is each prepreg layer's thickness from the core surface to the ground.
# O1 is the lateral offset of trace 2 relative to trace 1 (center to
# center): 0 = the traces exactly on top of each other; a non-zero value
# models layer-to-layer misregistration. Trace 1 is at x = -O1/2, trace 2 at
# x = +O1/2, so the structure is symmetric under a 180 degree rotation
# about the center of the core -- and is built (mesh included) as an exact
# rotated copy, so the two lines' self terms (L11 = L22, C11 = C22 ...)
# agree to rounding and the even/odd-mode quantities are available.
# Er2 = 0 (default) = one homogeneous dielectric (Er1) between the grounds.

def build_broadside_stripline(w, o, h1, h2, t, er, tand, sigma=COPPER_SIGMA, gnd_t=None,
                              wsub_factor=14.0, mesh_density=24, etch_factor=0.0, w_top=0.0,
                              etchback=0.0, undercut=0.0, er2=None, tand2=None):
    """Broadside-coupled stripline (see the section comment above).

    w  : trace width at its base, against the core (W1), nominal
    o  : lateral offset of the two traces, center to center (O1)
    h1 : core thickness between the traces' base faces (H1)
    h2 : prepreg thickness on each side, core surface to ground (H2)
    t  : trace thickness (T1); must be < h2
    er, tand   : core (Er1)
    er2, tand2 : prepreg (Er2); er2 None/0 = same as the core
    """
    if gnd_t is None:
        gnd_t = t
    if not h1 > 0:
        raise ValueError("Core thickness H1 must be > 0")
    if not h2 > t:
        raise ValueError(f"Prepreg thickness H2 = {h2:g} must exceed the trace thickness "
                         f"T1 = {t:g} (each trace is embedded in its prepreg layer)")
    if er2 is not None and er2 != 0 and er2 < 1.0:
        raise ValueError("Prepreg Er2 must be >= 1 (or 0 = same as the core)")
    dual = bool(er2)
    er_pp = er2 if dual else er
    tand_pp = (tand if tand2 is None else tand2) if dual else tand
    if dual and er_pp == er and tand_pp == tand:
        dual = False                   # identical layers: no interfaces needed
    B = h1 + 2.0 * h2
    wb, top_w = resolve_trace_widths(w, t, etch_factor, w_top, etchback, undercut)
    o = float(o)
    Wsub = wsub_factor * (w + abs(o) + 2 * B)
    Half = Wsub / 2.0
    fine = max(w, 1e-9) / mesh_density
    coarse = max(fine * 4.0, Half / (mesh_density * 3))
    ya, yb = h2 + h1, h2                              # trace 1 base / trace 2 base
    xa, xb = -o / 2.0, o / 2.0

    geo = Geometry()
    if dual:
        pp_lo = geo.add_region('prepreg_lower', eps_r=er_pp, tan_delta=tand_pp)
        core = geo.add_region('core', eps_r=er, tan_delta=tand)
        pp_hi = geo.add_region('prepreg_upper', eps_r=er_pp, tan_delta=tand_pp)
        air = geo.add_region('air', eps_r=1.0)
        geo.add_region_fill(pp_lo, rect_poly_ccw(-Half, Half, 0.0, yb))
        geo.add_region_fill(core, rect_poly_ccw(-Half, Half, yb, ya))
        geo.add_region_fill(pp_hi, rect_poly_ccw(-Half, Half, ya, B))
    else:
        pp_lo = core = pp_hi = geo.add_region('dielectric', eps_r=er, tan_delta=tand)
        air = geo.add_region('air', eps_r=1.0)
        geo.add_region_fill(core, rect_poly_ccw(-Half, Half, 0.0, B))
    geo.stack_info = dict(dual=dual, b=B, h1=h1, h2=h2, er=er, tand=tand, er_up=er_pp,
                          tand_up=tand_pp, o=o)

    # Mesh grading by the distance to the nearer trace (not just "inside /
    # outside the pair's span"): with a large offset O1 the model is wide
    # and the gap between the traces is far from both, so neither a uniform
    # coarse mesh (too coarse under the traces) nor a uniformly fine one
    # (wasted between them) will do. The kinks of that distance (trace
    # edges, and the midpoint where the nearer trace changes) are passed to
    # _graded_points as break points, which keeps the mesh exactly
    # rotation-symmetric.
    halfmax = max(wb, top_w) / 2.0
    kinks = tuple(sorted({round(x, 15) for x in (xa - halfmax, xa + halfmax, xb - halfmax,
                                                  xb + halfmax, 0.0)}))

    def dist(x):
        return max(0.0, min(abs(x - xa), abs(x - xb)) - halfmax)

    def size_fn(p):                         # core / prepreg interfaces
        return min(coarse, fine + 0.25 * dist(p[0]))

    gfine = min(coarse, max(fine, (h2 - t) / 4.0))

    def gsize_fn(p):                        # ground faces, >= h2 - t from a trace
        return min(coarse, gfine + 0.25 * dist(p[0]))

    gnd_bot = geo.add_conductor('ground_bottom', rect_poly_ccw(-Half, Half, -gnd_t, 0.0),
                                is_ground=True, conductivity=sigma)
    gnd_top = geo.add_conductor('ground_top', rect_poly_ccw(-Half, Half, B, B + gnd_t),
                                is_ground=True, conductivity=sigma)
    add_rect_conductor(geo, gnd_bot, -Half, Half, -gnd_t, 0.0,
                        {'left': air, 'right': air, 'bottom': air}, mesh_len=coarse)
    add_rect_conductor(geo, gnd_top, -Half, Half, B, B + gnd_t,
                        {'left': air, 'right': air, 'top': air}, mesh_len=coarse)
    # the faces toward the dielectric, graded: top ground's walked right to
    # left (its 'bottom' edge in _add_quad_conductor's order), the bottom
    # ground's as its 180-degree image (left to right)
    face = _graded_points([(Half, B), (-Half, B)], gsize_fn, kinks)
    geo.add_conductor_boundary(pp_hi, gnd_top, face, closed=False)
    geo.add_conductor_boundary(pp_lo, gnd_bot, [(-x, B - y) for x, y in face], closed=False)

    # trace 1: base (wb) on the core at y = ya, etched face (top_w) at ya + t
    s1 = geo.add_conductor('signal_1', trapezoid_poly_ccw(xa, wb, top_w, ya, ya + t),
                           conductivity=sigma)
    add_trapezoid_conductor(geo, s1, xa, wb, top_w, ya, ya + t,
                            {'left': pp_hi, 'right': pp_hi, 'top': pp_hi, 'bottom': core},
                            mesh_len=fine)
    # trace 2: its exact 180-degree rotation -- base on the core at y = yb,
    # etched face at yb - t. Corners walked BL -> TL -> TR -> BR (clockwise)
    # like _add_quad_conductor, the rotated image of trace 1's walk.
    s2 = geo.add_conductor('signal_2', trapezoid_poly_ccw(xb, top_w, wb, yb - t, yb),
                           conductivity=sigma)
    BL, TL = (xb - top_w / 2.0, yb - t), (xb - wb / 2.0, yb)
    TR, BR = (xb + wb / 2.0, yb), (xb + top_w / 2.0, yb - t)
    for p1, p2, reg in ((TR, BR, pp_lo), (BR, BL, pp_lo), (BL, TL, pp_lo), (TL, TR, core)):
        geo.add_conductor_boundary(reg, s2, [p1, p2], max_len=fine, closed=False)

    if not dual:
        add_rect_region_interface(geo, core, air, -Half, Half, 0.0, B,
                                   sides=('left', 'right'), mesh_len=coarse)
    else:
        add_rect_region_interface(geo, pp_lo, air, -Half, Half, 0.0, yb,
                                   sides=('left', 'right'), mesh_len=coarse)
        add_rect_region_interface(geo, core, air, -Half, Half, yb, ya,
                                   sides=('left', 'right'), mesh_len=coarse)
        add_rect_region_interface(geo, pp_hi, air, -Half, Half, ya, B,
                                   sides=('left', 'right'), mesh_len=coarse)
        # the two core / prepreg interfaces, each minus its trace's base;
        # fine next to the traces, graded to coarse away from them. The
        # lower one is built as the rotated copy of the upper one.
        for xl, xr in ((-Half, xa - wb / 2.0), (xa + wb / 2.0, Half)):
            if xr - xl <= 1e-12 * Half:
                continue
            pts = _graded_points([(xr, ya), (xl, ya)], size_fn, kinks)
            geo.add_interface_boundary(core, pp_hi, pts, closed=False)       # core below
            rot = [(-x, B - y) for x, y in pts]                           # 180 deg image
            geo.add_interface_boundary(core, pp_lo, rot, closed=False)       # core above
    zoom_x = max(1.6 * B, 1.8 * (max(wb, top_w) + abs(o)))
    geo.set_plot_focus(-zoom_x, zoom_x, -1.5 * gnd_t, B + 1.5 * gnd_t)
    return geo


build_broadside_stripline.__doc__ = (build_broadside_stripline.__doc__ or "") + TRACE_WIDTH_DOC


# ----------------------------------------------------------------------
# Coaxial line
# ----------------------------------------------------------------------

def build_coax(a, b, er, tand, sigma=COPPER_SIGMA, shield_t=None, mesh_density=90):
    """Coaxial line: inner conductor radius a, outer shield inner radius b,
    dielectric fills the annulus (er, tand). No background/air region is
    needed since the dielectric fills the entire modeled domain.

    Electrically the outer shield behaves as an ideal conductor boundary at
    radius b regardless of how thick it is (its outer radius has no effect
    on the fields inside), so only its inner boundary at b enters the BEM
    mesh. `shield_t` (default ~12% of b) is used only to give it a
    realistic finite cross-section for the plotted picture and for the
    approximate R-matrix area/perimeter calculation.
    """
    if shield_t is None:
        shield_t = max(0.12 * b, 0.05e-3)
    mesh_len = 2 * np.pi * a / mesh_density

    geo = Geometry()
    diel = geo.add_region('dielectric', eps_r=er, tan_delta=tand)
    geo.add_region_fill(diel, circle_pts((0, 0), b, n=96))

    inner = geo.add_conductor('inner', circle_pts((0, 0), a, n=max(24, mesh_density)),
                               conductivity=sigma)
    outer = geo.add_conductor('outer', circle_pts((0, 0), b + shield_t, n=96),
                               is_ground=True, conductivity=sigma,
                               hole_polygon_pts=circle_pts((0, 0), b, n=96))

    add_circle_conductor_hole(geo, diel, inner, (0, 0), a, mesh_len=mesh_len,
                               n=max(24, mesh_density))
    add_circle_conductor_outer(geo, diel, outer, (0, 0), b, mesh_len=mesh_len,
                                n=max(24, mesh_density))
    geo.set_plot_focus(-(b + shield_t) * 1.15, (b + shield_t) * 1.15,
                        -(b + shield_t) * 1.15, (b + shield_t) * 1.15)
    return geo


# ----------------------------------------------------------------------
# Parallel round wires (twin-lead)
# ----------------------------------------------------------------------

def arc_pts(center, r, th0, th1, max_len):
    """Points on a circular arc from angle th0 to th1 (radians, either
    direction), both ends included exactly, spaced <= max_len apart."""
    n = max(1, int(np.ceil(abs(th1 - th0) * r / max_len)))
    cx, cy = center
    return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(th0, th1, n + 1)]


def build_parallel_wires(a, d, er_bg=1.0, tand_bg=0.0, sigma=COPPER_SIGMA, mesh_density=80,
                         ins_t=0.0, ins_er=1.0, ins_tand=0.0,
                         web_t=0.0, web_er=1.0, web_tand=0.0,
                         foam_t=0.0, foam_er=1.0, foam_tand=0.0):
    """Two parallel round wires of radius a, center-to-center spacing d, in
    a uniform (optionally lossy) background medium -- an isolated twin-lead
    / balanced pair with NO ground plane or shield.

    Insulation: optionally each wire carries a concentric jacket ins_t thick
    (relative permittivity ins_er, loss tangent ins_tand), outer radius
    a + ins_t; ins_t = 0 (default) = bare wires.

    Foam core: optionally the inner foam_t of each jacket is a different
    dielectric (foam_er, foam_tand) -- typically low-loss, low-Er foamed
    polyethylene with a solid skin over it: foam from the wire out to
    radius a + foam_t, solid jacket material from there to a + ins_t. The
    jacket's outer radius (and so where a web is fused on) stays a + ins_t;
    0 <= foam_t <= ins_t, foam_t = ins_t = all foam, no skin.

    Web (flat twin-lead): optionally a flat dielectric web web_t thick
    (web_er, web_tand) joins the two wires, centered on the line through
    their centers: a slab |y| <= web_t/2 that runs from one wire's jacket
    (or bare surface) to the other's, fused to it -- so its width follows
    the spacing d automatically. web_t = 0 (default) = no web. The web must
    be thinner than the jacket's outer diameter (the wire's, if bare).

    The jackets must not touch: d > 2 (a + ins_t).

    Neither wire is flagged is_ground: in the open (unbounded) 2-D BEM
    problem, a floating conductor pair like this only has a well-posed,
    reference-independent capacitance under symmetric (charge-neutral)
    excitation, which bem_core.compute_rlgc detects automatically whenever
    a geometry has exactly two conductors and none flagged as ground (see
    bem_core._compute_rlgc_floating_pair for why). The reported R, L, G, C
    are the per-unit-length parameters of the pair taken as one balanced
    (differential) line.
    """
    if not a > 0:
        raise ValueError("Wire radius R1 must be > 0")
    if ins_t < 0:
        raise ValueError("Insulation thickness must be >= 0 (0 = bare wire)")
    if web_t < 0:
        raise ValueError("Web thickness must be >= 0 (0 = no web)")
    if foam_t < 0:
        raise ValueError("Foam layer thickness must be >= 0 (0 = no foam)")
    if foam_t > 0 and not ins_t > 0:
        raise ValueError("A foam layer needs an insulation jacket around it: set Ti >= Tf")
    if foam_t > ins_t * (1 + 1e-12):
        raise ValueError(f"The foam layer (Tf = {foam_t:g}) lies within the insulation, so it "
                         f"can't be thicker than it (Ti = {ins_t:g})")
    if foam_t > 0 and foam_er < 1.0:
        raise ValueError("Foam Er4 must be >= 1")
    if foam_t > 0 and foam_t >= ins_t * (1 - 1e-12):
        ins_er, ins_tand = foam_er, foam_tand        # all foam: no solid skin
    foamed = 0 < foam_t < ins_t * (1 - 1e-12) and not (foam_er == ins_er and
                                                     foam_tand == ins_tand)
    if not d > 2 * (a + ins_t):
        raise ValueError(f"The wires{' (with their insulation)' if ins_t > 0 else ''} overlap: "
                         f"need D1 > 2 (R1 + Ti) = {2 * (a + ins_t):g}")
    insulated = ins_t > 0 and (foamed or not (ins_er == er_bg and ins_tand == tand_bg))
    if insulated and ins_er < 1.0:
        raise ValueError("Insulation Er2 must be >= 1")
    rc = a + ins_t if insulated else a            # radius the web is fused to
    webbed = web_t > 0 and not (web_er == er_bg and web_tand == tand_bg)
    if webbed:
        if web_er < 1.0:
            raise ValueError("Web Er3 must be >= 1")
        if not web_t < 1.98 * rc:
            raise ValueError(f"The web (Tw = {web_t:g}) must be thinner than the "
                             f"{'jacket' if insulated else 'wire'} diameter {2 * rc:g}")
    n = max(24, mesh_density)
    if insulated:
        # a thin jacket puts the wire surface and the jacket's surface close
        # together: keep the elements no longer than ~1.5 x the thickness
        n = max(n, min(1000, int(np.ceil(2 * np.pi * (a + ins_t) / (1.5 * ins_t)))))
    if foamed:
        # ... and so do the foam core and the skin over it
        n = max(n, min(1000, int(np.ceil(2 * np.pi * (a + ins_t) /
                                         (1.5 * min(foam_t, ins_t - foam_t))))))
    if webbed:
        # resolve the web's thickness where it meets the wires
        n = max(n, min(1000, int(np.ceil(2 * np.pi * rc / (0.5 * web_t)))))
    mesh_len = 2 * np.pi * a / n
    el = 2 * np.pi * rc / n                       # element length on the fused circle

    geo = Geometry()
    bg = geo.add_region('background', eps_r=er_bg, tan_delta=tand_bg)
    centers = ((-d / 2, 0.0), (d / 2, 0.0))
    # angle span of the fused circle covered by the web, on the side facing
    # the other wire: left wire [-th, th], right wire [pi - th, pi + th]
    hw = web_t / 2.0
    th = float(np.arcsin(hw / rc)) if webbed else 0.0
    face = ((-th, th), (np.pi - th, np.pi + th))
    xL = -d / 2 + rc * np.cos(th)
    xR = d / 2 - rc * np.cos(th)

    web = None
    if webbed:
        web = geo.add_region('web', eps_r=web_er, tan_delta=web_tand)
    jackets = []
    if insulated:
        for k, c in enumerate(centers, start=1):
            ins = geo.add_region(f'insulation_{k}', eps_r=ins_er, tan_delta=ins_tand)
            jackets.append(ins)
    foams = []
    if foamed:
        for k in (1, 2):
            foams.append(geo.add_region(f'foam_{k}', eps_r=foam_er, tan_delta=foam_tand))
    geo.insulation_info = dict(t=ins_t, er=ins_er, tand=ins_tand, insulated=insulated)
    geo.foam_info = dict(t=foam_t, er=foam_er, tand=foam_tand, foamed=foamed)
    geo.web_info = dict(t=web_t, er=web_er, tand=web_tand, webbed=webbed, x_left=xL,
                        x_right=xR, fused_radius=rc)

    if webbed:
        # web outline, counter-clockwise: bottom face left -> right, the
        # right wire's facing arc (bulging into the web), top face right ->
        # left, the left wire's facing arc
        bottom = [(xL, -hw), (xR, -hw)]
        r_arc = arc_pts(centers[1], rc, np.pi + th, np.pi - th, el)
        top = [(xR, hw), (xL, hw)]
        l_arc = arc_pts(centers[0], rc, th, -th, el)
        outline = bottom[:-1] + r_arc[:-1] + top[:-1] + l_arc[:-1]
        geo.add_region_fill(web, outline)
        # flat faces against the medium: fine next to the wires (where the
        # web meets the jacket the field is concentrated), coarser midway
        near = min(el, 0.5 * web_t)
        far = max(near, (xR - xL) / 12.0)

        def size_fn(p):
            return min(far, near + 0.25 * min(p[0] - xL, xR - p[0]))
        geo.add_interface_boundary(web, bg, _graded_points(bottom, size_fn, (0.0,)),
                                   closed=False)
        geo.add_interface_boundary(web, bg, _graded_points(top, size_fn, (0.0,)),
                                   closed=False)

    for k, c in enumerate(centers):
        w = geo.add_conductor(f'wire_{k + 1}', circle_pts(c, a, n=n), conductivity=sigma)
        f0, f1 = face[k]
        if insulated:
            ins = jackets[k]
            geo.add_region_fill(ins, circle_pts(c, rc, n=n))
            if foamed:
                # foam core around the wire; its surface (counter-clockwise:
                # the foam's own outer boundary) is the skin's inner surface
                fo, rf = foams[k], a + foam_t
                geo.add_region_fill(fo, circle_pts(c, rf, n=n))
                add_circle_conductor_hole(geo, fo, w, c, a, mesh_len=mesh_len, n=n)
                geo.add_interface_boundary(fo, ins, circle_pts(c, rf, n=n),
                                           max_len=2 * np.pi * rf / n, closed=True)
            else:
                add_circle_conductor_hole(geo, ins, w, c, a, mesh_len=mesh_len, n=n)
            # jacket surface, counter-clockwise (the jacket's own outer
            # boundary): against the web over the facing arc, else the medium
            if webbed:
                geo.add_interface_boundary(ins, web, arc_pts(c, rc, f0, f1, el), closed=False)
                geo.add_interface_boundary(ins, bg, arc_pts(c, rc, f1, f0 + 2 * np.pi, el),
                                           closed=False)
            else:
                geo.add_interface_boundary(ins, bg, circle_pts(c, rc, n=n),
                                           max_len=2 * np.pi * rc / n, closed=True)
        elif webbed:
            # bare wire: its surface, clockwise as seen from the regions
            # around it -- the web over the facing arc, the medium elsewhere
            geo.add_conductor_boundary(web, w, arc_pts(c, a, f1, f0, el), closed=False)
            geo.add_conductor_boundary(bg, w, arc_pts(c, a, f0 + 2 * np.pi, f1, el),
                                       closed=False)
        else:
            add_circle_conductor_hole(geo, bg, w, c, a, mesh_len=mesh_len, n=n)
    return geo


def build_twin_lead(a, d, ins_t, web_t, er_bg=1.0, tand_bg=0.0, sigma=COPPER_SIGMA,
                    mesh_density=80, ins_er=2.26, ins_tand=0.0002, web_er=2.26,
                    web_tand=0.0002, foam_t=0.0, foam_er=1.5, foam_tand=0.0001):
    """Flat twin-lead: two (insulated) wires joined by a dielectric web --
    build_parallel_wires() with the web given (see there)."""
    return build_parallel_wires(a, d, er_bg=er_bg, tand_bg=tand_bg, sigma=sigma,
                                mesh_density=mesh_density, ins_t=ins_t, ins_er=ins_er,
                                ins_tand=ins_tand, web_t=web_t, web_er=web_er,
                                web_tand=web_tand, foam_t=foam_t, foam_er=foam_er,
                                foam_tand=foam_tand)


PRESETS = {
    'Microstrip': build_microstrip,
    'Coupled Microstrip': build_coupled_microstrip,
    'Coplanar Waveguide (CPW)': build_cpw,
    'Grounded Coplanar Waveguide (CPWG)': functools.partial(build_cpw, backside_ground=True),
    'Coupled CPW': build_coupled_cpw,
    'Coupled CPWG': functools.partial(build_coupled_cpw, backside_ground=True),
    'Stripline': build_stripline,
    'Coupled Stripline': build_coupled_stripline,
    'Broadside Coupled Stripline': build_broadside_stripline,
    'Coaxial': build_coax,
    'Parallel Wires': build_parallel_wires,
    'Twin-Lead': build_twin_lead,
}
