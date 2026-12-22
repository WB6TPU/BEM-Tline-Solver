# bem_core.py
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
bem_core.py
===========

A 2D Boundary Element Method (BEM) electrostatic solver for multiconductor,
multi-dielectric transmission-line cross sections, used to extract
per-unit-length RLGC parameters.

Physics / method summary
-------------------------
For a quasi-TEM transmission line cross-section made of perfectly-conducting
polygons embedded in one or more piecewise-homogeneous dielectric regions,
the potential phi(x,y) in each homogeneous region satisfies Laplace's
equation.  We solve this with a direct (collocation) Boundary Element Method
using constant boundary elements:

    - Each homogeneous region's own boundary (its conductor surfaces plus any
      dielectric-dielectric interfaces it borders) is discretized into
      straight segments.
    - The direct BIE  c(x) phi(x) = int [phi dG/dn - G dphi/dn] dGamma  is
      collocated at each segment midpoint, giving a dense linear system
      [H]{phi} = [G]{lambda} for every region, where lambda = dphi/dn
      (region's own outward normal).
    - On conductor segments phi is known (the conductor's applied voltage)
      and lambda is unknown (proportional to surface charge).
    - On dielectric-dielectric interface segments both phi and lambda are
      unknown from either owning region's point of view, but physics ties
      them together: phi is continuous, and the normal component of D is
      continuous (no free interface charge), which gives
          lambda_B = -(eps_A/eps_B) * lambda_A
      where lambda_A is the flux from the "master" region A's own outward
      normal.  This lets a single shared unknown (phi, lambda_A) describe
      each interface segment.
    - All the per-region equations are assembled into one global sparse
      linear system and solved once per excitation (unit voltage on one
      non-reference conductor, all others including the reference/ground
      conductor at 0 V).  Integrating eps*lambda over each conductor's
      surface gives that conductor's induced charge, and hence the
      capacitance matrix column for that excitation.

RLGC extraction
----------------
    C  : solve with the true (real) region permittivities.
    C0 : solve with all region permittivities forced to eps_r = 1 (vacuum),
         same geometry -> used for the per-unit-length inductance matrix
             L = mu0 * eps0 * inv(C0)
         (exact for TEM lines, the standard quasi-TEM approximation
         otherwise -- this is what essentially all 2-D "field solver"
         RLGC/LineCalc tools do).
    G  : solve with complex permittivities eps = eps0*eps_r*(1 - j*tan_delta)
         for every lossy region; G = -omega * Im(C_complex).
    R, L_int : conductor (skin-effect) impedance -- see "Conductor loss"
         below.

Conductor loss (R and internal inductance)
-------------------------------------------
    High frequency (skin depth << conductor size): the surface current
    density on every conductor -- signals, ground(s), shields -- is
    proportional to the surface charge density of the VACUUM solve (the
    same solve that gives C0 and L; A_z of the TEM magnetic field obeys the
    same Laplace problem as phi0). For a unit current on signal line i,
        J_i = sum_j (C0^-1)_ji * rho_j       (rho_j: charge density, line j at 1 V)
    and the perturbational power-loss method gives the FULL matrix
        R_hf,ik = sum over all conductor elements  R_s * J_i * J_k * dl,
        R_s = sqrt(pi f mu0 / sigma)      (surface resistance)
    -- current crowding at edges, proximity effect, the ground return and
    the mutual (off-diagonal) resistance all follow from the field solve.
    At a convex metal corner the charge density is singular (~ r^(nu-1),
    nu = pi / exterior angle; r^-1/3 for a 90-degree corner). Constant
    elements average that singularity, which under-counts sum(J^2 dl); each
    element next to a corner is therefore weighted by
        l * int(w^2) / (int w)^2,   w = s^(nu_a - 1) (L_edge - s)^(nu_b - 1)
    (validated against Wheeler's incremental-inductance rule).
    Surface roughness (Hammerstad-Jensen, Groisse or Huray) multiplies
    R_hf by its factor K(f) >= 1.
    DC: R_dc = 1/(sigma A) per conductor; the ground pieces carry the
    return in parallel (shared by every line: off-diagonal R_dc).
    Blend: Z_int = sqrtm(R_dc^2 + 2j R_hf^2) -- the exact limits at both
    ends: R_dc at DC, R_hf (1 + j) in the skin-effect limit, and for a round
    wire the DC internal inductance mu0/(8 pi). R = Re Z_int and
    L_int = Im Z_int / omega (internal inductance, reported separately; L
    is the external inductance from the field solve, used for Z0/eps_eff;
    the lossy quantities and S-parameters use L + L_int). The transition
    band (skin depth ~ thickness) is approximate.

Everything is in SI units (meters, farads, henries, siemens, ohms, per
meter of line length) unless noted otherwise.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Program identity -- the single place to change the version/date. Shown in
# the GUI title and About box and in saved reports; build_single_file.py
# copies them into the header of every source file.
APP_NAME = "BEM Transmission-Line RLGC Solver"
APP_VERSION = "1.12.0"
APP_DATE = "2026-11-28"
APP_AUTHOR = "Ray Anderson WB6TPU"
APP_CONTACT = "wb6tpu@gmail.com"

EPS0 = 8.8541878128e-12    # F/m
MU0 = 4.0e-7 * np.pi       # H/m
C_LIGHT = 1.0 / np.sqrt(MU0 * EPS0)

# ----------------------------------------------------------------------
# Gauss-Legendre quadrature (cached, on the reference interval [0,1])
# ----------------------------------------------------------------------

_GAUSS_CACHE = {}


def _gauss01(n: int):
    """n-point Gauss-Legendre quadrature nodes/weights mapped to [0, 1]."""
    if n not in _GAUSS_CACHE:
        x, w = np.polynomial.legendre.leggauss(n)
        # map from [-1,1] to [0,1]
        x01 = 0.5 * (x + 1.0)
        w01 = 0.5 * w
        _GAUSS_CACHE[n] = (x01, w01)
    return _GAUSS_CACHE[n]


# ----------------------------------------------------------------------
# Geometry primitives
# ----------------------------------------------------------------------

def _rotate_normal(p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, float]:
    """Outward normal for a boundary traversed p1->p2 with the *owning*
    region's interior on the left (standard CCW-outer/CW-hole convention).
    normal = rotate(edge_vector, -90 deg) / |edge_vector|.
    """
    e = p2 - p1
    length = float(np.hypot(e[0], e[1]))
    if length < 1e-15:
        raise ValueError("Degenerate zero-length edge in geometry")
    n = np.array([e[1], -e[0]]) / length
    return n, length


def _discretize_edge(p1, p2, n_seg: Optional[int] = None, max_len: Optional[float] = None):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    edge_len = float(np.hypot(*(p2 - p1)))
    if n_seg is None:
        if max_len is None:
            n_seg = 1
        else:
            n_seg = max(1, int(np.ceil(edge_len / max_len)))
    pts = [p1 + (p2 - p1) * (k / n_seg) for k in range(n_seg + 1)]
    return [(pts[k], pts[k + 1]) for k in range(n_seg)]


def _discretize_polyline(pts, n_seg=None, max_len=None, closed=True):
    pts = [np.asarray(p, dtype=float) for p in pts]
    n = len(pts)
    edges = range(n) if closed else range(n - 1)
    out = []
    for i in edges:
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        out.extend(_discretize_edge(p1, p2, n_seg=n_seg, max_len=max_len))
    return out


@dataclass
class GeomSeg:
    p1: np.ndarray
    p2: np.ndarray
    mid: np.ndarray
    normal: np.ndarray
    length: float
    kind: str                      # 'conductor' or 'interface'
    region_index: int
    conductor_index: Optional[int] = None
    iface_id: Optional[int] = None
    is_master: Optional[bool] = None
    partner_region: Optional[int] = None
    # filled in during global assembly
    global_row: Optional[int] = None


@dataclass
class RegionInfo:
    name: str
    eps_r: float = 1.0
    tan_delta: float = 0.0


@dataclass
class ConductorInfo:
    name: str
    polygon: np.ndarray             # for plotting / DC area / corner detection
    is_ground: bool = False
    conductivity: float = 5.8e7     # S/m, default annealed copper
    hole_polygon: Optional[np.ndarray] = None   # for ring/shell-shaped conductors
    # (e.g. a coax outer shield modeled as a thin ring): `polygon` is the
    # outer boundary and `hole_polygon` the inner boundary, so that the
    # metal cross-section is the region between them (used for plotting and
    # for the DC resistance area and the skin-effect corner weighting).


class Geometry:
    """Container that accumulates regions, conductors and boundary segments.

    Usage pattern (see geometries.py for concrete examples):

        geo = Geometry()
        air = geo.add_region("air", eps_r=1.0)
        sub = geo.add_region("substrate", eps_r=4.4, tan_delta=0.02)
        gnd = geo.add_conductor("ground", polygon, is_ground=True)
        sig = geo.add_conductor("signal", polygon)
        geo.add_conductor_boundary(air, sig, pts_in_air, max_len=...)
        geo.add_conductor_boundary(sub, gnd, pts_in_substrate, max_len=...)
        geo.add_interface_boundary(sub, air, interface_pts, max_len=...)
    """

    def __init__(self):
        self.regions: List[RegionInfo] = []
        self.conductors: List[ConductorInfo] = []
        self.segments: List[GeomSeg] = []
        self._iface_counter = 0
        # bookkeeping for plotting: raw polylines added to regions
        self.plot_conductor_polys = []   # (poly_pts, conductor_index)
        self.plot_interface_polys = []   # (poly_pts,)
        self.plot_region_labels = []     # (point, text)
        self.plot_region_fill = []       # (region_index, poly_pts) -- for drawing dielectric extents
        self.plot_focus_bbox = None      # (xmin,xmax,ymin,ymax) "interesting" zoom region

    def add_region_fill(self, region_index, poly_pts):
        self.plot_region_fill.append((region_index, list(poly_pts)))

    def set_plot_focus(self, xmin, xmax, ymin, ymax):
        self.plot_focus_bbox = (xmin, xmax, ymin, ymax)

    # -- construction -----------------------------------------------
    def add_region(self, name, eps_r=1.0, tan_delta=0.0) -> int:
        self.regions.append(RegionInfo(name=name, eps_r=eps_r, tan_delta=tan_delta))
        return len(self.regions) - 1

    def add_conductor(self, name, polygon_pts, is_ground=False, conductivity=5.8e7,
                       hole_polygon_pts=None) -> int:
        self.conductors.append(ConductorInfo(
            name=name, polygon=np.asarray(polygon_pts, dtype=float), is_ground=is_ground,
            conductivity=conductivity,
            hole_polygon=None if hole_polygon_pts is None else np.asarray(hole_polygon_pts, dtype=float)))
        return len(self.conductors) - 1

    def add_conductor_boundary(self, region_index, conductor_index, pts,
                                n_seg=None, max_len=None, closed=True):
        subedges = _discretize_polyline(pts, n_seg=n_seg, max_len=max_len, closed=closed)
        for p1, p2 in subedges:
            normal, length = _rotate_normal(p1, p2)
            seg = GeomSeg(p1=p1, p2=p2, mid=0.5 * (p1 + p2), normal=normal, length=length,
                          kind='conductor', region_index=region_index,
                          conductor_index=conductor_index)
            self.segments.append(seg)
        self.plot_conductor_polys.append((list(pts), conductor_index))

    def add_interface_boundary(self, region_a, region_b, pts,
                                n_seg=None, max_len=None, closed=True):
        subedges = _discretize_polyline(pts, n_seg=n_seg, max_len=max_len, closed=closed)
        for p1, p2 in subedges:
            iface_id = self._iface_counter
            self._iface_counter += 1
            normal_a, length = _rotate_normal(p1, p2)
            seg_a = GeomSeg(p1=p1, p2=p2, mid=0.5 * (p1 + p2), normal=normal_a, length=length,
                            kind='interface', region_index=region_a, iface_id=iface_id,
                            is_master=True, partner_region=region_b)
            seg_b = GeomSeg(p1=p2, p2=p1, mid=0.5 * (p1 + p2), normal=-normal_a, length=length,
                            kind='interface', region_index=region_b, iface_id=iface_id,
                            is_master=False, partner_region=region_a)
            self.segments.append(seg_a)
            self.segments.append(seg_b)
        self.plot_interface_polys.append(list(pts))

    # -- convenience --------------------------------------------------
    def num_regions(self):
        return len(self.regions)

    def num_conductors(self):
        return len(self.conductors)

    def ground_index(self):
        """Returns the first ground conductor index (kept for convenience);
        use ground_indices() when a structure has more than one physically
        separate ground piece (e.g. CPW's two ground fingers)."""
        idxs = self.ground_indices()
        return idxs[0] if idxs else None

    def ground_indices(self):
        return [i for i, c in enumerate(self.conductors) if c.is_ground]

    def signal_indices(self):
        return [i for i, c in enumerate(self.conductors) if not c.is_ground]


# ----------------------------------------------------------------------
# Kernel integrals
# ----------------------------------------------------------------------

def _integrate_G_H(xi: np.ndarray, p1s: np.ndarray, p2s: np.ndarray,
                    normals: np.ndarray, lengths: np.ndarray,
                    self_mask: np.ndarray = None, near_mask: np.ndarray = None):
    """Vectorized single-layer (G) and double-layer (H) influence of a batch
    of straight source segments (p1s, p2s, unit normals, lengths) onto a
    single field point xi:

        G = (1/2pi) * integral over segment of ln r ds
        H = (1/2pi) * integral over segment of ((y - xi).n) / r^2 ds

    Both are evaluated in closed form (exact for straight constant
    elements), so accuracy does not depend on how close xi is to the
    source segment. This matters for thin dielectric layers (e.g. a
    soldermask/conformal coating only a few microns thick): there, an
    element on one face of the layer sees elements on the opposite face at
    a distance much smaller than its own length, and the fixed-order
    Gauss quadrature formerly used here lost accuracy badly in that regime
    (H wrong by ~30% at a distance of 0.1% of the element length). The
    self-term (xi at the segment's own midpoint) falls out of the same
    formulas: G = (L/2pi)(ln(L/2) - 1), H = 0.

    self_mask / near_mask are accepted for backward compatibility but are
    no longer needed.

    Derivation: in the segment's local frame (tangent t, normal n), let
    a = (xi - p1).t and b = (p1 - xi).n (signed, constant along the
    segment), u = s - a for arc length s in [0, L]. Then r^2 = u^2 + b^2,
        int ln r du       = u ln r - u + b atan(u/b)
        int b/(u^2+b^2) du = atan(u/b)
    evaluated between u1 = -a and u2 = L - a (b -> 0 limits taken
    explicitly: the atan terms vanish for a collinear, non-overlapping
    segment).
    """
    t = (p2s - p1s) / lengths[:, None]
    rel = xi[None, :] - p1s
    a = rel[:, 0] * t[:, 0] + rel[:, 1] * t[:, 1]
    b = -(rel[:, 0] * normals[:, 0] + rel[:, 1] * normals[:, 1])
    u1 = -a
    u2 = lengths - a
    nz = np.abs(b) > 1e-12 * lengths
    bs = np.where(nz, b, 1.0)

    def _F(u):
        r2 = u * u + b * b
        pos = r2 > 0
        ulogr = np.where(pos, 0.5 * u * np.log(np.where(pos, r2, 1.0)), 0.0)
        return ulogr - u + np.where(nz, b * np.arctan(u / bs), 0.0)

    G = (_F(u2) - _F(u1)) / (2 * np.pi)
    H = np.where(nz, np.arctan(u2 / bs) - np.arctan(u1 / bs), 0.0) / (2 * np.pi)
    return G, H


def _integrate_G_H_block(xis: np.ndarray, p1s: np.ndarray, p2s: np.ndarray,
                          normals: np.ndarray, lengths: np.ndarray):
    """Same closed-form integrals as _integrate_G_H, for a block of field
    points xis (m, 2) against all n source segments at once -> (m, n)."""
    t = (p2s - p1s) / lengths[:, None]                       # (n, 2)
    relx = xis[:, 0][:, None] - p1s[:, 0][None, :]            # (m, n)
    rely = xis[:, 1][:, None] - p1s[:, 1][None, :]
    a = relx * t[:, 0][None, :] + rely * t[:, 1][None, :]
    b = -(relx * normals[:, 0][None, :] + rely * normals[:, 1][None, :])
    L = lengths[None, :]
    u1 = -a
    u2 = L - a
    nz = np.abs(b) > 1e-12 * L
    bs = np.where(nz, b, 1.0)

    def _F(u):
        r2 = u * u + b * b
        pos = r2 > 0
        ulogr = np.where(pos, 0.5 * u * np.log(np.where(pos, r2, 1.0)), 0.0)
        return ulogr - u + np.where(nz, b * np.arctan(u / bs), 0.0)

    G = (_F(u2) - _F(u1)) / (2 * np.pi)
    H = np.where(nz, np.arctan(u2 / bs) - np.arctan(u1 / bs), 0.0) / (2 * np.pi)
    return G, H


# ----------------------------------------------------------------------
# BEM assembly & solve
# ----------------------------------------------------------------------

class BEMSystem:
    """Assembles the global BEM linear system for a Geometry and solves it
    for arbitrary (possibly complex) region permittivities."""

    def __init__(self, geo: Geometry, near_factor: float = 1.5):
        self.geo = geo
        self.near_factor = near_factor
        self._build_region_segment_lists()
        self._assemble_geometric_operators()
        self._build_unknown_map()

    # -- bookkeeping ---------------------------------------------------
    def _build_region_segment_lists(self):
        self.region_segs: List[List[GeomSeg]] = [[] for _ in self.geo.regions]
        for seg in self.geo.segments:
            self.region_segs[seg.region_index].append(seg)

    def _assemble_geometric_operators(self):
        """For every region build the dense H, G matrices (geometry-only,
        independent of permittivity)."""
        self.region_H = []
        self.region_G = []
        for segs in self.region_segs:
            n = len(segs)
            H = np.zeros((n, n))
            G = np.zeros((n, n))
            if n == 0:
                self.region_H.append(H)
                self.region_G.append(G)
                continue
            p1s = np.array([s.p1 for s in segs])
            p2s = np.array([s.p2 for s in segs])
            normals = np.array([s.normal for s in segs])
            lengths = np.array([s.length for s in segs])
            mids = np.array([s.mid for s in segs])
            # closed-form integrals (see _integrate_G_H), evaluated for a
            # block of field points at a time to bound memory use
            block = 256
            for i0 in range(0, n, block):
                i1 = min(n, i0 + block)
                Gb, Hb = _integrate_G_H_block(mids[i0:i1], p1s, p2s, normals, lengths)
                G[i0:i1, :] = Gb
                H[i0:i1, :] = Hb
            # fold the c(x)=1/2 jump term into the diagonal of H
            H[np.diag_indices(n)] -= 0.5
            self.region_H.append(H)
            self.region_G.append(G)

    def _build_unknown_map(self):
        """Global unknown vector layout:
              [ lambda_conductor_seg (one per conductor segment)
                phi_interface_seg    (one per interface segment, shared)
                lambda_master_seg    (one per interface segment) ]
        """
        self.cond_seg_list: List[GeomSeg] = []
        self.iface_master_list: List[GeomSeg] = []
        iface_seen = {}
        for seg in self.geo.segments:
            if seg.kind == 'conductor':
                self.cond_seg_list.append(seg)
            else:
                if seg.is_master:
                    iface_seen[seg.iface_id] = seg
        # stable order by iface_id
        self.iface_master_list = [iface_seen[k] for k in sorted(iface_seen.keys())]

        self.n_cond = len(self.cond_seg_list)
        self.n_iface = len(self.iface_master_list)
        self.n_total = self.n_cond + 2 * self.n_iface

        self.lambda_cond_idx = {id(s): i for i, s in enumerate(self.cond_seg_list)}
        self.phi_iface_idx = {s.iface_id: self.n_cond + i for i, s in enumerate(self.iface_master_list)}
        self.lambda_master_idx = {s.iface_id: self.n_cond + self.n_iface + i
                                   for i, s in enumerate(self.iface_master_list)}

        # give every segment a lookup back to its global row for fast access
        # (row index for the equation this segment contributes; equations
        # are ordered region-by-region, segment-by-segment)
        row = 0
        self.eq_rows = []  # (region_index, local_index_in_region)
        for r_idx, segs in enumerate(self.region_segs):
            for local_i, seg in enumerate(segs):
                seg.global_row = row
                self.eq_rows.append((r_idx, local_i))
                row += 1
        self.n_eq = row
        assert self.n_eq == self.n_total, (self.n_eq, self.n_total)

        # ---- cache per-region column-index arrays (geometry-only, reused
        # across every eps_r variant) ----
        self._region_cond_col = []
        self._region_phi_col = []
        self._region_lam_col = []
        self._region_is_master = []
        self._region_partner_idx = []
        self._region_cond_mask = []
        self._region_cond_conductor_idx = []
        for segs in self.region_segs:
            nloc = len(segs)
            cond_col = np.full(nloc, -1, dtype=int)
            phi_col = np.full(nloc, -1, dtype=int)
            lam_col = np.full(nloc, -1, dtype=int)
            is_master = np.zeros(nloc, dtype=bool)
            partner_idx = np.full(nloc, -1, dtype=int)
            cond_mask = np.zeros(nloc, dtype=bool)
            cond_conductor_idx = np.full(nloc, -1, dtype=int)
            for j, seg in enumerate(segs):
                if seg.kind == 'conductor':
                    cond_col[j] = self.lambda_cond_idx[id(seg)]
                    cond_mask[j] = True
                    cond_conductor_idx[j] = seg.conductor_index
                else:
                    phi_col[j] = self.phi_iface_idx[seg.iface_id]
                    lam_col[j] = self.lambda_master_idx[seg.iface_id]
                    is_master[j] = bool(seg.is_master)
                    partner_idx[j] = seg.partner_region
            self._region_cond_col.append(cond_col)
            self._region_phi_col.append(phi_col)
            self._region_lam_col.append(lam_col)
            self._region_is_master.append(is_master)
            self._region_partner_idx.append(partner_idx)
            self._region_cond_mask.append(cond_mask)
            self._region_cond_conductor_idx.append(cond_conductor_idx)

    # -- linear system for a given (possibly complex) permittivity set --
    def build_matrix(self, eps_r_list) -> np.ndarray:
        """eps_r_list: sequence of (possibly complex) relative permittivity
        for each region, in region index order. Vectorized over columns;
        loops only over local row index within each region."""
        eps_arr = np.asarray(eps_r_list, dtype=complex)
        n = self.n_total
        A = np.zeros((n, n), dtype=complex)
        for r_idx, segs in enumerate(self.region_segs):
            nloc = len(segs)
            if nloc == 0:
                continue
            H = self.region_H[r_idx]
            G = self.region_G[r_idx]
            cond_col = self._region_cond_col[r_idx]
            phi_col = self._region_phi_col[r_idx]
            lam_col = self._region_lam_col[r_idx]
            is_master = self._region_is_master[r_idx]
            partner_idx = self._region_partner_idx[r_idx]

            cmask = cond_col >= 0
            imask = phi_col >= 0
            mmask = imask & is_master
            smask = imask & (~is_master)

            eps_here = eps_arr[r_idx]
            ratio_slave = np.ones(nloc, dtype=complex)
            if np.any(smask):
                ratio_slave[smask] = eps_arr[partner_idx[smask]] / eps_here

            for i in range(nloc):
                row = segs[i].global_row
                Hi = H[i, :]
                Gi = G[i, :]
                Arow = A[row]
                if np.any(cmask):
                    np.add.at(Arow, cond_col[cmask], -Gi[cmask])
                if np.any(imask):
                    np.add.at(Arow, phi_col[imask], Hi[imask])
                if np.any(mmask):
                    np.add.at(Arow, lam_col[mmask], -Gi[mmask])
                if np.any(smask):
                    np.add.at(Arow, lam_col[smask], Gi[smask] * ratio_slave[smask])
        return A

    def build_rhs_and_const(self, eps_r_list, voltages):
        """voltages: dict conductor_index -> voltage (float/complex) for this
        excitation. Returns rhs vector b such that A x = b."""
        n = self.n_total
        b = np.zeros(n, dtype=complex)
        for r_idx, segs in enumerate(self.region_segs):
            nloc = len(segs)
            if nloc == 0:
                continue
            H = self.region_H[r_idx]
            cond_mask = self._region_cond_mask[r_idx]
            if not np.any(cond_mask):
                continue
            cond_conductor_idx = self._region_cond_conductor_idx[r_idx]
            V = np.zeros(nloc, dtype=complex)
            idxs = np.where(cond_mask)[0]
            for j in idxs:
                V[j] = voltages[cond_conductor_idx[j]]
            for i in range(nloc):
                row = segs[i].global_row
                b[row] -= np.dot(H[i, cond_mask], V[cond_mask])
        return b

    def solve_charges(self, eps_r_list, ground_index, signal_indices, lu=None,
                      densities=None):
        """Solve one excitation per signal conductor (unit V, all others incl
        ground at 0V). Returns C (len(signal)xlen(signal)) matrix where
        C[i,j] = charge on signal conductor i when signal conductor j is
        driven to 1V (all others incl ground = 0V). eps_r_list may be
        complex, in which case the returned matrix is complex.
        """
        if lu is None:
            A = self.build_matrix(eps_r_list)
            lu = sla.lu_factor(A)
        n_sig = len(signal_indices)
        C = np.zeros((n_sig, n_sig), dtype=complex)
        for jcol, drive_idx in enumerate(signal_indices):
            voltages = {c: 0.0 for c in range(len(self.geo.conductors))}
            voltages[drive_idx] = 1.0
            b = self.build_rhs_and_const(eps_r_list, voltages)
            x = sla.lu_solve(lu, b)
            # extract charge on every signal conductor
            charge = {c: 0.0 + 0.0j for c in signal_indices}
            for seg in self.cond_seg_list:
                ci = seg.conductor_index
                if ci not in charge:
                    continue
                lam = x[self.lambda_cond_idx[id(seg)]]
                eps_here = eps_r_list[seg.region_index] * EPS0
                charge[ci] += eps_here * lam * seg.length
            for irow, meas_idx in enumerate(signal_indices):
                C[irow, jcol] = charge[meas_idx]
            if densities is not None:
                # surface charge density on every conductor element (incl.
                # ground), in cond_seg_list order -- for the skin-effect R
                densities.append(np.array(
                    [np.real(eps_r_list[sg.region_index] * EPS0
                             * x[self.lambda_cond_idx[id(sg)]]) for sg in self.cond_seg_list]))
        return C, lu


# ----------------------------------------------------------------------
# High level RLGC extraction
# ----------------------------------------------------------------------

@dataclass
class RLGCResult:
    freq_hz: float
    names: List[str]
    R: np.ndarray
    L: np.ndarray
    G: np.ndarray
    C: np.ndarray
    C0: np.ndarray
    Z0_single: Optional[np.ndarray] = None   # sqrt(L/C) diag approx, informational
    eps_eff: Optional[np.ndarray] = None
    L_int: Optional[np.ndarray] = None       # internal (skin-effect) inductance, H/m
    R_dc: Optional[np.ndarray] = None        # DC resistance matrix, ohm/m
    R_hf: Optional[np.ndarray] = None        # skin-effect-limit R at freq_hz (incl. roughness)
    rough_K: Optional[float] = None          # roughness factor at freq_hz (None: smooth)
    roughness: Optional["Roughness"] = None

    @property
    def L_total(self):
        """External + internal inductance (what the lossy line quantities
        and S-parameters use)."""
        return self.L if self.L_int is None else self.L + self.L_int


class FieldSolution:
    """Electrostatic potential / field anywhere in the cross-section, for one
    set of conductor voltages, reconstructed from a BEM solution.

    Inside dielectric region k the potential is given exactly (for the
    discretized boundary data) by the same representation formula the
    solver collocates on the boundary, with c = 1 instead of 1/2:

        phi(x) = sum_j [ H_j(x) phi_j - G_j(x) q_j ]   over region k's elements

    (G_j, H_j: the closed-form element integrals of _integrate_G_H_block).
    Which region a point is in follows from the same double-layer sum with
    unit density: sum_j H_j(x) is 1 inside a bounded region and 0 outside
    it, while for the unbounded (open-air) region it is 0 inside and -1 in
    its "holes". Points in no region are inside a conductor (potential =
    that conductor's voltage, no field) or outside the modeled domain
    (e.g. beyond a coax shield): NaN."""

    def __init__(self, geo, regions, voltages):
        self.geo = geo
        self.regions = regions          # list of dict(p1s, p2s, normals, lengths, phi, q, bounded)
        self.voltages = voltages
        self._cond_paths = None

    def _region_eval(self, k, pts):
        r = self.regions[k]
        if r is None:
            return np.full(len(pts), np.nan), np.full(len(pts), np.nan)
        phi = np.empty(len(pts))
        ind = np.empty(len(pts))
        for i0 in range(0, len(pts), 512):
            G, H = _integrate_G_H_block(pts[i0:i0 + 512], r["p1s"], r["p2s"], r["normals"],
                                        r["lengths"])
            phi[i0:i0 + 512] = H @ r["phi"] - G @ r["q"]
            ind[i0:i0 + 512] = H.sum(axis=1)
        return phi, ind

    def classify(self, pts):
        """Region index for each point (-1: conductor or outside), plus the
        potential there from that region's formula (NaN for -1)."""
        pts = np.asarray(pts, dtype=float)
        region = np.full(len(pts), -1, dtype=int)
        phi = np.full(len(pts), np.nan)
        for k, r in enumerate(self.regions):
            if r is None:
                continue
            p, ind = self._region_eval(k, pts)
            inside = (ind > 0.5) if r["bounded"] else (np.abs(ind) < 0.5)
            take = inside & (region < 0)
            region[take] = k
            phi[take] = p[take]
        return region, phi

    def conductor_at(self, pts):
        """Index of the conductor containing each point, or -1."""
        from matplotlib.path import Path
        if self._cond_paths is None:
            self._cond_paths = []
            for c in self.geo.conductors:
                hole = None if c.hole_polygon is None else Path(c.hole_polygon)
                self._cond_paths.append((Path(c.polygon), hole))
        out = np.full(len(pts), -1, dtype=int)
        for ci, (outer, hole) in enumerate(self._cond_paths):
            m = outer.contains_points(pts)
            if hole is not None:
                m &= ~hole.contains_points(pts)
            out[m & (out < 0)] = ci
        return out

    def potential(self, pts):
        """Potential at each point: from the region formula in a dielectric,
        the conductor's voltage inside a conductor, NaN outside the domain."""
        pts = np.asarray(pts, dtype=float)
        region, phi = self.classify(pts)
        cond = self.conductor_at(pts)
        inc = cond >= 0
        phi[inc] = [self.voltages.get(int(c), 0.0) for c in cond[inc]]
        region[inc] = -1
        return phi, region

    def efield(self, pts, h=None):
        """E = -grad(phi) at each point (central differences of the region's
        own representation formula, which is smooth inside the region);
        zero inside conductors, NaN outside the domain. Returns Ex, Ey,
        region index."""
        pts = np.asarray(pts, dtype=float)
        region, _ = self.classify(pts)
        cond = self.conductor_at(pts)
        region[cond >= 0] = -1
        Ex = np.full(len(pts), np.nan)
        Ey = np.full(len(pts), np.nan)
        Ex[cond >= 0] = 0.0
        Ey[cond >= 0] = 0.0
        if h is None:
            span = np.ptp(pts, axis=0).max() if len(pts) > 1 else 1e-3
            h = max(span, 1e-9) * 1e-5
        for k in range(len(self.regions)):
            m = region == k
            if not np.any(m):
                continue
            p = pts[m]
            stacked = np.vstack([p + [h, 0], p - [h, 0], p + [0, h], p - [0, h]])
            v, _ = self._region_eval(k, stacked)
            n = len(p)
            Ex[m] = -(v[:n] - v[n:2 * n]) / (2 * h)
            Ey[m] = -(v[2 * n:3 * n] - v[3 * n:]) / (2 * h)
        return Ex, Ey, region


def solve_field(geo: Geometry, voltages, vacuum: bool = False) -> FieldSolution:
    """One electrostatic BEM solve (real permittivities) for the given
    conductor voltages {conductor_index: volts} (missing conductors: 0 V),
    returned as a FieldSolution for potential / field evaluation.

    vacuum=True solves with every region at eps_r = 1 (the C0 problem).
    That potential phi0 is, up to a constant factor, the magnetic vector
    potential A_z of the quasi-TEM line: the dielectrics are non-magnetic,
    and in the skin-effect limit each conductor surface is a line of
    constant A_z, so A_z obeys the same Laplace problem as phi0, with
    A_z = phi0 / c0 for currents I = c0 C0 V. The contours of phi0 are
    therefore the H-field lines (H = (1/mu0) curl(A_z z), tangent to the
    contours, |H| = |grad phi0| / eta0), with equal magnetic flux per unit
    length between equally spaced contours."""
    volts = {c: float(voltages.get(c, 0.0)) for c in range(len(geo.conductors))}
    bem = BEMSystem(geo)
    eps = [1.0 if vacuum else float(np.real(r.eps_r)) for r in geo.regions]
    A = bem.build_matrix(eps)
    b = bem.build_rhs_and_const(eps, volts)
    x = np.real(sla.lu_solve(sla.lu_factor(A), b))
    regions = []
    for k, segs in enumerate(bem.region_segs):
        if not segs:
            regions.append(None)
            continue
        phi = np.empty(len(segs))
        q = np.empty(len(segs))
        for j, s in enumerate(segs):
            if s.kind == 'conductor':
                phi[j] = volts[s.conductor_index]
                q[j] = x[bem.lambda_cond_idx[id(s)]]
            else:
                phi[j] = x[bem.phi_iface_idx[s.iface_id]]
                lam = x[bem.lambda_master_idx[s.iface_id]]
                # flux continuity eps_a q_a = -eps_b q_b (normals opposite):
                # the slave side's q follows from the master's lambda
                q[j] = lam if s.is_master else -(eps[s.partner_region] / eps[k]) * lam
        p1s = np.array([s.p1 for s in segs])
        p2s = np.array([s.p2 for s in segs])
        area = 0.5 * np.sum(p1s[:, 0] * p2s[:, 1] - p2s[:, 0] * p1s[:, 1])
        regions.append(dict(p1s=p1s, p2s=p2s, normals=np.array([s.normal for s in segs]),
                            lengths=np.array([s.length for s in segs]), phi=phi, q=q,
                            bounded=area > 0))
    return FieldSolution(geo, regions, volts)


def compute_rlgc(geo: Geometry, freq_hz: float, near_factor: float = 1.5,
                 roughness: Optional[Roughness] = None) -> RLGCResult:
    """RLGC at one frequency. roughness (default: geo.roughness, if set)
    applies a surface-roughness factor to the conductor loss."""
    roughness = _rough_of(geo, roughness)
    gnds = geo.ground_indices()
    if not gnds:
        if geo.num_conductors() == 2:
            return _compute_rlgc_floating_pair(geo, freq_hz, near_factor=near_factor,
                                               roughness=roughness)
        raise ValueError(
            "Geometry has no conductor flagged is_ground=True. A true 2-D open-domain "
            "electrostatic BEM problem is only well-posed without an explicit ground "
            "reference for the special case of exactly two floating conductors (handled "
            "automatically via symmetric/differential excitation); with three or more "
            "conductors and no ground plane/shield, mark one conductor is_ground=True.")
    gnd = gnds[0]
    sig = geo.signal_indices()
    if len(sig) == 0:
        raise ValueError("Geometry needs at least one non-ground (signal) conductor")

    bem = BEMSystem(geo, near_factor=near_factor)

    eps_real = [r.eps_r for r in geo.regions]
    eps_vac = [1.0 for _ in geo.regions]
    has_loss = any(r.tan_delta > 0 for r in geo.regions)
    if has_loss:
        eps_complex = [r.eps_r * (1.0 - 1j * r.tan_delta) for r in geo.regions]

    Creal, _ = bem.solve_charges(eps_real, gnd, sig)
    dens = []
    C0, _ = bem.solve_charges(eps_vac, gnd, sig, densities=dens)

    C = np.real(Creal)
    L = MU0 * EPS0 * np.linalg.inv(np.real(C0))

    omega = 2 * np.pi * freq_hz
    if has_loss and omega > 0:
        Ccplx, _ = bem.solve_charges(eps_complex, gnd, sig)
        Gmat = -omega * np.imag(Ccplx)
    else:
        Gmat = np.zeros_like(C)

    skin = _skin_model_grounded(geo, bem, sig, gnds, dens, np.real(C0))
    R, Lint, Rhf, K = _conductor_fields(skin, freq_hz, roughness)

    names = [geo.conductors[i].name for i in sig]

    eps_eff = np.diag(C) / np.maximum(np.diag(np.real(C0)), 1e-30)
    with np.errstate(divide='ignore', invalid='ignore'):
        z0 = np.sqrt(np.diag(L) / np.maximum(np.diag(C), 1e-30))

    return RLGCResult(freq_hz=freq_hz, names=names, R=R, L=L, G=Gmat, C=C, C0=np.real(C0),
                       Z0_single=z0, eps_eff=eps_eff, L_int=Lint, R_dc=skin.R_dc,
                       R_hf=Rhf, rough_K=K, roughness=roughness)


def _compute_rlgc_floating_pair(geo: Geometry, freq_hz: float, near_factor: float = 1.5,
                                roughness: Optional[Roughness] = None) -> RLGCResult:
    """Special-case solver for exactly two conductors with NO ground/shield
    present (e.g. an isolated twin-lead / balanced pair in free space).

    In 2-D electrostatics the free-space Green's function grows
    logarithmically at infinity, so the plain "one conductor pinned at 0 V,
    solve for the other" exterior BEM problem is only well-posed (and only
    matches the textbook closed-form two-wire capacitance) when the net
    induced charge is zero. That happens automatically under symmetric,
    charge-neutral excitation (V = -0.5, +0.5) but NOT under an arbitrary
    absolute-reference excitation (V = 0, +1) -- the latter is a genuinely
    different (reference-dependent) problem in an unbounded domain. See
    validate.py for a numerical demonstration. This function therefore
    always drives the pair differentially and reports the resulting
    per-unit-length differential/mutual R, L, G, C as 1x1 matrices.
    """
    if geo.num_conductors() != 2:
        raise ValueError("Floating-pair solver requires exactly two conductors")

    bem = BEMSystem(geo, near_factor=near_factor)
    eps_real = [r.eps_r for r in geo.regions]
    eps_vac = [1.0 for _ in geo.regions]
    has_loss = any(r.tan_delta > 0 for r in geo.regions)

    Q_real = _solve_pair_diff(bem, eps_real)
    Q_vac, dens = _solve_pair_diff(bem, eps_vac, densities=True)
    C = np.array([[np.real(Q_real)]])
    C0 = np.array([[np.real(Q_vac)]])
    L = MU0 * EPS0 * np.linalg.inv(C0)

    omega = 2 * np.pi * freq_hz
    if has_loss and omega > 0:
        eps_complex = [r.eps_r * (1.0 - 1j * r.tan_delta) for r in geo.regions]
        Q_cplx = _solve_pair_diff(bem, eps_complex)
        Gmat = np.array([[-omega * np.imag(Q_cplx)]])
    else:
        Gmat = np.zeros_like(C)

    # one loop current: +I on the "+" wire, -I on the other; the surface
    # current follows the vacuum charge density, J = rho / Q
    skin = _skin_model_pair(geo, bem, dens, float(np.real(Q_vac)))
    R, Lint, Rhf, K = _conductor_fields(skin, freq_hz, roughness)
    name = f"{geo.conductors[0].name}<->{geo.conductors[1].name} (differential)"
    eps_eff = np.diag(C) / np.maximum(np.diag(C0), 1e-30)
    with np.errstate(divide='ignore', invalid='ignore'):
        z0 = np.sqrt(np.diag(L) / np.maximum(np.diag(C), 1e-30))
    return RLGCResult(freq_hz=freq_hz, names=[name], R=R, L=L, G=Gmat, C=C, C0=C0,
                       Z0_single=z0, eps_eff=eps_eff, L_int=Lint, R_dc=skin.R_dc,
                       R_hf=Rhf, rough_K=K, roughness=roughness)


def _solve_pair_diff(bem, eps_list, densities=False):
    """Floating pair at -0.5 / +0.5 V: charge on the "+" conductor per 1 V of
    (V2 - V1); with densities=True also the conductor elements' charge
    densities (for the skin-effect R)."""
    A = bem.build_matrix(eps_list)
    lu = sla.lu_factor(A)
    b = bem.build_rhs_and_const(eps_list, {0: -0.5, 1: 0.5})
    x = sla.lu_solve(lu, b)
    Q = {0: 0.0 + 0.0j, 1: 0.0 + 0.0j}
    for seg in bem.cond_seg_list:
        lam = x[bem.lambda_cond_idx[id(seg)]]
        eps_here = eps_list[seg.region_index] * EPS0
        Q[seg.conductor_index] += eps_here * lam * seg.length
    if not densities:
        return Q[1]
    dens = np.array([np.real(eps_list[sg.region_index] * EPS0 * x[bem.lambda_cond_idx[id(sg)]])
                     for sg in bem.cond_seg_list])
    return Q[1], dens


def _polygon_area_perimeter(poly: np.ndarray):
    x = poly[:, 0]
    y = poly[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = 0.5 * np.abs(np.sum(cross))
    seg_len = np.hypot(x2 - x, y2 - y)
    perimeter = float(np.sum(seg_len))
    return area, perimeter


# ----------------------------------------------------------------------
# Conductor loss: surface roughness, skin-effect R matrix, DC blend
# ----------------------------------------------------------------------

ROUGHNESS_MODELS = ("None", "Hammerstad", "Groisse", "Huray")


@dataclass
class Roughness:
    """Conductor surface roughness, applied to every conductor surface as a
    loss factor K(f) >= 1 on the skin-effect resistance (and internal
    reactance).
        Hammerstad (-Jensen): K = 1 + (2/pi) atan(1.4 (Rq/delta)^2)    (-> 2)
        Groisse:              K = 1 + exp(-(delta / (2 Rq))^1.6)         (-> 2)
        Huray (cannonball):   K = 1 + 1.5 SR / (1 + delta/r + delta^2/(2 r^2))
    Rq: RMS roughness (m); r: nodule radius (m); SR: Hall-Huray surface
    ratio N 4 pi r^2 / A_flat (K -> 1 + 1.5 SR at high frequency)."""
    model: str = "None"
    rq: float = 1.0e-6
    nodule_r: float = 0.5e-6
    surface_ratio: float = 2.0

    @property
    def active(self):
        return self.model in ROUGHNESS_MODELS[1:]

    def factor(self, freqs_hz, sigma):
        f = np.maximum(np.asarray(freqs_hz, dtype=float), 1e-30)
        delta = np.sqrt(1.0 / (np.pi * f * MU0 * sigma))
        if self.model == "Hammerstad":
            return 1.0 + (2.0 / np.pi) * np.arctan(1.4 * (self.rq / delta) ** 2)
        if self.model == "Groisse":
            return 1.0 + np.exp(-(delta / (2.0 * self.rq)) ** 1.6)
        if self.model == "Huray":
            r = self.nodule_r
            return 1.0 + 1.5 * self.surface_ratio / (1.0 + delta / r + delta ** 2 / (2.0 * r * r))
        return np.ones_like(f)

    def describe(self):
        if self.model == "Hammerstad":
            return f"Hammerstad-Jensen, Rq = {self.rq * 1e6:g} um"
        if self.model == "Groisse":
            return f"Groisse, Rq = {self.rq * 1e6:g} um"
        if self.model == "Huray":
            return (f"Huray (cannonball), nodule radius {self.nodule_r * 1e6:g} um, "
                    f"surface ratio {self.surface_ratio:g}")
        return "none (smooth conductors)"


def _corner_weights(geo: Geometry, cond_segs) -> np.ndarray:
    """Per conductor element: the factor l * int(w^2) / (int w)^2 by which a
    constant element under-counts int(J^2 dl) next to a convex metal corner,
    where the surface charge / current density goes as r^(nu - 1),
    nu = pi / beta (beta: exterior angle, > pi at a convex corner). Along a
    polygon edge from corner a to corner b, w = s^(nu_a-1) (L - s)^(nu_b-1)
    (nu = 1 at a non-singular vertex). Elements not on an edge with a
    singular end get 1."""
    from scipy.integrate import quad
    edges = {}
    for ci, c in enumerate(geo.conductors):
        polys = [(np.asarray(c.polygon, dtype=float), False)]
        if c.hole_polygon is not None:
            polys.append((np.asarray(c.hole_polygon, dtype=float), True))
        el = []
        for P, is_hole in polys:
            if len(P) > 1 and np.allclose(P[0], P[-1]):
                P = P[:-1]
            n = len(P)
            if n < 3:
                continue
            area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
            metal_left = (area > 0) != is_hole       # metal on the left of the edge direction
            nu = np.ones(n)
            for i in range(n):
                a = P[i - 1] - P[i]
                b = P[(i + 1) % n] - P[i]
                ang = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)   # a -> b, counter-clockwise
                alpha = (-ang) % (2 * np.pi) if metal_left else ang % (2 * np.pi)
                beta = 2 * np.pi - alpha                             # dielectric-side angle
                if beta > 1.15 * np.pi:
                    nu[i] = np.pi / beta
            for i in range(n):
                el.append((P[i], P[(i + 1) % n], nu[i], nu[(i + 1) % n]))
        edges[ci] = el
    wts = np.ones(len(cond_segs))
    for e, sg in enumerate(cond_segs):
        for (A, B, na, nb) in edges.get(sg.conductor_index, ()):
            d = B - A
            Le = float(np.hypot(*d))
            if Le <= 0:
                continue
            u = d / Le
            v1, v2 = sg.p1 - A, sg.p2 - A
            s1, s2 = float(v1 @ u), float(v2 @ u)
            o1 = abs(v1[0] * u[1] - v1[1] * u[0])
            o2 = abs(v2[0] * u[1] - v2[1] * u[0])
            tol = 1e-6 * Le + 1e-12
            if o1 > tol or o2 > tol or min(s1, s2) < -tol or max(s1, s2) > Le + tol:
                continue
            if na < 1.0 or nb < 1.0:
                lo, hi = sorted((min(max(s1, 0.0), Le), min(max(s2, 0.0), Le)))
                if hi > lo:
                    def w(x):
                        return (max(x, 1e-300) ** (na - 1.0)) * (max(Le - x, 1e-300) ** (nb - 1.0))
                    i1 = quad(w, lo, hi, limit=200)[0]
                    i2 = quad(lambda x: w(x) ** 2, lo, hi, limit=200)[0]
                    if i1 > 0:
                        wts[e] = (hi - lo) * i2 / i1 ** 2
            break
    return wts


def _conductor_area(c: ConductorInfo) -> float:
    area, _ = _polygon_area_perimeter(c.polygon)
    if c.hole_polygon is not None:
        area -= _polygon_area_perimeter(c.hole_polygon)[0]
    return max(area, 1e-30)


@dataclass
class SkinEffectModel:
    """Frequency-independent pieces of the conductor impedance:
    R_dc (n, n) and, per distinct conductivity sigma, the geometry matrix
    M = sum J J w dl over that sigma's conductor elements, so that
    R_hf(f) = sum_sigma sqrt(pi f mu0 / sigma) K(f, sigma) M_sigma."""
    R_dc: np.ndarray
    terms: List[Tuple[float, np.ndarray]]

    def R_hf(self, freqs_hz, roughness: Optional[Roughness] = None):
        """(nf, n, n) skin-effect-limit resistance, roughness included."""
        f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        out = np.zeros((len(f),) + self.R_dc.shape)
        for sigma, M in self.terms:
            k = np.sqrt(np.pi * np.maximum(f, 0.0) * MU0 / sigma)
            if roughness is not None and roughness.active:
                k = k * roughness.factor(f, sigma)
            out += k[:, None, None] * M[None, :, :]
        return out

    def impedance(self, freqs_hz, roughness: Optional[Roughness] = None):
        """(R, L_int), each (nf, n, n): Z_int = sqrtm(R_dc^2 + 2j R_hf^2)."""
        f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        f_eff = np.maximum(f, 1e-3)              # internal L has a finite DC limit
        Rhf = self.R_hf(f_eff, roughness)
        n = self.R_dc.shape[0]
        R = np.empty((len(f), n, n))
        Lint = np.empty((len(f), n, n))
        D2 = self.R_dc @ self.R_dc
        for k in range(len(f)):
            Z2 = D2 + 2j * (Rhf[k] @ Rhf[k])
            if n == 1:
                Z = np.sqrt(Z2)
            else:
                Z = sla.sqrtm(Z2)
                Z = 0.5 * (Z + Z.T)                   # symmetric (round-off)
            R[k] = np.real(Z)
            Lint[k] = np.imag(Z) / (2 * np.pi * f_eff[k])
        return R, Lint


def _skin_model(geo: Geometry, bem: "BEMSystem", dens: np.ndarray, Jmap: np.ndarray,
                R_dc: np.ndarray) -> SkinEffectModel:
    """dens: (m, n_cond_seg) vacuum charge densities for m excitations;
    Jmap: (n, m) turns them into unit-current densities J = Jmap @ dens."""
    segs = bem.cond_seg_list
    J = Jmap @ dens                                                    # (n, n_seg)
    dl = np.array([sg.length for sg in segs]) * _corner_weights(geo, segs)
    sig_e = np.array([geo.conductors[sg.conductor_index].conductivity for sg in segs])
    terms = []
    for sigma in np.unique(sig_e):
        m = sig_e == sigma
        M = (J[:, m] * dl[m]) @ J[:, m].T
        terms.append((float(sigma), 0.5 * (M + M.T)))
    return SkinEffectModel(R_dc=R_dc, terms=terms)


def _skin_model_grounded(geo, bem, sig, gnds, dens_list, C0) -> SkinEffectModel:
    """Unit current on signal line i (return in the grounds): its voltages
    are V = C0^-1 e_i, so J_i = sum_j (C0^-1)_ji rho_j."""
    rdc = np.array([1.0 / (geo.conductors[i].conductivity * _conductor_area(geo.conductors[i]))
                    for i in sig])
    g_cond = sum(geo.conductors[g].conductivity * _conductor_area(geo.conductors[g]) for g in gnds)
    R_dc = np.diag(rdc) + 1.0 / g_cond          # shared ground return: off-diagonal too
    return _skin_model(geo, bem, np.array(dens_list), np.linalg.inv(C0).T, R_dc)


def _skin_model_pair(geo, bem, dens, Q) -> SkinEffectModel:
    """Floating pair driven differentially: J = rho / Q for a unit loop current."""
    rdc = sum(1.0 / (c.conductivity * _conductor_area(c)) for c in geo.conductors)
    return _skin_model(geo, bem, np.atleast_2d(dens), np.array([[1.0 / Q]]),
                       np.array([[rdc]]))


def _rough_of(geo, roughness):
    if roughness is None:
        roughness = getattr(geo, "roughness", None)
    return roughness if (roughness is not None and roughness.active) else None


def _conductor_fields(skin: SkinEffectModel, freq_hz, roughness):
    """R, L_int, R_hf, K at one frequency, for RLGCResult."""
    R, Lint = skin.impedance([freq_hz], roughness)
    Rhf = skin.R_hf([max(freq_hz, 1e-3)], roughness)[0]
    K = None
    if roughness is not None:
        sig0 = skin.terms[0][0] if skin.terms else 5.8e7
        K = float(roughness.factor([max(freq_hz, 1e-3)], sig0)[0])
    return R[0], Lint[0], Rhf, K


# ----------------------------------------------------------------------
# Multi-frequency RLGC evaluation (for S-parameter sweeps)
# ----------------------------------------------------------------------
#
# compute_rlgc() above is exact but, for a single frequency point, re-runs
# the (expensive) dense BEM solve. A wide sweep of hundreds of frequency
# points does NOT need hundreds of BEM solves: inspecting compute_rlgc's
# formulas shows that only R(f) and G(f) actually depend on frequency, and
# both do so through simple closed forms that are cheap to re-evaluate --
#   * L and C (and C0) come from purely electrostatic solves (no omega
#     anywhere in build_matrix/solve_charges) -- frequency independent.
#   * G = -omega * Im(C_complex); the complex-permittivity solve itself
#     doesn't depend on omega, so Im(C_complex) is a FIXED matrix and
#     G(f) is exactly proportional to omega -- one solve, then a per-
#     frequency scalar multiply.
#   * R(f) and L_int(f) come from Z_int = sqrtm(R_dc^2 + 2j R_hf(f)^2), where
#     R_dc and the skin-effect geometry matrices (SkinEffectModel) come from
#     the same vacuum solve as C0, and R_hf(f) = sqrt(pi f mu0 / sigma)
#     K_rough(f) M -- closed forms, cheap at any number of frequencies.
#
# compute_rlgc_vs_freq() below therefore does the expensive BEM assembly
# and the (up to) three linear solves ONCE, then evaluates R(f)/G(f) at an
# arbitrary frequency array analytically from those fixed results -- using
# exactly the same formulas as compute_rlgc(), just factored for reuse
# across a sweep. validate.py cross-checks that, at any single frequency,
# this produces identical R/L/G/C to calling compute_rlgc() directly.

@dataclass
class MultiFreqRLGCResult:
    freq_hz: np.ndarray      # (nf,)
    names: List[str]
    R: np.ndarray            # (nf, n, n) ohm/m -- frequency dependent (skin effect)
    L: np.ndarray            # (n, n) H/m -- frequency independent
    G: np.ndarray            # (nf, n, n) S/m -- frequency dependent (dielectric loss)
    C: np.ndarray            # (n, n) F/m -- frequency independent
    C0: np.ndarray           # (n, n) F/m -- frequency independent (vacuum capacitance)
    L_int: Optional[np.ndarray] = None   # (nf, n, n) H/m internal (skin-effect) inductance
    roughness: Optional[Roughness] = None

    @property
    def L_total(self):
        """(nf, n, n): external + internal inductance."""
        return self.L[None, :, :] + (0.0 if self.L_int is None else self.L_int)


def compute_rlgc_vs_freq(geo: Geometry, freqs_hz, near_factor: float = 1.5,
                         roughness: Optional[Roughness] = None) -> MultiFreqRLGCResult:
    """Same physical model as compute_rlgc(), evaluated over an array of
    frequencies with only the minimum necessary BEM solves (see module
    note above). Mirrors compute_rlgc()'s dispatch between the grounded
    and floating-pair (no-ground, exactly-2-conductor) cases."""
    freqs_hz = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    roughness = _rough_of(geo, roughness)
    gnds = geo.ground_indices()
    if not gnds:
        if geo.num_conductors() == 2:
            return _compute_rlgc_vs_freq_floating_pair(geo, freqs_hz, near_factor=near_factor,
                                                       roughness=roughness)
        raise ValueError(
            "Geometry has no conductor flagged is_ground=True. A true 2-D open-domain "
            "electrostatic BEM problem is only well-posed without an explicit ground "
            "reference for the special case of exactly two floating conductors (handled "
            "automatically via symmetric/differential excitation); with three or more "
            "conductors and no ground plane/shield, mark one conductor is_ground=True.")
    gnd = gnds[0]
    sig = geo.signal_indices()
    if len(sig) == 0:
        raise ValueError("Geometry needs at least one non-ground (signal) conductor")

    bem = BEMSystem(geo, near_factor=near_factor)

    eps_real = [r.eps_r for r in geo.regions]
    eps_vac = [1.0 for _ in geo.regions]
    has_loss = any(r.tan_delta > 0 for r in geo.regions)

    Creal, _ = bem.solve_charges(eps_real, gnd, sig)
    dens = []
    C0c, _ = bem.solve_charges(eps_vac, gnd, sig, densities=dens)
    C = np.real(Creal)
    C0 = np.real(C0c)
    L = MU0 * EPS0 * np.linalg.inv(C0)

    n = len(sig)
    nf = len(freqs_hz)
    if has_loss:
        eps_complex = [r.eps_r * (1.0 - 1j * r.tan_delta) for r in geo.regions]
        Ccplx, _ = bem.solve_charges(eps_complex, gnd, sig)
        ImC = np.imag(Ccplx)                       # (n, n), frequency-independent
        omega = 2 * np.pi * freqs_hz                # (nf,)
        G = -omega[:, None, None] * ImC[None, :, :]  # (nf, n, n)
    else:
        G = np.zeros((nf, n, n))

    skin = _skin_model_grounded(geo, bem, sig, gnds, dens, C0)
    R, Lint = skin.impedance(freqs_hz, roughness)
    names = [geo.conductors[i].name for i in sig]
    return MultiFreqRLGCResult(freq_hz=freqs_hz, names=names, R=R, L=L, G=G, C=C, C0=C0,
                               L_int=Lint, roughness=roughness)


def _compute_rlgc_vs_freq_floating_pair(geo: Geometry, freqs_hz: np.ndarray,
                                         near_factor: float = 1.5,
                                         roughness: Optional[Roughness] = None) -> MultiFreqRLGCResult:
    """Multi-frequency counterpart of _compute_rlgc_floating_pair(); see its
    docstring for why the symmetric (-0.5V/+0.5V) excitation is required."""
    if geo.num_conductors() != 2:
        raise ValueError("Floating-pair solver requires exactly two conductors")

    bem = BEMSystem(geo, near_factor=near_factor)
    eps_real = [r.eps_r for r in geo.regions]
    eps_vac = [1.0 for _ in geo.regions]
    has_loss = any(r.tan_delta > 0 for r in geo.regions)

    Q_real = _solve_pair_diff(bem, eps_real)
    Q_vac, dens = _solve_pair_diff(bem, eps_vac, densities=True)
    C = np.array([[np.real(Q_real)]])
    C0 = np.array([[np.real(Q_vac)]])
    L = MU0 * EPS0 * np.linalg.inv(C0)

    nf = len(freqs_hz)
    if has_loss:
        eps_complex = [r.eps_r * (1.0 - 1j * r.tan_delta) for r in geo.regions]
        Q_cplx = _solve_pair_diff(bem, eps_complex)
        ImQ = float(np.imag(Q_cplx))
        omega = 2 * np.pi * freqs_hz
        G = (-omega * ImQ).reshape(nf, 1, 1)
    else:
        G = np.zeros((nf, 1, 1))

    skin = _skin_model_pair(geo, bem, dens, float(np.real(Q_vac)))
    R, Lint = skin.impedance(freqs_hz, roughness)
    name = f"{geo.conductors[0].name}<->{geo.conductors[1].name} (differential)"
    return MultiFreqRLGCResult(freq_hz=freqs_hz, names=[name], R=R, L=L, G=G, C=C, C0=C0,
                               L_int=Lint, roughness=roughness)
