# BEM Transmission-Line RLGC Solver

A 2-D Boundary Element Method (BEM) electrostatic solver that extracts
per-unit-length **R, L, G, C** parameters for common transmission-line
cross-sections, with a Tkinter GUI for entering geometry/material
parameters and viewing the cross-section drawing and results.

Version 1.12.0 (2026-11-28). Developed by Ray Anderson WB6TPU with
assistance from Claude.ai (wb6tpu@gmail.com). Free software under the GNU
General Public License v3 or later -- see "License" at the end and the
`LICENSE` file.

## Quick start

```bash
pip install -r requirements.txt
python3 main.py
```

Or, using the single-file build (everything in one script -- see below):

```bash
pip install -r requirements.txt
python3 bem_tline_solver_1_12_0.py      # the version number is part of the name
```

(On Debian/Ubuntu, Tkinter is a separate package: `sudo apt-get install python3-tk`.)

In the GUI: pick a **geometry preset** (Microstrip, Coupled Microstrip,
Coplanar Waveguide (CPW), Grounded Coplanar Waveguide (CPWG), Coupled CPW,
Coupled CPWG, Stripline, Coupled Stripline, Broadside Coupled Stripline,
Coaxial, Parallel Wires, Twin-Lead) and adjust dimensions/materials/frequency -- the cross-section drawing updates
by itself as you type (a fraction of a second after you stop) -- then
click **Solve (BEM)** to run the boundary-element solve and see the R/L/G/C
matrices. Click **Save results to file...** to write the R/L/G/C matrices
(plus the input parameters used, for reproducibility) to a plain-text
`.txt` file of your choosing. The saved report always reflects whatever was
last solved, even if you've since changed a field or switched presets
without re-solving.

For a 2-conductor **coupled/differential** preset (Coupled Microstrip, Coupled
CPW, Coupled CPWG, Coupled Stripline, Broadside Coupled Stripline), the results also report the pair's even/odd-mode
(common/differential) quantities -- differential impedance, common-mode
impedance, and the odd-/even-mode characteristic and lossless impedances and
`eps_eff` -- alongside the per-conductor Z0/eps_eff/vp. See "Differential,
common-mode and modal impedances" below.

Every preset with a PCB trace (all except Coaxial and Parallel Wires)
describes the trace's cross-section with **Trace width, top**, **Trace
width, bottom**, **Etchback x/2 (top)**, **Undercut x/2 (bottom)** and
**Etch factor** fields -- see "Trace cross-section" below.

Every preset with exposed top-layer copper (Microstrip, Coupled Microstrip,
CPW, Coupled CPW) also has **coating** fields, parametrized like Polar
SI8000's coated structures: **C1** (coating thickness above the substrate),
**C2** (coating thickness above the trace), **CEr** and loss tangent, for
modeling a soldermask or conformal coating over the trace(s) (and, on
CPW/Coupled CPW, the ground fingers). C1 = C2 = 0, the default, means no
coating -- see "Soldermask / conformal coating" below.

The **Stripline** and **Coupled Stripline** presets can have a different
dielectric above and below the trace (e.g. a core below and prepreg above):
set **Upper dielectric Er2** (and its loss tangent) and the **lower
dielectric thickness H1**; the "Dielectric material" panel then describes
the lower layer. Er2 = 0 and H1 = 0 (the defaults) keep the original
homogeneous, centered stripline -- see "Two-layer stripline" below.

A **Length units** selector (mm / mils) sits just below the geometry preset
picker and applies to every physical-length dimension field (trace widths,
gaps, substrate/dielectric thickness, ground-to-ground spacing, radii,
spacings, and so on) across all ten presets; mesh density and the
model-width factor are unaffected since they aren't physical lengths.
Switching it converts whatever numbers are currently in those fields to the
new unit (so the underlying geometry you were editing doesn't change), and
the saved results report records which unit was actually used for each
preset's inputs. The cross-section drawing's x/y axes are labeled and
scaled to match -- "x (mm)" / "y (mm)" or "x (mils)" / "y (mils)" -- instead
of meters, and relabel immediately if you switch units (the drawing itself
doesn't change, only how its axes are read out). Tick marks are placed at
round numbers in the displayed unit (e.g. 0, 5, 10 mils -- not mm ticks
relabeled as 3.937, 7.874 mils), including when zoomed in, and the
toolbar's cursor readout uses the displayed unit too. Field values
converted between units are rounded to 12 significant digits, so e.g.
1.38 mils shows as 0.035052 mm rather than 0.03505199999.

**Live cross-section.** There is no separate Preview step: every edit to a
dimension, mesh or material field redraws the cross-section about 0.3 s
after you stop typing (one redraw per burst of typing). Building and
drawing a geometry takes tens of milliseconds even at fine mesh densities,
so this costs nothing noticeable -- only **Solve (BEM)** does the
expensive work. While a number is half-typed or empty, or the values
describe an impossible geometry (e.g. a stripline trace that doesn't fit
between the grounds, or an etch that removes a ground finger), the status
line says so in red and the last valid drawing stays up -- no error
dialog interrupts your typing. If you zoom or pan the drawing with the
toolbar, that view is kept while you edit the same preset (handy for
watching a small detail like an etched edge or a coating); the toolbar's
Home button returns to the automatic fit, and switching presets always
re-fits. After a Solve, editing any input marks the results panel
"inputs changed since this Solve" and greys out the Z0 summary, until you
solve again (or edit the values back); a saved report always describes the
inputs that were actually solved.

After a successful **Solve (BEM)**, the **Generate S-parameters...** button
(next to Save results) opens a dialog where you give the line a physical
**length** and a **frequency sweep**, and it computes the exact S-parameters
of that length of transmission line from the already-solved RLGC matrices --
see "S-parameters" below.

## Files

| File | Purpose |
|---|---|
| `bem_core.py` | The BEM engine: geometry/segment data structures, boundary-element assembly (multi-region, multi-dielectric), linear solve, and RLGC extraction, including the frequency-sweep-efficient `compute_rlgc_vs_freq`. |
| `geometries.py` | Parametric cross-section generators: Microstrip, Coupled Microstrip, Coplanar Waveguide (CPW, and grounded CPWG with a backside ground plane), Coupled CPW (differential; also grounded, Coupled CPWG), Stripline, Coupled Stripline (differential), Broadside Coupled Stripline (differential, traces stacked on the two faces of a core), Coaxial, Parallel Wires (bare or insulated), Twin-Lead (insulated pair joined by a dielectric web; the same builder) -- with an optional trapezoidal (etched) signal-trace cross-section (`etchback` / `undercut` per-side trims of the top / bottom, a signed `etch_factor`, or an explicit `w_top`) on every preset except Coaxial/Parallel Wires. |
| `sparams.py` | RLGC(f) + line length -> S-parameters (exact, any number of signal conductors) and Touchstone (`.sNp`) file output, plus even/odd-mode differential/common-mode impedance (`modal_quantities`) for 2-conductor coupled lines. |
| `gui_app.py` | The Tkinter GUI (inputs, live cross-section drawing, results display, S-parameter dialog, parameter sweep / target search, Monte Carlo). |
| `main.py` | Entry point (`python3 main.py`). |
| `validate.py` | Validates the solver against closed-form analytic formulas (coax, twin-lead), internal-consistency checks, and the trapezoidal-trace geometry/physics. Run `python3 validate.py`. |
| `validate_sparams.py` | Validates `sparams.py`'s S-parameters against an independent closed-form scalar formula, reciprocity/passivity, a symmetric-coupled-line even/odd-mode cross-check, and the differential/common-mode impedance formulas. Run `python3 validate_sparams.py`. |
| `smoke_test_gui.py` | Drives the actual GUI code paths for every preset without a display (useful under Xvfb / CI). |
| `bem_tline_solver_<version>.py` (e.g. `bem_tline_solver_1_12_0.py`) | **All of the above (except the test scripts) merged into one standalone file** -- same code, just concatenated with the cross-file imports removed, for when a single portable `.py` is more convenient than a package. Run it the same way, e.g. `python3 bem_tline_solver_1_12_0.py`. The file name carries the version (dots as underscores), so copies from different releases can sit side by side and you can tell them apart. The multi-file layout above is still the one to edit/extend; treat the single-file build as a generated convenience copy. |
| `build_single_file.py` | Regenerates the single-file build from the files above, naming it after `APP_VERSION` in `bem_core.py` and removing earlier generated builds from the folder (other versions, or the pre-1.2.2 `bem_tline_solver_single_file.py`). Run `python3 build_single_file.py` after editing `bem_core.py` / `geometries.py` / `sparams.py` / `gui_app.py` / `main.py` to keep the single-file build in sync. It keeps only one `if __name__ == "__main__"` start-up block in the merged file (and refuses to write one with more), since earlier builds carried both `gui_app.py`'s and `main.py`'s, which reopened the GUI after the window was closed. |
| `README_bem_tline_solver_<version>.md` (e.g. `README_bem_tline_solver_1_12_0.md`) | This file. Named after the version, like the single-file build; `build_single_file.py` renames it when the version changes. |
| `LICENSE` | The full text of the GNU General Public License, version 3. |

## Method summary

For a quasi-TEM cross-section (conductors embedded in one or more
piecewise-homogeneous dielectric regions), the potential in each region
satisfies Laplace's equation. The solver discretizes every conductor
surface and every dielectric-dielectric interface into straight boundary
elements and collocates the standard direct boundary integral equation at
each element's midpoint, using the free-space 2-D Green's function
`G = (1/2*pi) * ln|r|`. The single- and double-layer integrals over each
straight element are evaluated in closed form (exact, however close the
collocation point is to the element -- important for thin dielectric
layers such as a soldermask, where the two faces of the layer are much
closer together than an element is long). Conductors are Dirichlet boundaries (known voltage,
unknown surface charge); interfaces carry both unknown potential and
unknown flux, tied together by continuity of potential and continuity of
the normal D-field. All of it is assembled into one sparse global linear
system per region and solved once per excitation.

* **C** — capacitance matrix, from a solve with the true region permittivities.
* **C0** — same geometry solved with every region forced to vacuum
  (`eps_r = 1`); used for **L = mu0 * eps0 * inv(C0)**, exact for TEM lines
  and the standard approximation for quasi-TEM (microstrip-like) lines —
  the same technique essentially every 2-D "field solver" RLGC tool uses.
* **G** — from a solve using complex permittivity
  `eps = eps0 * eps_r * (1 - j*tan_delta)`; `G = -omega * Im(C_complex)`.
* **R** and **L_int** (series resistance and internal inductance) — from
  the surface current of the same vacuum solve; see *Conductor loss* below.

### Conductor loss: R, internal inductance and surface roughness

**Skin-effect limit.** When the skin depth is small compared with the
conductor, the current flows in a thin layer on every conductor surface --
the signal traces, the ground plane(s), a coax shield's inner wall. In that
limit the surface current density is proportional to the surface charge
density of the vacuum solve (the magnetic vector potential obeys the same
Laplace problem as the vacuum potential), so the solver already knows how
the current is spread: crowded at trace edges and corners, concentrated in
the ground plane under the trace, pushed to the facing sides of nearby
conductors (proximity effect). For a unit current on line *i*
(`J_i = sum_j (C0^-1)_ji * rho_j`) the power-loss (perturbational) method
gives the full resistance matrix

```
R_hf,ik = sum over every conductor element of  R_s * J_i * J_k * dl
R_s     = sqrt(pi * f * mu0 / sigma)                  (surface resistance)
```

including the ground return and the mutual (off-diagonal) terms, so the
odd and even modes of a coupled pair have their own conductor loss. At a
sharp metal corner the charge density is singular (`~ r^-1/3` at a
90-degree corner); a constant boundary element averages that peak and
under-counts the loss, so each element next to a corner is weighted by
the exact ratio for the corner's singular exponent (`nu = pi / exterior
angle`). With that correction the result is converged at the default mesh
(0.2% between mesh densities 12 and 48 for the default microstrip).

**Surface roughness** (Conductor material > Roughness) multiplies `R_hf` by
a factor `K(f) >= 1`, applied to every conductor surface:

| Model | Entries | K(f) | High-f limit |
|---|---|---|---|
| None | -- | 1 (smooth) | 1 |
| Hammerstad (Hammerstad-Jensen) | Rq: RMS roughness (um) | `1 + (2/pi) atan(1.4 (Rq/delta)^2)` | 2 |
| Groisse | Rq (um) | `1 + exp(-(delta / 2Rq)^1.6)` | 2 |
| Huray (cannonball) | r: nodule radius (um); SR: Hall-Huray surface ratio `N 4 pi r^2 / A_flat` | `1 + 1.5 SR / (1 + delta/r + delta^2/(2 r^2))` | 1 + 1.5 SR |

`delta` is the skin depth. Hammerstad and Groisse saturate at 2 and fit
moderate roughness; Huray follows the nodules on modern treated foils and
can exceed 2. Use the foil vendor's numbers or values fitted to
measurements.

**DC and the blend.** At DC each conductor's resistance is `1/(sigma A)`;
the ground pieces carry the return in parallel and are shared by every
line, so `R_dc` has off-diagonal terms too. The two limits are joined as
a complex internal impedance

```
Z_int = sqrtm(R_dc^2 + 2j R_hf^2)      R = Re(Z_int)     L_int = Im(Z_int) / omega
```

which is exact at both ends: `R_dc` at DC, `R_hf (1 + j)` in the skin-effect
limit (`omega L_int = R`), and for a round wire the DC internal inductance
`mu0 / (8 pi)`. In between -- skin depth comparable to the conductor
thickness, roughly 2 to 200 MHz for 1 oz copper -- it is a smooth
approximation; a full current-distribution solve would be needed for
exact values there. The DC ground resistance uses the modelled ground
width (the *model half-width factor*), which matters only near DC.

**Internal inductance.** `L` (from `C0`) is the external inductance and is
what the lossless `Z0`, `eps_eff`, `vp` and delay use. The conductors'
internal inductance `L_int(f)` -- equal to `R_hf / omega` at high
frequency, larger at low frequency -- is added to `L` in every lossy
quantity: the complex `Zc`, attenuation, `Z_diff` / `Z_common`, sweep
outputs and the S-parameters.

The results report lists `R_dc`, `R_hf` (with the roughness factor `K`),
`L_int` and the skin depth under the R matrix.

### A subtlety worth knowing: floating (ungrounded) conductor pairs

In 2-D electrostatics the free-space Green's function grows logarithmically
at infinity. For a structure with a real ground plane/shield (microstrip,
CPW, stripline, coax) this is harmless — the nearby ground plane captures
essentially all of the field, and the solver's standard "one ground
conductor pinned at 0 V" formulation matches known formulas to a fraction
of a percent (see `validate.py`). But for **two isolated conductors with no
ground reference at all** (an open twin-lead pair), the naive "pin one
conductor at 0 V" excitation is not well-posed in an unbounded 2-D domain
and gives a systematically wrong answer (verified in `validate.py`: about
+19% error against the closed-form twin-lead formula). The fix, used
automatically whenever a geometry has exactly two conductors and neither is
flagged as ground, is to excite the pair symmetrically
(`-0.5 V` / `+0.5 V`), which enforces charge neutrality by symmetry and
reproduces the classical formula to ~0.01%. This is implemented in
`bem_core._compute_rlgc_floating_pair` and used by the "Parallel Wires"
preset.

## Validation

`python3 validate.py` checks:

* Coaxial line C, L vs. the closed-form `C = 2*pi*eps/ln(b/a)`,
  `L = (mu0/2*pi)*ln(b/a)` — matches to ~0.003%.
* Parallel round wires vs. the closed-form twin-lead formula
  `C = pi*eps / arccosh(d/2a)` — matches to ~0.01% (via the floating-pair
  method above).
* Dielectric loss: coax `G` vs. the exact single-dielectric relation
  `G = omega * C * tan_delta` — matches to <0.01%.
* A very wide microstrip trace approaching the ideal parallel-plate
  capacitance (sanity range check; fringing legitimately adds a further
  ~5-10%).
* Smoke tests (physically sane, positive-definite results with the right
  sign of mutual capacitance) for microstrip, coupled microstrip, CPW,
  coupled CPW, stripline, and coupled stripline, including a check that
  (coupled) stripline's effective permittivity comes out equal to the
  (single, homogeneous) dielectric's `er` for both conductors, as it must.
* Two-layer stripline (`test_stripline_two_layer`): an exact wide-strip
  check, dC/dw = eps0*(er_below/h_below + er_above/h_above), matched to
  ~0.001%; upside-down mirror symmetry to machine precision; physical
  bounds; a transparent interface between identical dielectrics.
* Closed-form element integrals (`test_near_singular_integrals`) vs.
  independent references down to a distance of 1e-5 element lengths.
* Conductor loss (`test_conductor_loss`): coax `R` vs. the exact
  `R_s/(2 pi) (1/a + 1/b)` and parallel wires vs. the exact proximity-effect
  formula `R_s/(pi a) x/sqrt(x^2 - 1)`, `x = D/2a` (both to ~0.03%, at
  D/2a = 6 and 1.5); microstrip (35 and 10 um thick) and stripline vs.
  Wheeler's incremental-inductance rule `R = (R_s/mu0) dL/dn` (within
  0.3-1.3%); mesh convergence; the DC limits (`R = R_dc`, wire
  `L_int = mu0/(8 pi)`) and the skin-effect limit (`omega L_int = R`);
  a symmetric, positive-definite coupled-pair `R` with a positive mutual
  term that vanishes as the pair separates; and each roughness model's
  limits and exact scaling of `R_hf`.
* Soldermask/conformal coating (`test_soldermask`): Polar SI8000's own
  "Coated Microstrip 1B" example (matches its 75.00 ohm to ~0.3%), plus
  uncoated regression, physical direction, monotonicity in C1 and C2,
  continuity between the conformal and flat-slab models, and symmetry --
  see "Soldermask / conformal coating" below.

## Coupled (differential) presets

* **Coupled CPW** places two signal traces side by side with a center gap
  `gc`, flanked on the outside by the usual two coplanar ground fingers
  (gap `s`, width `g_w`) — i.e. ground / gap / sig1 / center-gap / sig2 /
  gap / ground, with no separate center ground strip.
* **Grounded Coplanar Waveguide (CPWG)** and **Coupled CPWG** are their own
  entries in the geometry dropdown, directly below CPW and Coupled CPW:
  the same cross-sections and fields, plus a full ground plane under the
  substrate (in `geometries.py`, `build_cpw(..., backside_ground=True)` /
  `build_coupled_cpw(..., backside_ground=True)`; `geometries.PRESETS`
  lists them too). This replaces the "Backside ground plane (CPWG)"
  checkbox the CPW presets used to have.
* **Coupled Stripline** places two traces (width `w`, edge-to-edge gap `s`)
  side by side at the midplane between two full-width ground planes,
  exactly like Stripline but with a second trace.

## Trace cross-section: top/bottom width, etchback, undercut

In the GUI the trace's cross-section is set with five fields (each is a
per-trace value on the coupled presets):

| Field | Meaning |
| --- | --- |
| Trace width, top | Width of the trace's top face |
| Trace width, bottom | Width of its bottom face (on the dielectric) |
| Etchback x/2, top | Per-side trim of the TOP, used when the two widths are equal |
| Undercut x/2, bottom | Per-side trim of the BOTTOM, used when the two widths are equal |
| Etch factor | Alternative to etchback for the top: x/2 = T / etch factor (0 = off) |

* **Top and bottom widths different:** the trace is built with exactly
  those widths (either may be the wider one), and etchback, undercut and
  etch factor are ignored -- the status line and the results report say so
  if any of them is non-zero.
* **Top and bottom widths equal (W):** etchback and undercut take effect,
  each removing its amount from both the left and right edge:
  top = W - 2*etchback, bottom = W - 2*undercut. Example: 5 mil top and
  bottom with 0.5 mil etchback gives a 5 - 0.5 - 0.5 = 4 mil top and a 5 mil
  bottom. Both can be used together. The etch factor can be used instead of
  the etchback dimension (x/2 = T/EF); setting both is reported as a
  conflict rather than guessed. Undercut works with either.
* **CPW presets:** the coplanar ground fingers are on the same copper layer
  and get the same per-side trims at the top and bottom as the signal trace,
  with s and the ground finger width taken as the nominal (artwork)
  dimensions. With different top/bottom widths entered directly, the bottom
  width is the reference for s and the finger width, as before.

In `geometries.py` the same choices are the `w` (nominal width),
`etchback`, `undercut` and `etch_factor` arguments of every PCB builder,
resolved by `geometries.resolve_trace_widths()`. The older `w_top`
argument (an explicit top width, with the bottom at `w`) is still accepted
-- the GUI uses it for the different-widths case -- but no longer has its
own GUI field. The rest of this section describes the etch factor model
the solver has had all along.

### Etch factor background

Subtractive PCB etching undercuts a copper trace from the sides as the
etchant works down through its thickness, so a real etched trace is not a
perfect rectangle -- it's a trapezoid. The standard case ("etchback") is
narrower at the top (the exposed, etched face) than at the bottom (where it
meets the laminate/dielectric), but over-etching or certain processes can
also leave a trace *wider* at the top (a negative etch factor below). Note
that the GUI's **Undercut x/2** field is a different thing: a per-side trim
of the trace's *bottom* width.
This is a well-known second-order effect (narrowing the top reduces trace
area and hence slightly raises Z0 and R; widening it does the opposite)
that essentially every serious PCB field-solver/impedance tool offers as an
option, parametrized by a signed **etch factor** `EF`:

```
EF = t / b        (t = trace thickness, b = lateral undercut PER SIDE)
w_top = w_bottom - 2*t/EF
```

A large positive `EF` (steep, close to vertical sidewalls) means `w_top`
close to `w_bottom` (nearly rectangular); a small positive `EF` means more
undercut-from-etchback and a more pronounced narrower-top trapezoid. `EF`
around 1.5-4 is typical for standard PCB fabrication. A **negative** `EF`
reverses the taper direction, producing a *wider* top instead (modeling
etch undercutting rather than etchback) -- the same formula applies
unchanged, just with `EF < 0`. `EF = 0` (the default for every preset)
disables the trapezoid shape entirely, reproducing the original
ideal-rectangle behavior bit-for-bit.

As an alternative to `etch_factor`, every trapezoid-capable preset also
accepts a direct **top width override**, `w_top`: set it to any value > 0
(smaller or larger than the base width `w`) and it is used verbatim as the
built top width, taking precedence over `etch_factor` entirely (so the two
controls never need to be reconciled -- whichever one is actually set
wins, with `w_top` winning if both are). This is the more convenient route
when the top and bottom copper widths are already known (e.g. from a cross-
section micrograph or a fab's stated etch allowance) rather than an
abstract etch factor.

This solver offers both controls on every preset with an etched signal
trace (Microstrip, Coupled Microstrip, CPW, Coupled CPW, Stripline, Coupled
Stripline) -- not Coaxial or Parallel Wires, whose conductors are round and
not etched. `w` keeps its original meaning as the trace's **base** (bottom)
width/footprint; the resolved top width is computed by
`geometries.resolve_trapezoid_top_width()` (which implements the
`w_top`-overrides-`etch_factor` precedence above, calling
`geometries.trapezoid_top_width()` for the `etch_factor` path). On
CPW/Coupled CPW the coplanar **ground fingers are etched too**: they are on
the same copper layer and go through the same etch, so both edges of each
finger get the same lateral etch per edge as the signal trace --
`t/EF` from the etch factor, or `(w - w_top)/2` when the signal's top width
is given directly (`geometries.etched_ground_finger_top_width()`). Each
finger keeps its base width `g_w` and the base gap `s` is unchanged, so the
gap between the trace and finger tops becomes `s + (w - w_top)`: wider for
etchback, narrower for undercut. Each finger's base and top widths appear
in the results report next to the signal's. (Previously only the signal
trace was tapered and the fingers kept vertical edges.) For
the fully-embedded Stripline/Coupled Stripline traces, which have no
exposed "top" face in any physical sense (they're buried mid-dielectric),
the bottom/top convention is applied as a simplification that still
captures the dominant effect (a smaller or larger cross-sectional
area/width than an ideal rectangle) of the real, more complex etch geometry
of an inner layer.

A wider-than-base top is only ever a concern for a coupled preset (two
signal traces sharing a copper layer) or CPW (a signal trace next to its
ground fingers, which on CPW are undercut toward it by the same amount):
if the resolved top widths would make a trace's top edge touch or overlap
its same-layer neighbor's, `geometries.py` raises a clear `ValueError` (via
`check_trapezoid_top_clearance()`) rather than building self-intersecting,
invalid geometry. A narrower top can never trigger this -- it only ever
pulls the edges further apart -- and it never applies to
Microstrip/Stripline (a single trace with no same-layer neighbor). In the
etchback direction the only CPW failure mode is an etch so deep that it
removes the whole top of a narrow ground finger, which also raises a clear
`ValueError`.

Internally, `geometries.add_trapezoid_conductor()` builds the same 4-edge
conductor boundary as the existing `add_rect_conductor()`, just with sloped
instead of vertical left/right edges (the slope works equally well in
either direction, narrower-top or wider-top) -- the BEM assembly, R/L/G/C
extraction, conductor-loss (R) model, S-parameters, and
plotting all work unchanged, since none of them assume the conductor
cross-section is rectangular. The computed top/bottom widths are reported
in the results (both the GUI panel and the saved report) whenever a solved
conductor's cross-section is actually trapezoidal.
`validate.py::test_trapezoid_cross_section` checks the built polygon's
dimensions and area against the closed-form trapezoid formulas, that
`etch_factor=0` reproduces the original rectangular solve exactly, that a
very large `etch_factor` converges to the rectangular limit, that the
physical direction of the (narrower-top) effect (less C, more Z0, more R
than the rectangle) is correct for every applicable preset, and that an
over-aggressive `etch_factor` (one that would etch away the entire trace)
raises a clear error rather than building bad geometry.
`validate.py::test_trapezoid_reverse_and_direct_override` extends this to
the reverse (negative `EF`, wider-top) direction -- checking both the
analytic top width and the opposite physical direction (more C, less Z0,
less R than the rectangle) -- to the direct `w_top` override in both
directions (and that it wins over a simultaneously-set `etch_factor`), and
to the new overlap `ValueError` for every coupled/CPW preset.

## Soldermask / conformal coating

A real PCB's exposed top-layer copper is normally covered by a thin
dielectric layer -- soldermask (a.k.a. solder resist) on a bare board, or a
conformal coating after assembly. Because the coating is applied over the
copper, it is generally not one flat sheet: it has one thickness over the
bare laminate and another over the top of each trace. This solver uses the
same parametrization as Polar Instruments' SI8000 "coated" structures:

| Field | Polar name | Meaning |
| --- | --- | --- |
| `mask_c1` | C1 | Coating thickness above the substrate (away from conductors) |
| `mask_c2` | C2 | Coating thickness above the top of each trace / ground finger |
| `mask_er` | CEr | Coating relative permittivity (default 3.3) |
| `mask_tand` | -- | Coating loss tangent (default 0.020) |

Offered on the presets with exposed top-layer copper: **Microstrip, Coupled
Microstrip, CPW and Coupled CPW** (on the CPW presets the coplanar ground
fingers are coated too). Not offered on Stripline/Coupled Stripline (no
exposed top surface) or Coaxial/Parallel Wires (round conductors).

**C2 > 0 -- conformal coating.** The coating follows each conductor's
contour: its outer surface over a conductor is the conductor's
trapezoid/rectangle pushed outward by C2 (top raised by C2, each sidewall
moved out by C2 along its own normal, corners mitered), continued down
until it meets the flat C1-thick layer over the bare substrate -- exactly
the picture in Polar's "Coated Microstrip" diagram. The sidewall coating
thickness is therefore taken equal to C2. Consequences of that geometry:

* Neighboring conductors closer than about 2*C2 (a tight coupled pair, a
  narrow CPW gap) get their coating bumps merged: the coating fills the
  gap up to the bump-top level.
* C1 = 0 is allowed: the coating then exists only as the bumps around the
  conductors, with bare substrate between them.
* If C1 >= T + C2 the bumps disappear under the flat layer: the coating
  is planarized at thickness C1, so the actual coating above the trace is
  C1 - T (larger than C2). The results report says so.
* An undercut (wider-top) trace's overhang is filled with coating beneath
  it (the bump's outer side drops vertically from the offset top corner).

**C2 = 0 -- flat slab.** A single flat layer C1 thick. If C1 is less than
the trace thickness the trace pokes through it (sides coated up to C1, top
bare); if C1 >= T it is buried with C1 - T over it. (This was the only
model in the previous version, with its single thickness measured from the
substrate surface -- which is why a typical mask thickness came out as a
very thin layer over the trace. Use C2 to set the over-trace thickness
directly.)

**C1 = C2 = 0** (the default) is no coating, exactly as before.

The results report (GUI panel and saved file) states which model was used
and, for each signal conductor, whether it is fully coated and the actual
coating thickness above its top.

**Accuracy.** Polar's own example on the SI8000 "Coated Microstrip 1B"
screen (H1 = 8.5, Er1 = 4.2, W1 = 6.4573, W2 = 5.4573, T1 = 1.2, C1 = C2 =
0.5 mil, CEr = 4.2, Zo = 75.00 ohm) gives 75.32 ohm at this solver's default
mesh and converges to about 75.2 ohm (0.25% above Polar) with mesh
refinement. Thin coatings are handled reliably because (a) the element
integrals are now exact for near-singular geometry (the fixed-order
quadrature used previously lost ~30% accuracy when a thin layer's two faces
were within 0.1% of an element length -- the real cause of the "thin
sliver" instability the previous version worked around by snapping a
nearly-flush mask flat), and (b) the substrate surface and the coating's
surfaces are meshed with elements graded from the fine conductor-edge size
next to the conductors out to the coarse size near the truncation edges,
instead of uniformly coarse. The graded substrate-surface mesh is also used
for the uncoated presets, which now converge noticeably faster with mesh
density; as a result default-mesh uncoated Microstrip/CPW results shift by
a few tenths of a percent toward the converged values. A coating much
thinner than an element (e.g. C2 = 0.001 * T) still converges -- the
conformal C2 -> 0 limit approaches the flat-slab result -- but needs a
finer mesh to resolve to better than ~0.5%.

`validate.py::test_soldermask` checks the Polar example (within 1%),
that C1 = C2 = 0 reproduces the uncoated build bit-for-bit, that a
conformal coat raises C (and mutual |C12|), lowers Z0 and gives G > 0, that
C rises monotonically with C1 and with C2, that a planarized conformal
coat matches a flat slab of the same thickness, that conformal C2 -> 0
approaches the flat slab, that coupled presets stay exactly symmetric, and
that the coating region carries the requested CEr/loss tangent.
`smoke_test_gui.py::_check_soldermask` exercises the GUI fields (both
models), the report text, agreement with direct `geometries.py` calls, and
that the fields are only offered on the right presets.

## Two-layer stripline

A real PCB inner-layer stripline usually sits between two different
dielectrics: the trace is etched on one laminate (a core) and the layer on
the other side is a different material (usually prepreg, often with a
different Er and loss tangent). The Stripline and Coupled Stripline presets
model this as two stacked layers between the ground planes:

```
 y = b   ============== top ground ==============
            upper dielectric: Er2, tan_delta2   (thickness b - H1)
 y = H1  - - - - - [trace] - - - interface - - -
            lower dielectric: Er, tan_delta     (thickness H1)
 y = 0   ============== bottom ground ===========
```

| Field | Meaning |
| --- | --- |
| `b` | Ground-to-ground spacing (unchanged) |
| `h1` | Lower dielectric thickness H1, i.e. the height of the dielectric interface above the bottom ground. 0 (default) = trace centered as before |
| `er2`, `tand2` | Upper dielectric. Er2 = 0 (default) = the same dielectric throughout (the main "Dielectric material" panel, which otherwise describes the lower layer) |
| `trace_in_lower` (GUI) / `trace_in` (API) | Which layer the trace is embedded in. Default: the **upper** layer, with the trace sitting on the interface (etched on the lower core, prepreg pressed over it -- its bottom face touches the lower dielectric, its sides and top the upper). Ticked / `'lower'`: the trace hangs from the interface, embedded in the lower layer (its top face touches the upper dielectric). |

`h1` also works with a single dielectric, giving an offset (asymmetric)
stripline. Invalid stack-ups (trace outside the ground spacing, Er2 < 1)
raise a clear error. The results report lists the stack-up (layer
thicknesses, Er, loss tangent, and where the trace sits). The dielectric
interface is meshed finely next to the trace edges -- where the trace
corners meet the interface the field is strongly concentrated -- grading
to coarse toward the truncation edges, as for the microstrip-family
substrate surface. L is still taken from the all-vacuum solve, so only C,
G and eps_eff change with the dielectrics, as expected for a quasi-TEM
line.

`validate.py::test_stripline_two_layer` checks the exact wide-strip limit
(for a wide strip the edge fields are width-independent, so
dC/dw = eps0*(Er/h_below + Er2/h_above) exactly -- matched to ~0.001% for
both trace positions), that the upside-down mirror image of a stack-up
(swapping the layers and the trace_in option) gives identical C and G to
machine precision, that C, eps_eff and G/(omega*C) fall between the two
dielectrics' values, that an interface between identical dielectrics is
transparent, and that Er2 = 0 or Er2 = Er reproduce the homogeneous result
exactly. `smoke_test_gui.py::_check_stripline_stack` exercises the GUI
fields, the report and agreement with direct `geometries.py` calls.

## Broadside-coupled stripline

**Broadside Coupled Stripline** (Polar SI8000's "Broadside-Coupled
Stripline 2S"): the two lines of a differential pair are stacked
vertically rather than side by side -- one etched on each face of a core,
with prepreg pressed over both, between two ground planes:

        y = B         ============ top ground ============
                          prepreg Er2, H2
        y = H2 + H1   - - - - [ trace 1 ] - - - -   core top face
                          core Er1, H1
        y = H2        - - - - - - [ trace 2 ] - -   core bottom face
                          prepreg Er2, H2
        y = 0         =========== bottom ground ==========

B = H1 + 2 H2. Each trace's base -- its wide face, the one that was
against the copper foil -- lies on the core, and the trace stands out into
the prepreg: trace 1 upward, trace 2 downward. So **W1** (*Trace width, at
core*) is the width against the core and **W2** (*Trace width, outer
face*) the etched face away from it, for both traces; etchback / undercut
/ etch factor apply to each trace's outer face / core face accordingly.

| Field | Symbol | Meaning |
|---|---|---|
| Lateral offset | O1 | trace 2's position relative to trace 1, center to center (trace 1 at x = -O1/2, trace 2 at +O1/2). 0 (default) = exactly on top of each other; a non-zero value models layer-to-layer misregistration |
| Core thickness | H1 | between the two traces' base faces |
| Prepreg thickness | H2 | each side, from the core surface to the ground; must exceed T1 |
| Trace thickness | T1 | |
| Prepreg Er2, loss tangent | Er2 | 0 (default) = same as the core, i.e. one homogeneous dielectric |

The main **Dielectric material** panel is the core (Er1). The defaults
(W 0.1 mm, H1 0.3 mm, H2 0.2 mm, T1 0.035 mm, Er 4.4) give Z_diff = 101 ohm.
With both prepreg layers equal the structure is symmetric under a 180
degree rotation (for any offset), and it is built that way -- mesh
included -- so the two lines' self terms agree to rounding and the
even/odd-mode quantities (Z_diff, Z_common, ...) are always available.

The dimension annotations show W2 (trace 1's outer face), W1 (its base),
O1 (when not 0), the H2 / H1 / H2 stack on the left, T1 and the Er labels.
The parameter sweep can sweep O1 from 0 (e.g. to see how much a given
misregistration changes Z_diff). In the Monte Carlo, a parameter at 0 can't
be toleranced in percent, so O1 = 0 is shown as fixed: to study
misregistration, set a nominal offset or sweep it.

Checks (`validate.py::test_broadside_stripline`): the two traces' self
terms agree to 1e-15 with offset, two dielectrics and etchback; for very
wide traces the mutual capacitance matches eps0 Er1 W / H1 to 0.02% (the
core's permittivity) and the capacitance to ground eps0 Er2 W / (H2 - T1)
to +2.4% (the prepreg's, plus edge fringing); the coupling falls steadily
with the offset; at 1 and 6 mm offset each trace matches the
independently built offset stripline to 0.015%; mesh density 24 vs 48
agree to 0.1%.

## Insulated parallel wires

**Parallel Wires** can model insulated (jacketed) wires -- twin-lead,
ribbon-less twisted-pair approximations, enamelled or PTFE-insulated hookup
wire. Each wire gets a concentric dielectric jacket:

| Field | Symbol | Meaning |
|---|---|---|
| Wire radius | R1 | conductor radius (not diameter) |
| Center-to-center spacing | D1 | between the wire centers |
| Insulation thickness | Ti | jacket thickness, so the jacket's outer radius is R1 + Ti; 0 (default) = bare wires |
| Insulation Er2, loss tangent | Er2 | the jacket material (default 2.1 / 0.0004, PTFE) |

The main **Dielectric material** panel (Er1) is now the medium *around* the
wires (air by default). The jackets must not touch: D1 > 2 (R1 + Ti). Each
jacket is its own dielectric region, so the solver gets the field exactly
-- partly in the jackets, partly outside -- and the results (Z_diff,
eps_eff, the dielectric loss G) include the jackets: e.g. 1 mm wires 6 mm
apart in air: bare 297.2 ohm; with 0.3 mm PTFE jackets 281.8 ohm, eps_eff
1.113. Annotations add Ti (on the right-hand wire) and Er2 (on the left
jacket); the sweep and Monte Carlo can vary Ti, Er2 and the jacket loss
tangent (the jacket material rows are shown as *not in model* while Ti =
0).

Checks (`validate.py::test_insulated_wires`): a jacket with Er2 = Er1 gives
the bare-wire result (to 0.001% even as a separate region); far apart
(D = 100 mm), where each wire is a coaxial jacket in series with the
outside medium, C = pi eps0 / (ln(b/a)/Er2 + ln(D/b)/Er1) with b = R1 + Ti,
the BEM agrees within 0.014% for jackets 0.02-0.5 mm thick and Er2 2.1-4,
and G/(wC) matches the jacket's share of its tan(delta) within 0.04%;
eps_eff rises steadily with Ti; the result converges with mesh density even
with the jackets 0.2 mm apart. A thin jacket automatically gets a finer
mesh (elements no longer than ~1.5 x its thickness).

## Twin-lead

**Twin-Lead** is flat twin-lead (ribbon) line: the insulated wire pair of
*Parallel Wires* plus a flat dielectric **web** joining the two jackets,
which holds the wires at a constant spacing. It uses the same geometry
builder as Parallel Wires (the web is an optional third dielectric there),
as its own preset so it can have the web fields and realistic defaults.

| Field | Symbol | Meaning |
|---|---|---|
| Wire radius | R1 | conductor radius (not diameter) |
| Center-to-center spacing | D1 | |
| Insulation thickness, Er2, loss tangent | Ti, Er2 | the jacket around each wire (Ti = 0: bare wires, the web then fused straight to them) |
| Web thickness | Tw | the web's thickness, centered on the line through the wire centers; 0 = no web |
| Foam layer thickness | Tf | a foam core inside the jacket: foam from the wire out to R1 + Tf, the solid jacket material (the skin) from there to R1 + Ti. 0 (default) = solid jacket; Tf = Ti = all foam |
| Foam Er4, loss tangent | Er4 | the foam (default 1.5 / 0.0001, foamed polyethylene) |
| Web Er3, loss tangent | Er3 | the web material -- independent of the jackets' Er2 |

The web is a flat slab |y| <= Tw/2 running from one jacket to the other and
fused to them, so its **width follows D1** automatically (its ends are the
arcs where it meets the jackets). It must be thinner than the jacket's
outer diameter (the wire's, if bare). The main **Dielectric material**
panel (Er1) is the medium around the line (air by default). Each part --
the two jackets, the web, the medium -- is its own dielectric region, with
the jacket's surface split into the stretch fused to the web and the
stretch in the open, so the field and the loss G are solved exactly.

Defaults (polyethylene, Er 2.26 / tan(delta) 0.0002 for jackets and web):
0.8 mm wire (R1 0.4 mm, about AWG 20), D1 6.6 mm, Ti 0.4 mm, Tw 0.6 mm ->
Z_diff = 299 ohm, eps_eff = 1.26 (velocity factor 0.89). Thicker web ->
lower impedance (306.8 / 299.2 / 288.9 ohm for Tw = 0.2 / 0.6 / 1.2 mm).
Annotations show R1, D1, Ti, Tw (on the web) and Er1 / Er2 / Er3; the sweep
and Monte Carlo can vary every field (the web material rows are *not in
model* while Tw = 0).

**Foam core.** Low-loss twin-lead often has foamed polyethylene around
the conductors under a solid skin. *Foam layer thickness* Tf puts a foam
layer (Er4, its own loss tangent) inside the jacket: the jacket's outer size
-- and so where the web is fused on -- stays R1 + Ti, so the skin is
Ti - Tf thick. Each foam core is its own region, with the skin's inner
surface as its interface. With the defaults plus a 0.25 mm foam core
(Er4 1.5): Z_diff 306.7 ohm, eps_eff 1.198, and less dielectric loss.
Annotations add Tf and Er4; the foam rows of the Monte Carlo are *not in
model* while Tf = 0.

Checks (`validate.py::test_twin_lead_foam`): Tf = 0 changes nothing and
Tf = Ti equals a jacket made of the foam (exactly); far apart, each wire is
three dielectrics in series, C = pi eps0 / (ln(rf/a)/Er4 + ln(b/rf)/Er2 +
ln(D/b)/Er1), matched within 0.015%; and in the full twin-lead (web or
not), dC/dEr4 from the BEM = eps0 * (integral of |E|^2 over the foam) --
energy perturbation theory, central difference -- within 0.06%.

Checks (`validate.py::test_twin_lead`): Tw = 0 gives exactly the insulated
pair; the web's width grows one-for-one with D1; and -- an independent
check of the web's modelling -- raising the web's Er by 0.05 raises C by
eps0 * 0.05 * (integral of |E|^2 over the web area), with E the field of
the line without the web (first-order energy perturbation theory), within
0.4% for a jacketed pair, bare wires with a web, and a thick web at close
spacing; mesh density 80 vs 240 agree to 0.03%.

## Equipotentials, E-field vectors, H-field lines and colour map

Below the cross-section drawing, **Equipotentials**, **E-field vectors**
and **H-field lines** checkboxes overlay the fields on the drawing (any
combination), the **Colour map** list fills the background with the
potential or the field strength (below), and **Excitation** picks the
conductor voltages:

* single-line presets: signal at 1 V, grounds at 0 V;
* coupled presets: odd mode (+1 V / -1 V, i.e. differential), even mode
  (+1 V / +1 V, common), or either line alone at 1 V;
* Parallel Wires (no ground): +0.5 V / -0.5 V.

**Lines** (the setting next to the checkboxes, 1 to 40, default 9) is the
number of equipotentials -- and of H-field lines -- drawn around each
driven conductor, evenly spaced between the conductor and the 0 reference
(the ground, or the mid-plane of the floating wire pair): N lines at
k/(N+1) of the way, k = 1..N, so the default 9 gives 10% steps. Every
excitation gets the same count: a single line or the even mode shows N
lines, the odd mode N around each trace (plus the 0 V / 0% mid-plane line,
below). Equipotentials are labelled in volts; with more than 10 lines only
every 2nd, 3rd ... line is labelled, to keep the plot readable. E-field arrows
show the field direction on a regular grid, coloured by |E| on a log scale
(yellow strongest); arrows weaker than 0.1% of the strongest in view are
hidden (e.g. the tiny leakage field behind a finite ground plane). While
the arrows are shown, a colour key in the top-right corner of the plot
maps colour to |E| in V/m (log scale, ticks such as 50, 100, 200, 500, 1k;
thinned to 1-3 or decades when the range is wide). The key's scale spans
the arrows in the current view, so it re-scales when you zoom or change
the excitation. Because the excitation is 1 V, the values read directly
as V/m per volt applied. The key sits inside the plot, so switching the
arrows on or off does not resize the plot or change the view. The status
line gives the peak |E| in view.

The overlay comes from one electrostatic BEM solve with the true
permittivities (separate from Solve; about 0.1-0.2 s), and is updated
whenever the drawing is -- as you edit, after Solve, and when you zoom or
pan (only the plotting grids are re-evaluated then, so zooming in on, say,
a trace edge shows the field there in full detail). Inside each dielectric
region the potential is reconstructed from the boundary solution with the
same closed-form element integrals the solver uses (the BEM
representation formula), and E is its gradient; inside conductors the
potential is the conductor's voltage and E = 0. The reconstruction matches
the coax's exact field to ~0.03%, a wide two-layer stripline's uniform
field to 1e-7, and converges with mesh density (0.35% for |E| between mesh
densities 40 and 160 on a microstrip). Within about one boundary-element
length of a dielectric interface, particularly near a conductor edge, the
constant-element discretization makes the field locally approximate (a
few percent), so an arrow sitting right on an interface may be slightly
off.

### Colour map

**Colour map** fills the drawing with a colour-coded field, under the
contours, arrows and conductors (any of which can be shown on top):

* **Potential (V)** -- the electric potential, viridis from 0 V to the
  highest conductor voltage; for a +/- drive (odd mode, wire pair) a
  diverging red/blue scale symmetric about 0 V (white).
* **|E| (V/m)** -- the field strength on a log scale. The top of the scale
  is the 99.5th percentile of |E| in view, so the field peaks at conductor
  edges (much stronger, over a tiny area) don't squeeze everything else
  into the dark colours; they show in the top colour. The bottom of the
  scale is 0.1% of the top; weaker field shows in the bottom colour (e.g.
  the substrate under coupled-CPWG ground strips in odd mode, where both
  sides are at 0 V). Only the shadow behind a ground plane -- the open
  medium past a ground conductor's far side, within its width, with every
  signal conductor on the near side -- is left uncoloured, as the E arrows
  hide it too.

A colour key appears in the plot's top-right corner (moved to the bottom
right when the E-field arrows' key is there too), and the dielectric
boundaries are redrawn on top of the map as dashed lines. The map is
computed for the current view (180 points across, about 0.5 s) and redone
when you zoom or pan, from the same field solve as the other overlays.

|E| is the gradient of the potential on the map's grid. Within about one
boundary element of a dielectric interface, the field reconstructed with
constant elements has a small local spike at every element junction (see
the accuracy note above); a dense map would show those as a row of dots
along the interface. So within that thin band the map averages log|E| over
one element length *along* the interface, which removes the dots while
keeping the real jump of the field *across* the interface sharp.

Checks (`smoke_test_gui.py::_check_colour_map`): the potential map equals
the solver's potential; the |E| map equals the solver's |E| away from
interfaces within 3%, and the coax's exact field 1/(r ln(b/a)) within
0.1%.

### H-field lines

H-field lines are drawn as solid green contours (a small legend in the
top-left corner names the line types while they are shown), each labelled
with a flux fraction. They are the
magnetic field lines of the quasi-TEM mode: H is tangent to them, the
magnetic flux per unit length between any two neighbouring lines is the
same, so closely spaced lines mean a strong H field. Like the
equipotentials there are **Lines** of them per conductor, at equal flux
steps (9 by default = 10% steps, so the line nearest the trace has the
innermost tenth of the flux on its inside; 19 lines = 5% steps; 5 lines =
16.7% steps). Inside the conductors H = 0
(skin-effect limit, as used for L).

**Labels.** A line labelled *90%* has 90% of the conductor-to-ground
magnetic flux (per unit length) passing between it and ground, and the
other 10% between it and the conductor; the labels run 10% (far out) to
90% (hugging the trace). In odd mode each trace's loops are labelled as a
share of that trace's own flux (20% ... 80%, no sign); for Parallel Wires
the reference is the mid-plane between the wires.

**The 0% / 0 V line (odd mode, wire pair).** When the conductors are
driven + and -, the 0 level is a real field line: the symmetry plane
between the two conductors, separating the two families of lines (for H:
the field crosses between the traces straight down to the ground there,
then runs along the ground surface). It is drawn in addition to the N
lines per conductor, for the H lines (labelled *0%*) and for the
equipotentials (*0 V*), each labelled once, on the mid-plane. Unlike the
other levels it can't simply be contoured everywhere: behind a ground
plane the potential is ~0 too, and a contour there would only trace
numerical noise. So it is drawn only where the field is at least 0.1% of
the strongest in view (the same cut-off as for the E arrows), which keeps
the mid-plane and drops the noise.

(Before 1.3.1, *Lines* split the whole span from the lowest to the highest
conductor voltage, so the odd mode, spanning -1 V to +1 V, got half as
many lines per trace as the even mode, and N and N+1 gave the same
picture in odd mode.) The lines are not
labelled in A/m on purpose: an H line is a line of constant flux (constant
A_z), not of constant |H| -- |H| changes along it, strongest where it
passes close to a trace edge -- so no single A/m value belongs to a line.

How they are computed: the substrate and other dielectrics are
non-magnetic, so H does not see them. In the skin-effect limit each
conductor surface is a line of constant magnetic vector potential A_z,
which therefore satisfies the same Laplace problem as the electrostatic
potential of the *air-filled* line (the C0 problem the solver already uses
for L = mu0 eps0 C0^-1): A_z = phi0 / c0. The H lines are the contours of
phi0, from a second BEM solve with every region at eps_r = 1 (about as
fast as the first; cached the same way, so zooming does not re-solve).
That is why, in a microstrip, the equipotentials bend at the substrate
surface while the H lines cross it smoothly, and in a homogeneous line
(coax, homogeneous stripline) the two sets coincide.

The currents behind the H lines are those the selected voltages drive in
the air-filled line (I = c0 C0 V). For the odd and even modes of a
symmetric pair, and for any single-signal line, that is exactly the
quasi-TEM mode's current pattern. For "one line at 1 V, the other at 0 V"
on a coupled pair with a dielectric, that voltage pattern is not a single
mode, so the H lines show its air-filled current pattern -- a
superposition of the even- and odd-mode H fields close to, but not exactly
the same as, the mix the dielectric line would carry.

Checks (`validate.py::test_hfield_lines`): the air-filled solve of an
er=4.4 microstrip equals the solve of the same microstrip with er=1
exactly; Ampere's law around the trace (loop integral of H) gives
c0 C0 V to 0.1%; and the flux between trace and ground divided by that
current gives the solver's L to 0.1%.

`validate.py::test_field_solution`, `validate.py::test_hfield_lines` and
`smoke_test_gui.py::_check_field_overlay` cover the accuracy checks above
and the GUI behaviour (artists on every preset, excitation lists, zoom
refresh without re-solving, H lines use only the air-filled solve).

## Dimension annotations

Tick **Dimension annotations** (the row under the field options) to draw
Polar SI8000-style dimension arrows on the cross-section, for report
images; tick **with values** as well to label them `W1 = 0.3 mm` instead of
just `W1`. Save the picture with the toolbar's disk icon (PNG, SVG, PDF
...). The conductor names (signal, ground ...) are hidden while the
annotations are on, so the picture is clean.

The symbols are the ones shown at the end of the dimension-field labels
(and on the material panel for Er1), so the drawing and the inputs read
the same way:

| Symbol | Meaning | Presets |
|---|---|---|
| W1 / W2 | trace (signal) width at the bottom / top | all PCB presets (dimensioned on the right-hand trace) |
| T1 | trace / metal thickness | all PCB presets |
| H1 | substrate height; on striplines the lower dielectric thickness (bottom ground to the interface, or to the trace when the dielectric is uniform), shown on striplines only when H1 > 0 or Er2 is set | microstrip, CPW, stripline |
| B | ground-to-ground spacing | stripline |
| S1 | gap between the two signal traces (bottom edges) | coupled presets |
| D1 | signal-to-ground gap (bottom edges) | CPW / CPWG; wire center spacing on Parallel Wires |
| G1 | ground finger width (bottom) | CPW / CPWG |
| C1 / C2 | coating thickness over the substrate / over the trace (C2 only for a conformal coating) | coated microstrip / CPW |
| R1 / R2 | inner conductor radius / shield inner radius (wire radius on Parallel Wires) | coax, parallel wires |
| Ti | insulation (jacket) thickness, when not 0 | parallel wires, twin-lead |
| Tf | foam core thickness (inside the jacket), when not 0 | twin-lead |
| Tw | web thickness | twin-lead |
| H2, O1 | prepreg thickness, lateral offset of the traces | broadside-coupled stripline |
| Er1 / Er2 / Er3 / Er4 / CEr | substrate (lower layer, core; the medium around parallel wires / twin-lead) / upper stripline layer, prepreg, wire insulation / twin-lead web / twin-lead foam core / coating permittivity | as applicable |

The dimensions are measured on the model as built, so with **with
values** they are what was actually solved: for example 0.3 mm widths
with 0.03 mm etchback show `W2 = 0.24 mm`, and a stripline with two
dielectrics but H1 = 0 shows the interface height the solver used.

Layout: horizontal dimensions go in rows above and below the structure
(W2 / S1 / D1 above, W1 / G1 below, as in Polar's pictures); vertical ones
in columns beside it (H1, C1, B on the left, T1 on the right); short spans
get arrows pointing in from outside. Offsets are in points, not
millimetres, so the drawing looks the same at any zoom, and it is redone
whenever you zoom, pan or resize. A dimension whose label would collide
with another moves out a row or column, and a material label that would
collide is lifted clear with a short leader line. The default (auto-fit)
view of the CPW presets is wide, so the annotations there are compact;
zoom in on the traces with the toolbar for a report picture.

## Parameter sweep

**Parameter sweep...** (below Solve; no prior Solve needed) opens a window
that varies one input over a range, re-solves the cross-section at every
point, and plots any derived quantity against it -- the same idea as the
sweep tab of the online solver at hforsten.com/field_solver.html.

* **Parameter:** any numeric field of the current preset (for presets with
  a PCB trace there is also *Trace width, top & bottom*, which moves both
  together so the trace stays rectangular -- or keeps its etchback /
  undercut), plus the main dielectric's Er and loss tangent, the
  conductivity, the surface-roughness parameters of the roughness model
  chosen in the main window (*Roughness Rq* for Hammerstad / Groisse;
  *nodule radius r* and *surface ratio SR* for Huray; none when roughness
  is None), and frequency. Mesh density can be swept too, as a quick
  convergence check. Lengths are in the main window's length unit;
  roughness sizes in um. Changing the main window's preset, length unit
  or roughness model refreshes the list at the next Run.
* **Min / Max / Points / Log spacing:** the range (defaults to half to
  double the current value; conductivity and frequency default to log
  spacing). **Frequency** is the fixed frequency for non-frequency sweeps.
* **Output** -- single lines (Microstrip, CPW, Stripline, Coaxial): Re(Z0), Im(Z0) (the lossy characteristic impedance
  sqrt((R+jwL)/(G+jwC))), lossless Z0 = sqrt(L/C), effective permittivity,
  total loss in dB/m (from Re(gamma)), conductor and dielectric loss
  (low-loss approximations R/(2 Z0) and G Z0/2), propagation delay, and
  R, L, C, G. Coupled pairs: differential and common-mode impedance (real
  and imaginary parts), odd/even-mode lossless Z0, effective permittivity
  and loss, single-ended Z0 of one line, and the self/mutual R, L, C, G
  entries. Parallel Wires and Twin-Lead (floating pairs, no ground) are solved as ONE
  differential line, so it gets the single-line outputs, labelled as pair
  quantities: *Re(Z_diff), pair impedance* (= the pair's Z0, the twin-lead
  impedance (eta0/pi) acosh(D/d) in air), loop R and L, wire-to-wire C and
  G. Note that its dimension field is the wire **radius** R1, not the
  diameter: R1 = 1 mm is a 2 mm wire.

All outputs are stored for every point, so changing Output re-plots
instantly without re-solving, and **Export CSV...** writes the whole table
(every output, with units, plus the swept parameter and the fixed inputs).
Each point is a full geometry build and BEM solve with all other inputs
taken from the main window when **Run sweep** is pressed (about 0.2-0.3 s
per point at default mesh); a frequency sweep needs only one solve, since L
and C don't change with frequency. The window stays responsive while a
sweep runs, and **Stop** ends it early, keeping the points done so far. A
point whose geometry is impossible (e.g. a trace narrower than twice the
etchback) is skipped, reported with the reason, and marked in the CSV. If
the main window's preset or length unit is changed while the sweep window
is open, the parameter list refreshes on the next Run.

### Target search ("solve for")

The sweep window can also find the value of the selected **Parameter**
that makes the selected **Output** equal a target -- e.g. the trace width
for Re(Z0) = 50 ohm, the gap for a 100 ohm differential impedance, or the
substrate height for a given lossless Z0. Enter the **Target** (in the
output's unit, shown next to the field; it defaults to 50 ohm, or 100 ohm
for coupled presets) and press **Find parameter value**; the search covers
the Min..Max range.

* **Bracketing:** both ends of the range are solved first; if the output
  doesn't cross the target between them, up to 8 interior points are
  tried (this also handles outputs that aren't monotonic and range ends
  that are impossible geometries). If the target is never crossed, you're
  told the span of output values actually reached, so you can widen the
  range.
* **Refinement:** Brent's method (the standard robust 1-D root finder:
  inverse-quadratic / secant steps with bisection as a fallback, so the
  answer always stays bracketed), in log(x) when Log spacing is ticked. It
  stops when the output is within 0.001% of the target -- typically 6-8
  solves, a couple of seconds. If the output crosses the target more than
  once in the range, the first crossing is used and the status line says
  so (narrow Min/Max to pick another).
* **Result:** shown in the status line and on the plot (search solves as
  red crosses, target as a dashed line, result as a star, together with
  any sweep you ran). **Apply to main window** copies the value into the
  main window's field (both widths for *Trace width, top & bottom*), where
  the cross-section redraws and you can Solve for the full results.
  **Stop** ends a search early, keeping the closest point so far. Mesh
  density can't be a search parameter (it's a resolution setting).

Re(Z0) is the real part of the lossy characteristic impedance; the main
window's "Z0~" is the lossless sqrt(L/C). They differ slightly (about
0.01% in a typical FR-4 microstrip at 1 GHz), so pick the "Z0 lossless"
output if that's the definition you design to (as most impedance
calculators report).

`smoke_test_gui.py::_check_parameter_sweep` checks the output formulas
against closed-form line results, every point of width / gap sweeps
against independent direct solves, a frequency sweep against per-frequency
solves, the skipped-point handling and CSV, Stop, the preset-change
refresh, and closing the window mid-sweep. `_check_target_search` tests the
search algorithm on known functions (smooth, log-scaled, non-monotonic,
unreachable, infeasible regions, a stepped output) and the GUI searches --
microstrip width for 50 ohm and coupled gap for 100 ohm differential, each
confirmed by an independent solve -- plus Apply and Stop.

## Monte Carlo

**Monte Carlo...** (next to *Parameter sweep...*) runs a tolerance analysis:
every parameter you tick varies at random around its main-window value,
each trial re-solves the cross-section, and the window shows how the
chosen output is spread and which parameters that spread comes from.

**Setting up.** The table lists the parameters of the parameter sweep for
the current preset, with their present (nominal) values:

* tick *Vary* and give a **+/- %** tolerance (0 < % <= 100) for each one to
  vary; *Select all*, *Clear* and *set all to ... %* help with long lists;
* **W1 & W2** varies the top and bottom widths together (they stay equal,
  so etchback / undercut still apply) -- the usual way to tolerance a
  trace width; W1 or W2 alone varies just that face;
* parameters that are 0 (etchback, an absent coating's C1 / C2, H1 = 0
  ...) are shown as *fixed*: +/- % of zero is zero. Coating and upper-layer
  materials that aren't in the model are shown as *not in model*. The
  roughness parameters of the main window's roughness model (Rq, or the
  Huray nodule radius and surface ratio) are listed too, not ticked by
  default. The mesh
  density and the model half-width are numerical settings, not
  tolerances, so they are not offered.

Above the table: the **output to analyze** (the same list as the
parameter sweep's; switching it later re-plots without re-solving, since
every trial keeps all outputs), the **frequency**, the number of
**trials**, the **distribution** -- *Uniform within +/-%* (every value in
the range equally likely: worst-case style) or *Gaussian, +/-% = 3 sigma*
(the range covers 99.7% of the draws: typical process spread) -- and a
**seed** (blank = random; the seed used is shown when the run ends, and
entering it again repeats the run exactly). Each trial takes about
0.1-0.2 s (a full BEM solve), so 200 trials take well under a minute;
**Stop** keeps the trials done so far.

**Results.**

* **Histogram** of the output with the nominal value (dashed) and the mean,
  and a box with N, mean, sigma, min and max. Optional **spec limits**
  (lower and/or upper, in the output's unit) are drawn in red and add the
  **yield**: the percentage of trials inside them.
* **Pareto chart**: one bar per varied parameter, tallest first, giving its
  share (%) of the output's variance, with the running total as a red line
  on the right-hand axis (dotted line at 80%, the usual "vital few" cut).
  Blue bars: the output rises when that parameter rises; orange: it falls.
  Each bar is labelled with the parameter's drawing symbol and tolerance.

How the shares are computed: a least-squares fit of the output against
the drawn deviations, y = b0 + sum(b_i d_i), gives each parameter's
sensitivity b_i; with independently drawn parameters, parameter i
contributes (b_i sigma_i)^2 of the variance, sigma_i being the spread it
was drawn with (tol/sqrt(3) for uniform, tol/3 for Gaussian). Each share is
that term over the total -- all the terms plus the variance the linear fit
leaves unexplained -- so the shares (and the red running total) add up to
about 100 R^2 rather than exactly 100%: the gap is the part no single
parameter accounts for. Using the specified spreads rather than the
sample's own keeps the chart steady even with modest trial counts. The
chart title gives the fit's **R^2**: near 1
the output responds linearly over the tolerance range and the shares are
reliable; below 0.9 the status line warns that the response is nonlinear
and the shares are approximate (the histogram is exact either way).

Trials whose drawn values are impossible (a geometry the builder rejects,
or an unphysical value such as Er1 < 1 or a negative thickness -- possible
with large tolerances or in Gaussian tails) are skipped and counted in the
status line. **Export CSV...** writes the run settings, the varied
parameters, the Pareto table for the selected output, one row per trial
(the drawn parameter values and every output) and, after a blank line,
the parameter sensitivity of every output (slope, effect and share per
parameter, and the fit's R^2).

### Parameter sensitivity

**Display: Sensitivity** (or choosing a view / value in the two lists next
to it) replaces the histogram and Pareto with sensitivity bars, like the
filter designer's component sensitivity: one panel per output, one rounded
bar per varied parameter on a light track, scaled to the largest
parameter in that panel, with its value at the right (the largest in
bold). It comes from the same trials -- no extra solves -- by fitting each
output to all the parameter deviations at once, y ~ y0 + sum(b_i d_i).

* **Views** (which outputs are shown side by side): single line -- *Z0,
  eps_eff, delay*; *Loss* (total, conductor, dielectric); *R, L, C, G*.
  Coupled pair -- *Z_diff, Z_common, eps_eff* (odd and even); *Z0 odd /
  even, single*; *Loss, odd / even*; *L, C self & mutual*. Both: *Selected
  output* (the one chosen at the top).
* **Values**: *Effect (1 sigma)* -- the 1-sigma change of the output that
  the parameter causes on its own, |b_i| sigma_i, in the output's unit (the
  panel title gives the output's total sigma); *Share of variance* -- the
  same shares as the Pareto chart; *Slope per +1 %* -- the normalized
  sensitivity (dy/y)/(dx/x) in %/% (0.5 = the output rises 0.5 % for +1 %
  on the parameter), or for the imaginary parts, which can be ~0, the
  change in the output's own unit per +1 %.

Under the plot, two tabs: **Statistics** (nominal, mean, sigma, min, max
and N of every output, and the yield when spec limits are set) and
**Parameter sensitivity**: a table with a slope / share column pair per
output of the view, plus each output's nominal value, sigma, fit R^2 and
the largest contributors (* marks the largest). **Copy table** copies the
tab shown, for pasting into a report.

**A built-in check -- "sum, length slopes".** Z0, eps_eff, L, C and the
delay don't change when every dimension of the cross-section scales by the
same factor (only the losses, R and G do). So their slopes with respect to
the varied length parameters must add up to ~0 when ALL the dimensions
(widths, heights, thickness, gaps ...) are varied; the table shows that
sum. A value far from 0 with all the dimensions varied means the fit is
being disturbed by nonlinearity (use smaller tolerances or more trials);
with only some of the dimensions varied, it is simply their net effect.

Check (`smoke_test_gui.py::_check_monte_carlo`): for a microstrip with W1 &
W2, H1 and Er1 at +/-5%, the Monte Carlo Pareto shares of Re(Z0) match an
independent finite-difference sensitivity calculation (39 / 34 / 27%)
within 2 points, with the right signs, and the sensitivity slopes match the
finite-difference ones within 3%; with W1 & W2, H1 and T1 varied, the
length slopes of Z0, eps_eff, L, C and the delay sum to ~0 (|sum| < 0.01;
the solver itself is scale-invariant to a few ppm); the helpers are
checked on data with known answers.

## S-parameters

Given a physical **length** and a **frequency sweep**, a uniform RLGC line
has exact S-parameters, independent of the (approximate, quasi-static) way
R/L/G/C themselves were obtained:

```
Z(w) = R(w) + jwL        Y(w) = G(w) + jwC          (n x n for n signal conductors)
M = [[0,-Z],[-Y,0]]      ABCD = expm(-M * length)    (2n x 2n chain matrix)
```

`L` and `C` are frequency-independent in this solver's quasi-TEM model;
`R(f)` and the internal inductance `L_int(f)` (added to `L` in `Z`) follow the
same conductor-loss model as the main Solve, roughness included, and `G(f)` is
exactly proportional to frequency (constant loss tangent) -- both are
re-evaluated cheaply at every sweep point from a *single* BEM solve rather
than re-solving per frequency (`bem_core.compute_rlgc_vs_freq`). The ABCD
chain matrix is converted directly to S-parameters (not via an intermediate
Z-matrix, which is singular at every half-wavelength resonance of a
low-loss line -- a case a wide sweep will routinely hit).

For a single signal conductor (Microstrip, CPW, Stripline, Coaxial, Parallel
Wires) this is an ordinary 2-port, written as a `.s2p` Touchstone file. For a
coupled/differential preset (Coupled Microstrip, Coupled CPW, Coupled
Stripline) with *n* signal conductors, the result is a uniform 2n-port: ports
`1..n` are each conductor's near end, ports `n+1..2n` its far end, in the
same conductor order both times (a `.s4p` file for the existing *n*=2
presets) -- recorded in both the GUI's "Derived quantities" panel and the
exported file's comments. `validate_sparams.py` cross-checks the *n*=1 case
against an independent closed-form formula to machine precision, confirms
reciprocity/passivity, and checks a symmetric coupled line's mixed-mode
(common/differential) S-parameters against the closed-form even/odd-mode
result.

## Differential, common-mode and modal impedances

For the three 2-conductor coupled/differential presets (Coupled Microstrip,
Coupled CPW, Coupled Stripline), both signal conductors are geometrically
identical and mirror-symmetric about the structure's centerline, which makes
the pair's natural propagation modes exactly the familiar **even (common)**
and **odd (differential)** modes -- no approximation needed. Any matrix built
from such a symmetric cross-section has the pattern `[[a, b], [b, a]]`
(equal self terms, equal mutual terms), and such a matrix is always
diagonalized by the common `[1, 1]` / differential `[1, -1]` eigenbasis, with
eigenvalues `a + b` and `a - b`. Since R, L, G, C each individually have this
pattern, so do `Z = R + jwL` and `Y = G + jwC`, and the standard coupled-line
formulas follow directly:

```
even (common):        Z_even = Z11+Z12   Y_even = Y11+Y12   Zc_even = sqrt(Z_even/Y_even)
odd  (differential):   Z_odd  = Z11-Z12   Y_odd  = Y11-Y12   Zc_odd  = sqrt(Z_odd/Y_odd)

Differential impedance   Z_diff   = 2 * Zc_odd
Common-mode impedance    Z_common = Zc_even / 2
Lossless nominal Z0      Z0_odd  = sqrt(L_odd/C_odd),   Z0_even = sqrt(L_even/C_even)
```

implemented as `sparams.modal_quantities()`, with per-conductor Z0/eps_eff
shown alongside this breakdown after a **Solve (BEM)** (and in the saved
results file) and in the S-parameter dialog's "Derived quantities" panel at
each sweep point. `Z0_odd`/`Z0_even`/`eps_eff_odd`/`eps_eff_even` come out
frequency-independent (from L, C alone, which don't vary with frequency in
this solver's quasi-TEM model); `Zc_odd`/`Zc_even`/`Z_diff`/`Z_common` vary
across a sweep through `R(f)`/`G(f)` (skin effect / dielectric loss), exactly
like the single-conductor `Zc`. `validate_sparams.py`'s
`test_modal_quantities` cross-checks `modal_quantities()` against the
even/odd scalar formulas written out independently, and confirms an
asymmetric pair is correctly reported as not having a well-defined even/odd
decomposition (none of the current presets build an asymmetric pair, but the
check guards against future ones that might).

## Known limitations

* R and L_int are exact in the skin-effect limit and at DC; in between
  (skin depth comparable to the conductor thickness) they come from a
  smooth blend of the two (see *Conductor loss*). Roughness models are the
  usual empirical ones, applied to every conductor surface alike.
* The open-boundary presets (microstrip, coupled microstrip, CPW, stripline
  side-truncation) model a *finite* substrate/ground width; the default
  "model half-width factor" is chosen wide enough that results are stable
  to <1% if you vary it, but extremely narrow ground planes/substrates
  relative to the trace will need a larger factor (increase it and re-solve
  to check convergence).
* Finer mesh density improves accuracy but increases solve time
  (roughly with the square of the number of boundary segments, since the
  linear system is dense). A few hundred segments (the defaults) solve in
  well under a few seconds; very fine meshes (1000+ segments) can take
  tens of seconds.
* Constant boundary elements are used throughout (simple and robust, but
  not the most efficient choice near sharp conductor corners, where the
  true charge density is singular). Mesh density is deliberately biased
  finer on small/critical features (trace width, gaps) in each preset.
* S-parameters inherit the same approximations as the RLGC they're built
  from -- in particular the conductor-loss blend between DC and the skin-
  effect limit and the constant-loss-tangent dielectric model -- plus the quasi-TEM
  assumption that L and C don't change with frequency, so very high
  frequencies (where a cross-section is no longer electrically small) are
  outside this solver's model regardless of the S-parameter math being exact
  given those R/L/G/C.
* The trapezoidal (`etch_factor`/`w_top`) trace model is the same simple,
  uniform single-trapezoid shape essentially every PCB field-solver tool
  uses; it doesn't model corner rounding or the more
  complex, sometimes asymmetric real etch profile a metallurgical
  cross-section (micro-section) photo would show, and (as noted above)
  applies the same bottom/top convention to buried (stripline) traces as a
  simplification. A wider-than-base top is only checked for overlap against
  a *same-layer* neighbor (the other trace of a coupled pair, or a CPW
  ground finger); it is not checked against anything on a different layer
  (e.g. a ground plane below), so an extreme `w_top`/`etch_factor` could in
  principle still produce an unrealistic (though not geometrically
  self-intersecting) trace relative to other layers -- use physically
  reasonable values.
* The coating model is idealized: uniform C1 over the bare substrate and a
  mitered (sharp-cornered) conformal offset of C2 around each conductor,
  with the sidewall coating equal to C2. Real soldermask is often thinner
  on trace sidewalls and corners and thicker in narrow gaps; Polar's
  coupled coated structures add a separate C3 (coating between traces)
  for that, which this solver does not have. The coating spans the full
  modeled width (no mask-defined openings).

## Version history

Newest first. Minor version = new feature, patch = refinement of an
existing one.

* **1.12.0** (2026-11-28) -- Surface roughness in the parameter sweep and
  Monte Carlo: the chosen roughness model's parameters (Rq; or the Huray
  nodule radius and surface ratio) can be swept, target-searched and
  toleranced.
* **1.11.0** (2026-11-28) -- Conductor loss from the field solve: R is
  now the skin-effect surface current of the BEM vacuum solve (current
  crowding, proximity effect, ground return, full matrix with mutual
  terms; corner singularities corrected), blended with the DC resistance as
  Z_int = sqrtm(R_dc^2 + 2j R_hf^2), which also gives the internal
  inductance L_int (used in the lossy quantities and S-parameters). New
  surface-roughness option: Hammerstad-Jensen, Groisse or Huray. Validated
  against the exact coax and parallel-wire results and Wheeler's
  incremental-inductance rule.
* **1.10.2** (2026-11-27) -- Darker text for the summary at the bottom of
  the left column: the Z0 / eps_eff / vp lines in bold black (two lines per
  conductor, Z_diff and Z_common on lines of their own), the status line and
  the R note in near-black, for more contrast; the text wraps at the
  column's actual width.
* **1.10.1** (2026-11-27) -- |E| colour map: weak field is drawn in the
  bottom colour rather than left blank, which cut blocky holes into the
  substrate under CPW ground strips and a stair-stepped cut-out into CPW's
  open air; only the shadow behind a ground plane stays uncoloured.
* **1.10.0** (2026-11-27) -- Colour map under the field overlay: the
  potential (V) or |E| (V/m, log scale), with its own colour key and the
  dielectric boundaries drawn over it.
* **1.9.0** (2026-11-25) -- Twin-Lead: optional foam core inside each
  jacket (thickness Tf, Er4, loss tangent; the jacket's outer size is kept).
* **1.8.0** (2026-11-25) -- Twin-Lead preset: the insulated wire pair plus a
  dielectric web joining the jackets (thickness Tw, Er3 and loss tangent
  independent of the jackets'); the web's width follows the spacing.
* **1.7.0** (2026-11-25) -- Parallel Wires: optional insulation jacket on
  each wire (thickness Ti, Er2, loss tangent); the material panel is the
  medium around the wires. Regions of the same material are now drawn in
  the same colour (the two jackets; the two prepreg layers of a broadside
  stripline).
* **1.6.1** (2026-11-25) -- Fix: Parallel Wires in the parameter sweep,
  target search and Monte Carlo offered the coupled-pair outputs (Z_diff,
  Z_common ...), which a floating pair -- solved as one differential line --
  never produces, so sweeps plotted nothing and target searches reported
  "impossible geometry". It now gets the single-line outputs labelled as
  pair quantities (Re(Z_diff) = the pair impedance). A test now checks
  that every preset's offered outputs are actually produced.
* **1.6.0** (2026-11-25) -- Broadside Coupled Stripline preset (traces on
  the two faces of a core, prepreg Er2 on each side, lateral offset O1),
  with annotations, report section and validation. Ground-plane mesh of the
  new preset graded toward the traces; the 0 V / 0% mid-plane label is
  placed clear of the conductors.
* **1.5.0** (2026-11-23) -- Parameter sensitivity from the Monte Carlo
  trials (as in the filter designer): bar panels per output showing each
  parameter's 1-sigma effect, share of variance or slope per +1 %, several
  output views, Statistics / Parameter sensitivity tables with Copy table,
  and a sensitivity section in the CSV. Pareto shares now include the
  unexplained variance (they add up to ~R^2).
* **1.4.0** (2026-11-23) -- Monte Carlo tolerance analysis: choose the
  parameters and +/- % tolerances, uniform or Gaussian, trials and seed;
  histogram with statistics and optional spec-limit yield, Pareto chart of
  each parameter's share of the output variance, CSV export.
* **1.3.1** (2026-11-23) -- **Lines** now means N lines around each
  conductor in every excitation (default 9 = 10% steps, range 1-40); before,
  odd mode got half as many per trace and N / N+1 looked the same. The 0 V
  mid-plane equipotential is drawn for +/- drives too. The README is named
  after the version (`README_bem_tline_solver_1_3_1.md`, was `README.md`).
* **1.3.0** (2026-11-23) -- **Lines** setting (2 to 40) for the number of
  equipotentials / H-field lines; the 0% H line (symmetry plane) restored
  in odd mode.
* **1.2.2** (2026-11-23) -- The single-file build is named after the
  version (`bem_tline_solver_1_2_2.py`) instead of
  `bem_tline_solver_single_file.py`; rebuilding removes earlier builds.
* **1.2.1** (2026-11-23) -- H-field lines labelled with flux fractions
  (10% ... 90%).
* **1.2.0** (2026-11-22) -- Dimension annotations on the cross-section
  (symbols, optionally with values) for all geometries; the dimension
  fields and the material panel now show the matching symbols (W1, W2,
  T1, H1, S1, D1, G1, B, R1, R2, C1, C2, Er1, Er2, CEr).
* **1.1.0** (2026-11-22) -- H-field lines overlay.
* **1.0.1** (2026-11-22) -- Colour key for the E-field vectors.
* **1.0.0** (2026-11-22) -- GPL v3 license headers, LICENSE file, About
  box, version shown in the title, reports and exported files.

## License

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
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

Every source file starts with this notice, preceded by the file's name and
its date and version. **Help > About** in the GUI shows the same notice and
can display the full license text from the `LICENSE` file (keep `LICENSE`
next to the program when distributing it, including with the single-file
build).

**Changing the version:** edit `APP_VERSION` and `APP_DATE` near the top of
`bem_core.py`, add an entry at the top of the *Version history* above, then
run `python3 build_single_file.py`. It writes the single-file build under
the new version's name (removing the previous one), renames this README to
`README_bem_tline_solver_<version>.md`, and it rewrites the
date/version line in every source file's header to match (and builds the
single-file version with the same header). The version also appears in the
window title, the About box, saved results reports, sweep CSV files and
Touchstone files. `smoke_test_gui.py` checks that every file carries the
header with the current version, that this README carries the current
version in its file name (and is the only README), and that the newest
*Version history* entry, the version line at the top of this README and
the single-file name used in *Quick start* / *Files* match it.
