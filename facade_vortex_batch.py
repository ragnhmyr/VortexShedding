"""Batch vortex-shedding sensitivity study for facade tubes.

Requires Python 3.10+. Install: python -m pip install numpy scipy
Run:     python facade_vortex_batch.py --tube-csv facade_tubes_sample.csv --damping 0.012
Run:     python facade_vortex_batch.py --tube-csv tubes.csv --damping 0.012
Help:    python facade_vortex_batch.py --help

Export the tube table as a CSV with the sample headers and lengths in mm.
Optional reference frequencies are compared with the calculated first
frequencies. The solver uses its own consistent frequencies and mode shapes.
Support order is lower, upper. The mixed restraint defaults to lower pinned,
upper fixed based on the sample frequency match. See --mixed-order.
Both tips beyond the gratings are free. Running without --tube-csv uses
the 8.90 m demonstration tube from the project workbook.

Basis: PD 6688-1-4:2015 Annex A, Approach 1, for an isolated circular tube or
a sensitivity case based on its in-line, uncoupled row provisions. The model
uses a uniform representative mean wind speed for the correlation regions.
Use site wind data for the characteristic speed and cycle distribution.
The default 11.2 m/s, damping variations and row applicability are
assumptions for comparison. The program never converts a CFD load reduction
into wind speed.

Outputs: one CSV row per tube, support case, wind, damping, arrangement and
mode. The CSV column suffixes give the units, for example _mm, _mps, _knm
and _mpa. Stress ranges are nominal gross-tube bending ranges at the gratings. Compare them
and the cycle counts with the S–N curve of the actual welded detail. The
program reports neither fatigue utilisation nor a connection strength pass.
Annex A.1.1 requires evidence of applicability for UK use of Approach 1.
"""

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from math import exp, isfinite, log10
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import eigh

@dataclass(frozen=True)
class Tube:
    # Default properties for the 80 × 2 mm aluminium facade tube.
    diameter: float = 0.080        # Outside diameter [m]
    wall: float = 0.002            # Wall thickness [m]
    youngs_modulus: float = 70e9   # Young's modulus [Pa = N/m²]
    density: float = 2700.0        # Material density [kg/m³]
    lower_overhang: float = 3.140  # Lower free tip to lower grating [m]
    grating_spacing: float = 3.530 # Lower grating to upper grating [m]
    upper_overhang: float = 2.230  # Upper grating to upper free tip [m]

    @property
    def stations(self):
        # Coordinates measured from the lower free tip [m].
        upper_grating = self.lower_overhang + self.grating_spacing
        return np.array([0.0, self.lower_overhang, upper_grating,
                         upper_grating + self.upper_overhang])

    @property
    def mass_per_metre(self):
        # Mass per unit length = density × tube wall area [kg/m].
        inner = self.diameter - 2 * self.wall
        return self.density * np.pi / 4 * (self.diameter**2 - inner**2)

    @property
    def flexural_rigidity(self):
        # EI = Young's modulus × second moment of area [N·m²].
        inner = self.diameter - 2 * self.wall
        return self.youngs_modulus * np.pi / 64 * (self.diameter**4 - inner**4)

@dataclass(frozen=True)
class Response:
    translation_rotation: np.ndarray  # Alternating displacement [m] and rotation [rad]
    reactions: np.ndarray             # One row per grating: force [N], couple [N·m]
    line_load: CubicHermiteSpline       # Signed transverse inertia load [N/m]

class Beam:
    """Euler–Bernoulli beam with selectable rotational restraints at the gratings."""

    def __init__(self, tube, elements_per_length=40, supports="pinned-pinned"):
        self.tube = tube
        self.supports = supports
        station = tube.stations
        # Mesh the lower overhang, the span between gratings and the upper
        # overhang. The grating stations are shared nodes. Both tips are free.
        self.x = np.r_[
            np.concatenate([np.linspace(a, b, elements_per_length, endpoint=False)
                            for a, b in zip(station[:-1], station[1:])]),
            station[-1],
        ]
        # Each node has a cross-wind translation and a bending rotation.
        # Both supports restrain translation. Only fixed supports restrain
        # rotation, so the tube stays continuous through a pinned grating.
        self.support_dofs = 2 * elements_per_length * np.arange(1, 3)
        fixed = np.array(supports.split("-")) == "fixed"
        self.restrained = np.sort(np.r_[self.support_dofs, self.support_dofs[fixed] + 1])
        self.free = np.setdiff1d(np.arange(2 * len(self.x)), self.restrained)
        self.free_matrix = np.ix_(self.free, self.free)
        size = 2 * len(self.x)
        self.stiffness = np.zeros((size, size))
        self.mass = np.zeros((size, size))

        for i, h in enumerate(np.diff(self.x)):
            dofs = slice(2 * i, 2 * i + 4)
            h2 = h * h
            stiffness = np.array([[12, 6*h, -12, 6*h],
                                  [6*h, 4*h2, -6*h, 2*h2],
                                  [-12, -6*h, 12, -6*h],
                                  [6*h, 2*h2, -6*h, 4*h2]])
            mass = np.array([[156, 22*h, 54, -13*h],
                             [22*h, 4*h2, 13*h, -3*h2],
                             [54, 13*h, 156, -22*h],
                             [-13*h, -3*h2, -22*h, 4*h2]])
            self.stiffness[dofs, dofs] += tube.flexural_rigidity / h**3 * stiffness
            self.mass[dofs, dofs] += tube.mass_per_metre * h / 420 * mass

    def shape(self, vector):
        return CubicHermiteSpline(self.x, vector[::2], vector[1::2])

    def modes(self, count):
        # Solve the beam eigenproblem on the unrestrained degrees of freedom.
        # The eigenvalue is angular frequency squared [rad²/s²].
        eigenvalues, vectors = eigh(self.stiffness[self.free_matrix],
                                    self.mass[self.free_matrix],
                                    subset_by_index=(0, count - 1))
        for eigenvalue, reduced in zip(eigenvalues, vectors.T):
            mode = np.zeros(2 * len(self.x))
            mode[self.free] = reduced
            phi = self.shape(mode)
            stationary = phi.derivative().roots(extrapolate=False)
            candidates = phi(np.r_[self.x, stationary[np.isfinite(stationary)]])
            # Set the peak of the spatial mode shape to 1. Multiplying the
            # normalised shape by an amplitude [m] gives actual displacements.
            mode /= candidates[np.argmax(np.abs(candidates))]
            yield np.sqrt(eigenvalue) / (2 * np.pi), mode

    def vortex_response(self, frequency, mode, amplitude):
        # PD 6688-1-4 A.6: mass per metre [kg/m] × angular frequency squared
        # [1/s²] × signed modal displacement [m] gives inertia load [N/m].
        # Multiplying the FE mass matrix by the acceleration gives nodal loads.
        vector = amplitude * mode
        omega2 = (2 * np.pi * frequency)**2
        force = omega2 * (self.mass @ vector)
        return self.response(vector, force, self.shape(self.tube.mass_per_metre * omega2 * vector))

    def response(self, vector, force, line_load):
        residual = self.stiffness @ vector - force
        reactions = np.zeros_like(vector)
        reactions[self.restrained] = residual[self.restrained]
        # One row per grating, with lateral reaction and reaction moment.
        return Response(vector, reactions[self.support_dofs[:, None] + [0, 1]], line_load)

    def diagrams(self, response):
        """Return position [m], moment [kN·m], shear [kN] and displacement [mm]."""
        # Keep values just below and above each grating. A support force can
        # cause a shear jump and a support couple can cause a moment jump.
        spans = [np.linspace(a, b, 401)
                 for a, b in zip(self.tube.stations[:-1], self.tube.stations[1:])]
        x = np.concatenate(spans)
        q_integral = response.line_load.antiderivative()
        q_double_integral = q_integral.antiderivative()
        shear = q_integral(x) - q_integral(0)
        moment = q_double_integral(x) - q_double_integral(0) - x * q_integral(0)
        for index, (support, (reaction, couple)) in enumerate(
                zip(self.tube.stations[1:3], response.reactions)):
            right_side = slice(sum(map(len, spans[:index + 1])), None)
            shear[right_side] += reaction
            moment += reaction * np.maximum(x - support, 0)
            # A positive nodal couple opposes the integrated moment on the right.
            moment[right_side] -= couple
        # The solver's positive load is shown downwards when the tube is drawn
        # horizontally. Convert all three ordinates to the same plot convention.
        return x, (-moment / 1000, -shear / 1000,
                   -1000 * self.shape(response.translation_rotation)(x))

def base_lateral_coefficient(reynolds):
    # Figure A.5, with interpolation on the logarithmic horizontal axis.
    if not 1e4 <= reynolds <= 3e7:
        raise ValueError(f"Re = {reynolds:,.0f} is outside the plotted Figure A.5 range.")
    return float(np.interp(np.log10(reynolds), np.log10([1e4, 3e5, 5e5, 5e6, 1e7, 3e7]),
                           [.7, .7, .2, .2, .3, .3]))

def wind_factor(ratio):
    # Table A.3 uses an unadjusted coefficient through 0.83, inclusive.
    if ratio <= 0.83:
        return 1.0
    return max(0.0, 3 - 2.4 * ratio) if ratio < 1.25 else 0.0

@dataclass(frozen=True)
class TubeCase:
    tube: Tube
    supports: str                      # Lower grating, then upper grating
    inline_spacing_m: float | None = 0.250  # Centre spacing along the wind [m]
    reference_f1_hz: float | None = None    # First frequency for comparison [Hz]

# Add a separate entry for each actual tube. Spacing is in the wind direction.
# Use None when the in-line row geometry has not been established for a tube.
TUBE_CASES = {
    "pinned-pinned": TubeCase(Tube(), "pinned-pinned"),
    "pinned-fixed": TubeCase(Tube(), "pinned-fixed"),
    "fixed-fixed": TubeCase(Tube(), "fixed-fixed"),
    # "Tube B": TubeCase(Tube(lower_overhang=..., grating_spacing=...,
    #                         upper_overhang=...), "pinned-fixed", None),
}

def load_tube_cases(path, mixed_order, inline_spacing_mm):
    """Read one row per tube and generate its three support cases."""
    required = ("tubenumber", "length1bottom", "length2betweengrates", "length3top")
    frequency_columns = {
        "pinned-pinned": ("frequencypinnedpinnedhz",),
        mixed_order: ("frequencyfixpinnedhz", "frequencyfixedpinnedhz",
                      "frequencypinnedfixedhz", "frequencypinnedfixhz"),
        "fixed-fixed": ("frequencyfixedfixedhz", "frequencyfixfixhz"),
    }
    cases = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        headers = {}
        for header in reader.fieldnames or []:
            key = re.sub(r"[^a-z0-9]", "", header.lower())
            if key and key in headers:
                raise ValueError(f"{path}: repeated column {header!r}.")
            if key:
                headers[key] = header
        if any(key not in headers for key in required):
            raise ValueError(f"{path}: use the tube number and three length headers "
                             "from facade_tubes_sample.csv.")

        frequency_headers = {}
        for supports, aliases in frequency_columns.items():
            matches = [headers[key] for key in aliases if key in headers]
            if len(matches) > 1:
                raise ValueError(f"{path}: multiple frequency columns match {supports}.")
            frequency_headers[supports] = next(iter(matches), None)

        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"{path}, line {line}: more cells than headers.")
            if not any(value and value.strip() for value in row.values()):
                continue
            tube_id = (row[headers[required[0]]] or "").strip()
            if not tube_id or tube_id in seen:
                raise ValueError(f"{path}, line {line}: blank or duplicate tube number {tube_id!r}.")
            seen.add(tube_id)
            try:
                # Only the CSV geometry is in mm. The beam model uses metres.
                geometry = [positive(row[headers[key]] or "") / 1000 for key in required[1:]]
                frequencies = {}
                for supports, header in frequency_headers.items():
                    value = (row.get(header) or "").strip()
                    frequencies[supports] = positive(value) if value else None
            except (ValueError, argparse.ArgumentTypeError) as error:
                raise ValueError(f"{path}, line {line}, tube {tube_id}: lengths and any "
                                 "entered frequencies must be positive numbers.") from error
            tube = Tube(lower_overhang=geometry[0], grating_spacing=geometry[1],
                        upper_overhang=geometry[2])
            cases.extend((tube_id, TubeCase(tube, supports, inline_spacing_mm / 1000, reference))
                         for supports, reference in frequencies.items())
    if not cases:
        raise ValueError(f"{path}: no tube rows.")
    return cases

@dataclass(frozen=True)
class Mode:
    frequency: float          # Bending frequency [Hz]
    displacement: np.ndarray  # Normalised modal translations and slopes
    peak_x: float             # Position of the mode peak from the lower tip [m]
    k: float                  # Mode shape factor K [dimensionless]
    absolute_integral: float  # Integral of the absolute mode shape along the tube [m]
    # Each region is bounded by modal nodes or a free tip. Its peak shape
    # ordinate is relative to the peak over the whole tube.
    regions: tuple[tuple[float, float, float, float], ...]

def modal_properties(beam, frequency, displacement):
    # Split the mode into regions bounded by zero displacement or free tips.
    # Each region has its own antinode, the point of largest modal movement.
    shape = beam.shape(displacement)
    end = beam.x[-1]
    zeros = np.r_[shape.roots(extrapolate=False), beam.tube.stations[1:3]]
    zeros = np.sort(np.r_[0.0, zeros[(zeros > 1e-7) & (zeros < end - 1e-7)], end])
    zeros = zeros[np.r_[True, np.diff(zeros) > 1e-7]]
    stationary = shape.derivative().roots(extrapolate=False)
    stationary = stationary[np.isfinite(stationary)]
    regions = []
    for lo, hi in zip(zeros[:-1], zeros[1:]):
        positions = np.r_[lo, stationary[(stationary > lo) & (stationary < hi)], hi]
        ordinates = abs(shape(positions))
        peak = int(np.argmax(ordinates))
        if ordinates[peak] > 1e-8:
            regions.append((lo, hi, positions[peak], ordinates[peak]))

    absolute_integral = sum(abs(shape.integrate(lo, hi)) for lo, hi, _, _ in regions)
    gp, gw = np.polynomial.legendre.leggauss(4)
    h = np.diff(beam.x)
    xq = beam.x[:-1, None] + h[:, None] * (gp + 1) / 2
    squared_integral = np.sum(h / 2 * (shape(xq)**2 @ gw))
    peak_x = max(regions, key=lambda region: region[3])[2]
    return Mode(frequency, displacement, float(peak_x),
                absolute_integral / (4 * np.pi * squared_integral),
                absolute_integral, tuple(regions))

def correlation_factor(beam, mode, amplitude, excitation):
    """Return dimensionless Kw (A.8) using the local antinode amplitudes [m]."""
    phi = beam.shape(mode.displacement)
    b = beam.tube.diameter
    active = mode.regions
    if excitation == "dominant":
        active = [max(active, key=lambda region: region[3])]
    integral = 0.0
    for lo, hi, peak_x, peak_shape in active:
        # Table A.4 gives L_j/b from the local peak displacement divided by
        # the diameter. Place L_j [m] near the peak within that same region.
        local_ratio = amplitude * peak_shape / b
        length = min(hi - lo, b * np.clip(4.8 + 12 * local_ratio, 6, 12))
        start = float(np.clip(peak_x - length / 2, lo, hi - length))
        integral += abs(phi.integrate(start, start + length))
    return min(0.6, integral / mode.absolute_integral)

def vortex_cycles(frequency, vcrit, v0, life, bandwidth):
    """A.10 with the Note 1 recommended floor shown separately."""
    # Frequency [Hz], wind speeds [m/s], life [years], bandwidth dimensionless.
    # Convert life to seconds with the PD factor. The two outputs are counts.
    # Damping changes the amplitude calculation and does not enter A.10.
    ratio_squared = (vcrit / v0)**2
    raw = 2 * (3.2e7 * life) * frequency * bandwidth * ratio_squared * exp(-ratio_squared)
    return raw, max(10_000.0, raw)

def coefficients(diameter, spacing, arrangement):
    # Diameter and in-line spacing [m]. Strouhal number and force multiplier
    # are dimensionless. The row correction is for in-line, uncoupled tubes.
    if arrangement == "isolated":
        return 0.18, 1.0
    ratio = spacing / diameter
    strouhal = 0.1 + 0.085 * log10(ratio) if ratio <= 9 else 0.18
    return strouhal, float(np.clip(2.5 - 0.1 * ratio, 1.0, 1.5))

def solve_case(beam, mode, number, tube_case, name, vm, damping, arrangement, args):
    tube = beam.tube
    b = tube.diameter
    # Separate the characteristic mean for screening (A.1), the representative
    # local mean for the force coefficient (Table A.3), and the distribution
    # parameter v0 for fatigue cycles (A.10). All wind speeds are in m/s.
    local_vm = vm if args.local_vm is None else args.local_vm
    v0 = 0.2 * vm if args.cycle_v0 is None else args.cycle_v0
    st, row_multiplier = coefficients(b, tube_case.inline_spacing_m, arrangement)
    f = mode.frequency
    vcrit = b * f / st  # Resonance wind speed [m/s]
    reynolds = b * vcrit / 15e-6  # Reynolds number, using air viscosity [m²/s]
    # Sc is dimensionless. The damping input is logarithmic decrement
    # [dimensionless] and 1.226 is air density [kg/m³].
    sc = 2 * damping * tube.mass_per_metre / (1.226 * b**2)
    reference = tube_case.reference_f1_hz if number == 1 else None
    result = dict(
        tube=name, supports=tube_case.supports, arrangement=arrangement,
        excitation=args.excitation, mode=number,
        diameter_mm=b*1000, wall_mm=tube.wall*1000,
        lower_overhang_m=tube.lower_overhang, grating_spacing_m=tube.grating_spacing,
        upper_overhang_m=tube.upper_overhang, inline_spacing_m=tube_case.inline_spacing_m,
        life_years=args.life, bandwidth=args.bandwidth, damping_decrement=damping,
        vm_screen_mps=vm, vm_correlation_mps=local_vm, cycle_v0_mps=v0,
        frequency_hz=f, reference_f1_hz=reference,
        first_frequency_difference_pct=100 * (f / reference - 1) if reference else None,
        peak_x_from_lower_tip_m=mode.peak_x,
        vcrit_mps=vcrit, reynolds=reynolds, strouhal=st, scruton=sc,
        mode_factor_k=mode.k, row_multiplier=row_multiplier, status="",
        c_lat_basic=None, c_lat_response=None, kw=None, peak_mm=None,
        cycles_a10_raw=None, cycles_with_recommended_floor=None,
        lower_force_peak_kn=None, upper_force_peak_kn=None,
        lower_couple_peak_knm=None, upper_couple_peak_knm=None,
        lower_tube_moment_peak_knm=None, upper_tube_moment_peak_knm=None,
        lower_stress_amplitude_mpa=None, upper_stress_amplitude_mpa=None,
        lower_stress_range_mpa=None, upper_stress_range_mpa=None,
        clause_a1_2_strength_force_scale_if_applicable=None,
    )

    def stop(reason):
        result["status"] = reason
        return result

    if vcrit > 1.25 * vm:
        return stop("Screened by A.1")
    table_factor = wind_factor(vcrit / local_vm)
    if table_factor == 0:
        return stop("Zero lateral coefficient by Table A.3")
    try:
        c0 = base_lateral_coefficient(reynolds)
    except ValueError as error:
        return stop(str(error))

    clat = c0 * table_factor * row_multiplier
    # A.7 gives y_max [m] = scale [m] × Kw [dimensionless].
    scale = b * mode.k * clat / (st**2 * sc)
    # Start at the A.8 cap and descend to the largest fixed point of A.7.
    # Each correlation interval expands as amplitude increases.
    amplitude = 0.6 * scale
    for _ in range(2000):
        updated = scale * correlation_factor(beam, mode, amplitude, args.excitation)
        if abs(amplitude - updated) <= 1e-9:
            amplitude = updated
            break
        amplitude = updated
    else:
        return stop("A.7 amplitude iteration did not converge")
    raw_cycles, cycles = vortex_cycles(f, vcrit, v0, args.life, args.bandwidth)
    response = beam.vortex_response(f, mode.displacement, amplitude)
    x, (moment, _, _) = beam.diagrams(response)
    # At each grating, use the larger absolute internal tube moment just
    # below or above the support [kN·m]. The connection couple is separate.
    m_lower, m_upper = [float(max(abs(moment[x == s]))) for s in tube.stations[1:3]]
    # Gross elastic section modulus W = I/(b/2) [m³]. M/W gives the
    # outer-fibre stress amplitude [MPa] after converting kN·m and Pa.
    # Double that amplitude for the full stress range of a reversed cycle.
    section_modulus = tube.flexural_rigidity / (tube.youngs_modulus * b / 2)
    sigma_lower = m_lower / section_modulus / 1000
    sigma_upper = m_upper / section_modulus / 1000
    lower_force, upper_force = abs(response.reactions[:, 0]) / 1000
    lower_couple, upper_couple = abs(response.reactions[:, 1]) / 1000
    # PD A.1.2: optional strength-only allowance for a response occurring
    # above vm and below 1.25 vm. This field is not applied to any result.
    strength_scale = (vm / vcrit)**2 if vm < vcrit < 1.25 * vm else None
    result.update(dict(
        status="Approach 1 sensitivity", c_lat_basic=c0, c_lat_response=clat,
        kw=correlation_factor(beam, mode, amplitude, args.excitation),
        peak_mm=1000 * amplitude, cycles_a10_raw=raw_cycles,
        cycles_with_recommended_floor=cycles,
        lower_force_peak_kn=lower_force, upper_force_peak_kn=upper_force,
        lower_couple_peak_knm=lower_couple, upper_couple_peak_knm=upper_couple,
        lower_tube_moment_peak_knm=m_lower, upper_tube_moment_peak_knm=m_upper,
        lower_stress_amplitude_mpa=sigma_lower, upper_stress_amplitude_mpa=sigma_upper,
        lower_stress_range_mpa=2 * sigma_lower, upper_stress_range_mpa=2 * sigma_upper,
        clause_a1_2_strength_force_scale_if_applicable=strength_scale,
    ))
    return result

def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Enter a finite value greater than zero.")
    return number

def show_summary(results):
    active = [r for r in results if r["peak_mm"] is not None]
    if not active:
        print("No calculated responses. See the status column in the CSV.")
        return
    for heading, field in [("Largest displacement", "peak_mm"),
                           ("Highest estimated cycle count", "cycles_with_recommended_floor")]:
        governing = max(active, key=lambda row: row[field])
        print(f"  {heading}: mode {governing['mode']}, "
              f"{governing['peak_mm']:.1f} mm at x={governing['peak_x_from_lower_tip_m']:.2f} m, "
              f"f={governing['frequency_hz']:.2f} Hz, "
              f"vcrit={governing['vcrit_mps']:.2f} m/s, "
              f"N={governing['cycles_with_recommended_floor']:,.0f}")
    governing = max(active, key=lambda row: max(row["lower_stress_range_mpa"],
                                                row["upper_stress_range_mpa"]))
    print(f"  Largest nominal stress ranges: mode {governing['mode']}, "
          f"lower {governing['lower_stress_range_mpa']:.1f} MPa, "
          f"upper {governing['upper_stress_range_mpa']:.1f} MPa")

def main():
    parser = argparse.ArgumentParser(
        description="Compare tube responses using PD 6688-1-4 Annex A, Approach 1.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tube", nargs="+", choices=TUBE_CASES,
                        help="Tube case names from TUBE_CASES")
    source.add_argument("--tube-csv", type=Path, help="Tube geometry table exported as CSV")
    parser.add_argument("--mixed-order", choices=["pinned-fixed", "fixed-pinned"],
                        default="pinned-fixed", help="Mixed support case in the CSV, lower to upper")
    parser.add_argument("--inline-spacing-mm", type=positive, default=250.0,
                        help="In-line tube centre spacing for CSV row cases")
    parser.add_argument("--vm", nargs="+", type=positive, default=[25.0, 11.2],
                        help="Characteristic 10-minute mean wind speeds in m/s for A.1")
    parser.add_argument("--local-vm", type=positive,
                        help="Uniform mean speed for Table A.3 in m/s, defaults to each --vm")
    parser.add_argument("--cycle-v0", type=positive,
                        help="Site wind-distribution parameter in m/s, defaults to 0.2 times each --vm")
    parser.add_argument("--damping", nargs="+", type=positive, default=[0.006, 0.012, 0.024],
                        help="Structural logarithmic decrements, not percent critical damping")
    parser.add_argument("--arrangement", nargs="+", choices=["isolated", "row"],
                        default=["isolated", "row"], help="Excitation arrangements to compare")
    parser.add_argument("--excitation", choices=["all", "dominant"], default="all",
                        help="Excite all eligible antinodes or the dominant antinode")
    parser.add_argument("--life", type=positive, default=10.0, help="Design life in years")
    parser.add_argument("--bandwidth", type=positive, default=0.3, help="A.10 bandwidth factor")
    parser.add_argument("--modes", type=int, choices=range(1, 11), default=5,
                        help="Number of structural modes")
    parser.add_argument("--output", type=Path, help="CSV path")
    args = parser.parse_args()
    if not 0.1 <= args.bandwidth <= 0.3:
        parser.error("--bandwidth must be between 0.1 and 0.3 for this method.")

    output = args.output or Path(f"output/facade_vortex_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
    print("Approach 1 sensitivity. The row assumes in-line, uncoupled circular cylinders.")
    print("No fatigue or HAZ acceptance check. Winds and damping require project evidence.")
    if args.tube_csv:
        try:
            cases = load_tube_cases(args.tube_csv, args.mixed_order, args.inline_spacing_mm)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(str(error))
        print(f"Running {len(cases) // 3} tubes, three support cases per tube.")
        print("The CSV reports the first-mode frequency differences for review.")
    else:
        cases = [(name, TUBE_CASES[name]) for name in (args.tube or TUBE_CASES)]
    rows = []
    for name, case in cases:
        tube = case.tube
        dimensions = (tube.diameter, tube.wall, tube.youngs_modulus, tube.density,
                      tube.lower_overhang, tube.grating_spacing, tube.upper_overhang)
        if any(not isfinite(v) or v <= 0 for v in dimensions) or 2 * tube.wall >= tube.diameter:
            parser.error(f"{name}: tube dimensions and material properties must be positive, with 2t < diameter.")
        if case.supports not in ("pinned-pinned", "pinned-fixed", "fixed-pinned", "fixed-fixed"):
            parser.error(f"{name}: unsupported grating restraint configuration.")
        arrangements = args.arrangement
        if "row" in arrangements:
            spacing = case.inline_spacing_m
            if spacing is None:
                print(f"{name}: row omitted because no in-line spacing was entered.")
                arrangements = [a for a in arrangements if a != "row"]
            elif not isfinite(spacing) or spacing < tube.diameter:
                parser.error(f"{name}: in-line centre spacing must be at least the tube diameter.")
        if not arrangements:
            continue
        beam = Beam(tube, supports=case.supports)
        modes = [modal_properties(beam, *pair) for pair in beam.modes(args.modes)]
        for vm, damping, arrangement in product(args.vm, args.damping, arrangements):
            batch = [solve_case(beam, m, n, case, name, vm, damping, arrangement, args)
                     for n, m in enumerate(modes, 1)]
            rows.extend(batch)
            if not args.tube_csv:
                print(f"\n{name} | {arrangement} | vm={vm:g} m/s | damping={damping:g}")
                show_summary(batch)
    if not rows:
        parser.error("No tube and arrangement combinations are available.")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            for row in rows:
                writer.writerow({key: f"{value:.9g}" if isinstance(value, (float, np.floating)) else value
                                 for key, value in row.items()})
    except FileExistsError:
        parser.error(f"{output} already exists. Use another output filename.")
    print(f"\nCSV saved to {output}")

if __name__ == "__main__":
    main()
