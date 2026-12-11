"""Facade tube vortex-shedding sensitivity study.

Requires Python 3.10+. Install: python -m pip install numpy scipy
Run:     python facade_vortex_study.py
Help:    python facade_vortex_study.py --help
Example: python facade_vortex_study.py --tube fixed-fixed --vm 25 11.2 --damping 0.012

Edit TUBE_CASES below to add measured tube geometries and restraints. Distances
are metres and the support order is lower, upper. Tube ends beyond the
gratings are free. The 8.90 m defaults match the project workbook.

Basis: PD 6688-1-4:2015 Annex A, Approach 1, for an isolated circular tube or
a sensitivity case based on its in-line, uncoupled row provisions. The model
uses a uniform representative mean wind speed for the correlation regions.
Use site wind data for the characteristic speed and cycle distribution.
The default 11.2 m/s, damping variations and row applicability are
assumptions for comparison. The program never converts a CFD load reduction
into wind speed.

Outputs: one CSV row per tube, wind, damping, arrangement and mode. Stress
ranges are nominal gross-tube bending ranges at the gratings. Compare them
and the cycle counts with the S–N curve of the actual welded detail. The
program reports neither fatigue utilisation nor a connection strength pass.
Annex A.1.1 requires evidence of applicability for UK use of Approach 1.
"""

import argparse
import csv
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
    diameter: float = 0.080
    wall: float = 0.002
    youngs_modulus: float = 70e9
    density: float = 2700.0
    lower_overhang: float = 3.140
    grating_spacing: float = 3.530
    upper_overhang: float = 2.230

    @property
    def stations(self):
        upper_grating = self.lower_overhang + self.grating_spacing
        return np.array([0.0, self.lower_overhang, upper_grating,
                         upper_grating + self.upper_overhang])

    @property
    def mass_per_metre(self):
        inner = self.diameter - 2 * self.wall
        return self.density * np.pi / 4 * (self.diameter**2 - inner**2)

    @property
    def flexural_rigidity(self):
        inner = self.diameter - 2 * self.wall
        return self.youngs_modulus * np.pi / 64 * (self.diameter**4 - inner**4)

@dataclass(frozen=True)
class Response:
    translation_rotation: np.ndarray
    reactions: np.ndarray
    line_load: CubicHermiteSpline

class Beam:
    """Euler–Bernoulli beam with selectable rotational restraints at the gratings."""

    def __init__(self, tube, elements_per_length=40, supports="pinned-pinned"):
        self.tube = tube
        self.supports = supports
        station = tube.stations
        self.x = np.r_[
            np.concatenate([np.linspace(a, b, elements_per_length, endpoint=False)
                            for a, b in zip(station[:-1], station[1:])]),
            station[-1],
        ]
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
        eigenvalues, vectors = eigh(self.stiffness[self.free_matrix],
                                    self.mass[self.free_matrix],
                                    subset_by_index=(0, count - 1))
        for eigenvalue, reduced in zip(eigenvalues, vectors.T):
            mode = np.zeros(2 * len(self.x))
            mode[self.free] = reduced
            phi = self.shape(mode)
            stationary = phi.derivative().roots(extrapolate=False)
            candidates = phi(np.r_[self.x, stationary[np.isfinite(stationary)]])
            mode /= candidates[np.argmax(np.abs(candidates))]
            yield np.sqrt(eigenvalue) / (2 * np.pi), mode

    def vortex_response(self, frequency, mode, amplitude):
        # PD 6688-1-4 A.6: m omega² y_max phi(s), including its sign.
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
        """Return sagging-positive moment, V = dM/dx and upward-positive plot deflection."""
        # Duplicate support stations to show the two sides of each shear jump.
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
    supports: str
    inline_spacing_m: float | None = 0.250


# Add a separate entry for each actual tube. Spacing is in the wind direction.
# Use None when the in-line row geometry has not been established for a tube.
TUBE_CASES = {
    "pinned-pinned": TubeCase(Tube(), "pinned-pinned"),
    "pinned-fixed": TubeCase(Tube(), "pinned-fixed"),
    "fixed-fixed": TubeCase(Tube(), "fixed-fixed"),
    # "Tube B": TubeCase(Tube(lower_overhang=..., grating_spacing=...,
    #                         upper_overhang=...), "pinned-fixed", None),
}


@dataclass(frozen=True)
class Mode:
    frequency: float
    displacement: np.ndarray
    peak_x: float
    k: float
    absolute_integral: float
    # Each region is bounded by modal nodes or a free tip. Its peak shape
    # ordinate is relative to the peak over the whole tube.
    regions: tuple[tuple[float, float, float, float], ...]


def modal_properties(beam, frequency, displacement):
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
    """A.8 and Table A.4 using the amplitude at each antinode."""
    phi = beam.shape(mode.displacement)
    b = beam.tube.diameter
    active = mode.regions
    if excitation == "dominant":
        active = [max(active, key=lambda region: region[3])]
    integral = 0.0
    for lo, hi, peak_x, peak_shape in active:
        local_ratio = amplitude * peak_shape / b
        length = min(hi - lo, b * np.clip(4.8 + 12 * local_ratio, 6, 12))
        start = float(np.clip(peak_x - length / 2, lo, hi - length))
        integral += abs(phi.integrate(start, start + length))
    return min(0.6, integral / mode.absolute_integral)


def vortex_cycles(frequency, vcrit, v0, life, bandwidth):
    """A.10 with the Note 1 recommended floor shown separately."""
    ratio_squared = (vcrit / v0)**2
    raw = 2 * (3.2e7 * life) * frequency * bandwidth * ratio_squared * exp(-ratio_squared)
    return raw, max(10_000.0, raw)


def coefficients(diameter, spacing, arrangement):
    if arrangement == "isolated":
        return 0.18, 1.0
    ratio = spacing / diameter
    strouhal = 0.1 + 0.085 * log10(ratio) if ratio <= 9 else 0.18
    return strouhal, float(np.clip(2.5 - 0.1 * ratio, 1.0, 1.5))


def solve_case(beam, mode, number, tube_case, name, vm, damping, arrangement, args):
    tube = beam.tube
    b = tube.diameter
    local_vm = vm if args.local_vm is None else args.local_vm
    v0 = 0.2 * vm if args.cycle_v0 is None else args.cycle_v0
    st, row_multiplier = coefficients(b, tube_case.inline_spacing_m, arrangement)
    f = mode.frequency
    vcrit = b * f / st
    reynolds = b * vcrit / 15e-6
    sc = 2 * damping * tube.mass_per_metre / (1.226 * b**2)
    result = dict(
        tube=name, supports=tube_case.supports, arrangement=arrangement,
        excitation=args.excitation, mode=number,
        diameter_mm=b*1000, wall_mm=tube.wall*1000,
        lower_overhang_m=tube.lower_overhang, grating_spacing_m=tube.grating_spacing,
        upper_overhang_m=tube.upper_overhang, inline_spacing_m=tube_case.inline_spacing_m,
        life_years=args.life, bandwidth=args.bandwidth, damping_decrement=damping,
        vm_screen_mps=vm, vm_correlation_mps=local_vm, cycle_v0_mps=v0,
        frequency_hz=f, peak_x_from_lower_tip_m=mode.peak_x,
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
    m_lower, m_upper = [float(max(abs(moment[x == s]))) for s in tube.stations[1:3]]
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
    parser.add_argument("--tube", nargs="+", choices=TUBE_CASES, default=list(TUBE_CASES),
                        help="Tube case names from TUBE_CASES")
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

    output = args.output or Path(f"facade_vortex_{datetime.now():%Y%m%d_%H%M%S_%f}.csv")
    print("Approach 1 sensitivity. The row assumes in-line, uncoupled circular cylinders.")
    print("No fatigue or HAZ acceptance check. Winds and damping require project evidence.")
    rows = []
    for name in args.tube:
        case = TUBE_CASES[name]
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
