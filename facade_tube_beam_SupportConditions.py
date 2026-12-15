"""Beam diagrams for the Secret Cinema facade tube.

Install: python -m pip install numpy scipy matplotlib
Run:     python facade_tube_beam_SupportConditions.py --supports fixed-fixed
         python facade_tube_beam_SupportConditions.py --supports pinned-fixed
Options: python facade_tube_beam_SupportConditions.py --help

Support names are ordered lower grating to upper grating. Both ends of the
tube project beyond the gratings and remain free.

Wind pressure qp is in kN/m². Static drag defaults to a cylinder coefficient
of 1.20 and a row multiplier of 1.15. The vortex calculation uses a separate
characteristic mean wind speed vm in m/s. Defaults match the worked example.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import eigh, solve

SUPPORT_CONDITIONS = ("pinned-pinned", "pinned-fixed", "fixed-fixed")

@dataclass(frozen=True)
class Tube:
    diameter: float = 0.080
    wall: float = 0.002
    youngs_modulus: float = 70e9
    density: float = 2700.0
    lower_overhang: float = 3.114
    grating_spacing: float = 3.508
    upper_overhang: float = 2.355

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
        self.uniform_force = np.zeros(size)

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
            self.uniform_force[dofs] += h / 12 * np.array([6, h, 6, -h])

    def shape(self, vector):
        return CubicHermiteSpline(self.x, vector[::2], vector[1::2])

    def wind_response(self, q):
        # q is a uniform line load in N/m.
        force = q * self.uniform_force
        vector = np.zeros(len(force))
        vector[self.free] = solve(self.stiffness[self.free_matrix],
                                  force[self.free], assume_a="pos")
        return self.response(vector, force, self.shape(q * np.tile([1, 0], len(self.x))))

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

def correlation(beam, mode, region):
    """Return the mode factor K and a function that evaluates Kw(y)."""
    shape = beam.shape(mode)
    end = beam.x[-1]
    zeros = shape.roots(extrapolate=False)
    # Include the grating nodes when a fixed support borders a stationary span.
    zeros = np.r_[zeros, beam.tube.stations[1:3]]
    zeros = np.sort(np.r_[0.0, zeros[(zeros > 1e-7) & (zeros < end - 1e-7)], end])
    zeros = zeros[np.r_[True, np.diff(zeros) > 1e-7]]
    stationary = shape.derivative().roots(extrapolate=False)
    regions = []
    for lo, hi in zip(zeros[:-1], zeros[1:]):
        candidates = np.r_[lo, stationary[(stationary > lo) & (stationary < hi)], hi]
        positions = np.abs(shape(candidates))
        peak = int(np.argmax(positions))
        if positions[peak] > 1e-8:
            regions.append((lo, hi, candidates[peak], positions[peak]))
    absolute_integral = sum(abs(shape.integrate(lo, hi)) for lo, hi, _, _ in regions)
    # Four-point Gauss quadrature integrates the square of each cubic exactly.
    gp, gw = np.polynomial.legendre.leggauss(4)
    h = np.diff(beam.x)
    xq = beam.x[:-1, None] + h[:, None] * (gp + 1) / 2
    squared_integral = np.sum(h / 2 * (shape(xq)**2 @ gw))
    k = absolute_integral / (4 * np.pi * squared_integral)
    active = [max(regions, key=lambda item: item[3])] if region == "dominant" else regions
    b = beam.tube.diameter

    def kw(y):
        integral = 0.0
        for lo, hi, position, local_peak in active:
            length = min(hi - lo, b * np.clip(4.8 + 12 * y * local_peak / b, 6, 12))
            start = np.clip(position - length / 2, lo, hi - length)
            integral += abs(shape.integrate(start, start + length))
        return min(0.6, integral / absolute_integral)

    return k, kw

def vortex_case(beam, frequency, mode, args):
    b = beam.tube.diameter
    spacing_ratio = args.spacing / b
    strouhal, row_factor = .18, 1.0
    if args.arrangement == "row":
        # A.11 screening case for in-line, uncoupled circular cylinders.
        if spacing_ratio <= 9:
            strouhal = 0.1 + 0.085 * np.log10(spacing_ratio)
        row_factor = float(np.interp(spacing_ratio, [1, 10, 15], [1.5, 1.5, 1.0]))
    critical_wind = b * frequency / strouhal
    ratio = critical_wind / args.vm
    if ratio >= 1.25:
        return critical_wind, None, f"Screened by wind-speed ratio {ratio:.3f} ≥ 1.25."
    reynolds = b * critical_wind / 15e-6
    try:
        c0 = base_lateral_coefficient(reynolds)
    except ValueError as error:
        return critical_wind, None, str(error)
    c_single = c0 * wind_factor(ratio)
    c_response = c_single * row_factor
    scruton = 2 * args.damping * beam.tube.mass_per_metre / (1.226 * b**2)
    k, kw = correlation(beam, mode, args.regions)
    displacement_factor = b * k * c_response / (strouhal**2 * scruton)
    amplitude = 0.0
    for _ in range(1000):
        updated = displacement_factor * kw(amplitude)
        if abs(updated - amplitude) < 1e-9:
            amplitude = updated
            break
        amplitude = updated
    else:
        raise RuntimeError("Vortex displacement iteration did not converge.")
    details = (f"Re={reynolds:,.0f}, St={strouhal:.4f}, Sc={scruton:.3f}, "
               f"Table A.3 coefficient={c_single:.3f}, row factor={row_factor:.3f}, "
               f"response coefficient={c_response:.3f}, Kw={kw(amplitude):.3f}")
    return critical_wind, beam.vortex_response(frequency, mode, amplitude), details

def mark_lengths(axis, stations):
    """Dimension the three tube parts on the plot's distance scale."""
    transform = axis.get_xaxis_transform()
    color = "#53677a"
    axis.plot(stations, [-.26] * len(stations), transform=transform,
              color=color, linewidth=.85, clip_on=False)
    for station in stations:
        axis.plot([station, station], [-.29, -.23], transform=transform,
                  color=color, linewidth=.85, clip_on=False)
    for start, end in zip(stations[:-1], stations[1:]):
        axis.text((start + end) / 2, -.235, f"{end - start:.2f} m",
                  transform=transform, ha="center", va="bottom",
                  color=color, fontsize=9, clip_on=False)

def label_diagram(axis, x, ordinate, supports, quantity, color):
    """Show signed values at the gratings and mark the governing peak."""
    precision = 1 if quantity == "deflection" else 3
    labelled = []

    def label(index, dx, dy, alignment):
        value = ordinate[index]
        if abs(value) < .5 * 10**-precision:
            value = 0.0
        axis.plot(x[index], ordinate[index], "o", color=color, markersize=3, zorder=5)
        axis.annotate(f"{value:.{precision}f}".replace("-", "−"),
                      (x[index], ordinate[index]), xytext=(dx, dy),
                      textcoords="offset points", ha=alignment,
                      va="bottom" if dy > 0 else "top", fontsize=8, color=color, zorder=6,
                      bbox={"facecolor": "white", "alpha": .87, "edgecolor": "none", "pad": 1})

    for number, station in enumerate(supports):
        left, right = np.flatnonzero(x == station)
        show_jump = quantity == "moment" and abs(ordinate[left] - ordinate[right]) >= .001
        if quantity == "shear" or show_jump:
            label(left, -6, 5, "right")
            label(right, 6, -5, "left")
            labelled.extend([left, right])
        else:
            offset = -6 if number == 0 else 6
            label(left, offset, 6, "right" if offset < 0 else "left")
            labelled.extend([left, right])

    peak = int(np.argmax(np.abs(ordinate)))
    # A grating label already identifies the peak when its magnitude matches.
    if not np.any(np.isclose(np.abs(ordinate[labelled]), abs(ordinate[peak]),
                             rtol=0, atol=.5 * 10**-precision)):
        near_right = x[peak] > (x[0] + x[-1]) / 2
        label(peak, -6 if near_right else 6, 6, "right" if near_right else "left")

def plot(beam, responses, titles, subtitles, qp, drag_description, output, show):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 8.6), sharex=True, sharey="row")
    fig.patch.set_facecolor("#f5f7fa")
    fig.suptitle(f"Facade tube beam response   |   $q_p$ = {qp:g} kN/m²", fontsize=17,
                 x=0.075, y=0.975, ha="left", weight="bold", color="#172d40")
    fig.text(.075, .925, f"Gratings (lower to upper): {beam.supports}   |   Static wind drag: "
             f"{drag_description}", fontsize=10, color="#425568")
    colors = ["#126b76", "#2c5491", "#a45a21"]
    labels = ["Moment (kN·m), sagging +", "Shear (kN)", "Deflection (mm), up +"]
    for j, (response, title, subtitle, color) in enumerate(zip(responses, titles, subtitles, colors)):
        axes[0, j].set_title(title + "\n" + subtitle, fontsize=11, color=color, pad=12)
        if response is None:
            axes[1, j].text(.5, .56, "Vortex response unavailable\nSee console for screening result",
                            transform=axes[1, j].transAxes, ha="center", color=color, fontsize=10)
        else:
            x, diagrams = beam.diagrams(response)
            for axis, ordinate, quantity in zip(axes[:, j], diagrams,
                                                ("moment", "shear", "deflection")):
                axis.plot(x, ordinate, color=color, linewidth=2)
                if j == 2:
                    axis.plot(x, -ordinate, color=color, linewidth=1.3, linestyle="--")
                label_diagram(axis, x, ordinate, beam.tube.stations[1:3], quantity, color)
                axis.margins(y=.14)
        for axis in axes[:, j]:
            axis.axhline(0, color="#9ba9b6", linewidth=.85)
            for support in beam.tube.stations[1:3]:
                axis.axvline(support, color="#6f8295", linestyle=":", linewidth=1.2)
            axis.grid(axis="y", color="#e5ebf1", linewidth=.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["bottom", "left"]].set_color("#aebbc8")
        axes[2, j].set_xlabel("Distance from lower free tip (m)")
        axes[2, j].xaxis.set_label_coords(.5, -.43)
        mark_lengths(axes[2, j], beam.tube.stations)
    for axis, label in zip(axes[:, 0], labels):
        axis.set_ylabel(label)
    # The moment axes are shared across the row. Reverse their display so
    # negative (hogging) moments are drawn on the top tension side.
    axes[0, 0].invert_yaxis()
    axes[2, 0].set_xlim(0, beam.x[-1])
    fig.text(.075, .048, "Moment is drawn on the tension side. Static wind is shown down the page. Dotted lines mark the gratings.",
             fontsize=9, color="#425568")
    fig.text(.075, .027, "Labels show shear and moment jumps at the gratings. The dashed vortex trace shows the opposite half-cycle.",
             fontsize=9, color="#425568")
    fig.subplots_adjust(left=.078, right=.978, top=.85, bottom=.17, wspace=.13, hspace=.28)
    output = Path("output") / output.name
    output.parent.mkdir(parents=True, exist_ok=True)
    save_options = dict(dpi=170, bbox_inches="tight", pad_inches=.25,
                        facecolor=fig.get_facecolor())
    if output.suffix.lower() == ".png":
        with output.open("xb") as png:
            fig.savefig(png, format="png", **save_options)
    else:
        fig.savefig(output, **save_options)
    if show:
        plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--qp", type=float, default=.38, help="Peak velocity pressure in kN/m²")
    parser.add_argument("--cd-cylinder", type=float, default=1.20,
                        help="Static drag coefficient for the cylinder")
    parser.add_argument("--drag-row-factor", type=float, default=1.15,
                        help="Row multiplier for static drag")
    parser.add_argument("--cf", type=float, help="Override the combined static drag coefficient")
    parser.add_argument("--cscd", type=float, default=1.0, help="Static structural factor")
    parser.add_argument("--vm", type=float, default=25, help="Mean wind speed for vortex screening in m/s")
    parser.add_argument("--damping", type=float, default=.012, help="Structural logarithmic decrement")
    parser.add_argument("--spacing", type=float, default=.25, help="Tube centre spacing in metres")
    parser.add_argument("--mode", type=int, default=1, help="Bending mode to plot, 1 to 10")
    parser.add_argument("--arrangement", choices=("row", "isolated"), default="row",
                        help="Vortex exposure. Row assumes in-line and uncoupled tubes")
    parser.add_argument("--regions", choices=("all", "dominant"), default="all",
                        help="Excite all modal regions or only the main antinode")
    parser.add_argument("--supports", choices=SUPPORT_CONDITIONS, default="pinned-pinned",
                        help="Lower and upper grating restraints, in that order")
    parser.add_argument("--output", type=Path,
                        help="Output plot path. PNG filenames get a timestamp. "
                             "Defaults to a PNG named for the support case")
    parser.add_argument("--show", action="store_true", help="Also display the plot interactively")
    args = parser.parse_args()
    tube = Tube()
    combined_drag = args.cd_cylinder * args.drag_row_factor if args.cf is None else args.cf
    inputs = [args.qp, args.cd_cylinder, args.drag_row_factor, combined_drag,
              args.cscd, args.vm, args.damping, args.spacing]
    if not np.all(np.isfinite(inputs)) or args.qp < 0 or min(inputs[1:]) <= 0:
        parser.error("qp must be finite and nonnegative. The other numeric inputs must be positive.")
    if not 1 <= args.mode <= 10:
        parser.error("--mode must be between 1 and 10.")
    if args.arrangement == "row" and args.spacing < tube.diameter:
        parser.error("--spacing must be at least one outside diameter for the row case.")

    beam = Beam(tube, supports=args.supports)
    output = args.output
    if output is None:
        suffix = "" if args.supports == "pinned-pinned" else f"_{args.supports}"
        output = Path(f"Facade_Tube_Diagrams_Tension_Side{suffix}.png")
    if not output.suffix or output.suffix.lower() == ".png":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = output.with_name(f"{output.stem}_{timestamp}{output.suffix or '.png'}")
    q_sls = 1000 * args.qp * combined_drag * args.cscd * tube.diameter
    q_uls = 1.5 * q_sls
    sls, uls = beam.wind_response(q_sls), beam.wind_response(q_uls)
    modes = list(beam.modes(args.mode))
    frequency, mode = modes[-1]
    critical_wind, vortex, details = vortex_case(beam, frequency, mode, args)
    print(f"6063-T6 tube, 80 × 2 mm. Gratings (lower–upper): {args.supports}. Tube tips free.")
    print("Bending frequencies (Hz): " + ", ".join(f"{f:.3f}" for f, _ in modes))
    if args.cf is None:
        drag_description = (f"cylinder {args.cd_cylinder:.2f} × row {args.drag_row_factor:.2f} "
                            f"= {combined_drag:.4g}")
    else:
        drag_description = f"combined coefficient {combined_drag:.4g} (override)"
    print(f"Static wind drag coefficient: {drag_description}.")
    print(f"SLS uniform drag: {q_sls:.2f} N/m. ULS uniform drag: {q_uls:.2f} N/m.")
    print(f"Vortex mode {args.mode}: {frequency:.2f} Hz, critical wind {critical_wind:.2f} m/s.")
    print(details)
    print("Vortex is a separate preliminary PD 6688-1-4 Annex A case. Confirm damping,"
          " the wind alignment and the restraint/coupling assumptions before design use.")
    print("Cases cover tube bending only. No local fixing, fatigue or load-combination checks.")
    for case, response in zip(("SLS wind", "ULS wind", "Vortex peak"), (sls, uls, vortex)):
        if response is None:
            continue
        x, (moment, shear, displacement) = beam.diagrams(response)
        values = [np.max(np.abs(x)) for x in (moment, shear, displacement)]
        lateral, couples = np.abs(response.reactions.T) / 1000
        peak_position = x[np.argmax(np.abs(displacement))]
        print(f"{case}: |M|max={values[0]:.3f} kN·m, |V|max={values[1]:.3f} kN, "
              f"|y|max={values[2]:.1f} mm at {peak_position:.3f} m from lower tip, "
              f"|R| lower/upper={lateral[0]:.3f}/{lateral[1]:.3f} kN.")
        if args.supports != "pinned-pinned":
            print(f"  |Reaction moment| lower/upper={couples[0]:.3f}/{couples[1]:.3f} kN·m.")
    plot(beam, [sls, uls, vortex], ["SLS wind", "ULS wind", f"Vortex shedding, mode {args.mode}"],
         [f"1.0 × wind   |   {q_sls:.1f} N/m", f"1.5 × wind   |   {q_uls:.1f} N/m",
          f"{args.arrangement.title()}, {args.regions} regions   |   {frequency:.2f} Hz"],
         args.qp, drag_description, output, args.show)
    print(f"Plot saved to {output}")

if __name__ == "__main__":
    main()
