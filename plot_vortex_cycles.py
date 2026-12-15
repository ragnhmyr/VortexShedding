"""Plot PD 6688-1-4:2015 Equation A.10 sensitivity.

Install: python -m pip install numpy matplotlib
Run:     python plot_vortex_cycles.py
Example: python plot_vortex_cycles.py --frequency 8.68 --vm 11.2 --compare-vm 25 --show

Script defaults reproduce Tube 0, pinned–pinned, mode 1, in-line row.
All curves show the raw cycle estimate, with the 10,000-cycle recommended
minimum drawn as a reference. The A.1 wind-speed screen is applied to
plotted cases. This script plots cycle counts only. It does not assess
stress ranges, fatigue endurance or the applicability of the row model.
"""

import argparse
from datetime import datetime
from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


# Equation A.10 note values and PD conversion. Wind velocities use m/s.
WIND_DISTRIBUTION_FACTOR = 0.20  # Assumes v0 = 0.20 × characteristic mean wind vm
SECONDS_PER_YEAR = 3.2e7        # PD 6688 convention for converting design life
MINIMUM_CYCLES = 10_000
CYCLE_TARGET = 1_000_000        # User's sensitivity target, separate from fatigue resistance
SCREEN_RATIO = 1.25             # A.1: screen if vcrit exceeds 1.25 × vm


def vortex_cycles(design_life_years, frequency_hz, bandwidth, vcrit_mps, v0_mps):
    """Return the raw A.10 count. The velocity inputs may also be arrays."""
    lifetime_s = design_life_years * SECONDS_PER_YEAR
    ratio_squared = (vcrit_mps / v0_mps) ** 2
    return 2 * lifetime_s * frequency_hz * bandwidth * ratio_squared * np.exp(-ratio_squared)


def positive_float(value):
    number = float(value)
    if not isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("Use a finite value greater than zero.")
    return number


def plot_sensitivity(args, output):
    diameter_m = args.diameter_mm / 1000
    resonance_factor = diameter_m / args.strouhal  # vcrit [m/s] per unit frequency [Hz]
    vcrit = resonance_factor * args.frequency

    def counts(frequency, critical_speed, vm, life_factor=1.0):
        raw = vortex_cycles(args.life * life_factor, frequency, args.bandwidth,
                            critical_speed, WIND_DISTRIBUTION_FACTOR * vm)
        return np.where(critical_speed <= SCREEN_RATIO * vm, raw, np.nan)

    baseline = float(counts(args.frequency, vcrit, args.vm))
    comparison = float(counts(args.frequency, vcrit, args.compare_vm))
    wind_at_peak = vcrit / WIND_DISTRIBUTION_FACTOR

    navy, amber, muted = "#174873", "#AC5327", "#53677B"
    fig = plt.figure(figsize=(12, 8.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.2, 1), hspace=0.62, wspace=0.28)
    wind_ax = fig.add_subplot(grid[0, 0])
    frequency_ax = fig.add_subplot(grid[0, 1])
    sensitivity_ax = fig.add_subplot(grid[1, :])
    fig.subplots_adjust(left=0.21, right=0.955, top=0.82, bottom=0.16)
    fig.suptitle("Vortex-shedding load cycles", x=0.21, y=0.961, ha="left",
                 fontsize=22, weight="bold", color="#152B3C")
    fig.text(0.21, 0.914,
             f"PD 6688 A.10  |  Baseline {args.frequency:.2f} Hz, "
             f"St = {args.strouhal:.3f}, {args.life:g} years, bandwidth {args.bandwidth:g}",
             color=muted, fontsize=11)

    screening_wind = vcrit / SCREEN_RATIO
    wind_limit = 1.25 * max(args.vm, args.compare_vm, wind_at_peak)
    winds = np.linspace(screening_wind, wind_limit, 700)
    wind_ax.plot(winds, counts(args.frequency, vcrit, winds), color=navy, lw=2.6)
    wind_ax.axvspan(0, screening_wind, color="#EDF0F3")
    wind_ax.axvline(wind_at_peak, color=muted, ls=":", lw=1.2)
    wind_ax.scatter([wind_at_peak], [counts(args.frequency, vcrit, wind_at_peak)],
                    s=34, facecolors="white", edgecolors=navy, zorder=4)
    wind_ax.annotate(f"Peak at {wind_at_peak:.2f} m/s",
                     (wind_at_peak, counts(args.frequency, vcrit, wind_at_peak)),
                     xytext=(0, 13), textcoords="offset points", ha="center",
                     fontsize=8, color=muted)
    wind_ax.set(xlim=(0, wind_limit), xlabel="Characteristic mean wind speed [m/s]")
    wind_ax.set_title("Wind speed at fixed tube frequency", loc="left", weight="bold")

    frequency_limit = max(7 * args.frequency, 1.15 * SCREEN_RATIO * args.vm / resonance_factor)
    frequencies = np.linspace(max(0.01, args.frequency / 30), frequency_limit, 900)
    for vm, color in ((args.compare_vm, amber), (args.vm, navy)):
        critical_speeds = resonance_factor * frequencies
        frequency_ax.plot(frequencies, counts(frequencies, critical_speeds, vm),
                          lw=2.4, color=color, label=f"Mean wind {vm:g} m/s")
        if isfinite(float(counts(args.frequency, vcrit, vm))):
            frequency_ax.scatter(args.frequency, counts(args.frequency, vcrit, vm),
                                 color=color, s=31, zorder=4)
            wind_ax.scatter(vm, counts(args.frequency, vcrit, vm), s=44, color=color, zorder=5,
                            label=f"{vm:g} m/s case")
    frequency_ax.set(xlim=(0, frequency_limit), xlabel="Frequency [Hz], with vcrit = bf/St")
    frequency_ax.set_title("Frequency at fixed diameter and St", loc="left", weight="bold")
    for axis in (wind_ax, frequency_ax):
        axis.set_yscale("log")
        axis.set_ylim(1e3, max(1e9, 22 * float(counts(args.frequency, vcrit, wind_at_peak))))
        axis.axhline(CYCLE_TARGET, color="#8E641D", lw=1.0, ls="--", alpha=0.85)
        axis.axhline(MINIMUM_CYCLES, color="#8092A0", lw=1.0, ls=":")
        axis.set_ylabel("Raw A.10 cycles")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, loc="upper right", frameon=False, fontsize=8.5)

    perturbations = np.array([0.8, 1.2])
    if isfinite(baseline):
        cases = [
            ("Mean wind / v₀", counts(args.frequency, vcrit, args.vm * perturbations)),
            ("Critical wind speed only", counts(args.frequency, vcrit * perturbations, args.vm)),
            ("Life or bandwidth (linear)", baseline * perturbations),
            ("Frequency and critical speed", counts(args.frequency * perturbations,
                                                     vcrit * perturbations, args.vm)),
        ]
        cases.sort(key=lambda case: np.nanmax(np.abs(case[1] / baseline - 1)), reverse=True)
        positions = np.arange(len(cases))
        sensitivity_ax.set_yticks(positions, [case[0] for case in cases])
        sensitivity_ax.invert_yaxis()
        for index, (label, color, offset) in enumerate(
                (("Input −20%", navy, -0.16), ("Input +20%", amber, 0.16))):
            changes = np.array([100 * (case[1][index] / baseline - 1) for case in cases])
            sensitivity_ax.barh(positions + offset, np.nan_to_num(changes), height=0.28,
                                color=color, label=label)
            for position, change in zip(positions + offset, changes):
                if not np.isfinite(change):
                    sensitivity_ax.text(1, position, "screened", va="center", color=color, fontsize=9)
                    continue
                direction = 1 if change >= 0 else -1
                sensitivity_ax.text(change + direction * 0.8, position, f"{change:+.1f}%",
                                    ha="left" if direction > 0 else "right", va="center", fontsize=9)
        sensitivity_ax.margins(x=0.20)
        sensitivity_ax.legend(loc="lower right", frameon=False, ncol=2, fontsize=9,
                              bbox_to_anchor=(1, 1.005))
        sensitivity_ax.set_xlabel("Change in raw cycle count from baseline")
        sensitivity_ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
        sensitivity_ax.axvline(0, color=muted, lw=0.9)
        sensitivity_ax.grid(axis="x", alpha=0.2)
        sensitivity_ax.spines[["top", "right", "left"]].set_visible(False)
        sensitivity_ax.tick_params(axis="y", length=0)
    else:
        sensitivity_ax.set_axis_off()
        sensitivity_ax.text(0.0, 0.5, "The base wind case is screened out by A.1.",
                            transform=sensitivity_ax.transAxes, color=muted)
    sensitivity_ax.set_title(f"Sensitivity around {args.vm:g} m/s",
                             loc="left", weight="bold", pad=9)

    fig.text(0.21, 0.054,
             "Dashed orange marks the 1 million target. Dotted grey marks the 10,000 recommended floor. "
             "Curves omit A.1 screened cases.\n"
             "Bandwidth bars show the linear formula sensitivity; use the applicable bandwidth range for checks.",
             color=muted, fontsize=8.5, linespacing=1.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor=fig.get_facecolor())
    if args.show:
        plt.show()
    plt.close(fig)
    return baseline, comparison, vcrit, wind_at_peak


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--frequency", type=positive_float, default=4.860674, help="Bending mode frequency [Hz]")
    parser.add_argument("--diameter-mm", type=positive_float, default=80.0, help="Tube outside diameter [mm]")
    parser.add_argument("--strouhal", type=positive_float, default=0.142062252, help="Strouhal number [dimensionless]")
    parser.add_argument("--vm", type=positive_float, default=11.2, help="Baseline characteristic mean wind speed [m/s]")
    parser.add_argument("--compare-vm", type=positive_float, default=25.0, help="Comparison characteristic mean wind speed [m/s]")
    parser.add_argument("--life", type=positive_float, default=10.0, help="Design life [years]")
    parser.add_argument("--bandwidth", type=positive_float, default=0.30, help="Approach 1 bandwidth factor [dimensionless]")
    parser.add_argument("--output", type=Path, help="PNG file path")
    parser.add_argument("--show", action="store_true", help="Also show the figure")
    args = parser.parse_args()
    if not 0.10 <= args.bandwidth <= 0.30:
        parser.error("Use an Approach 1 bandwidth between 0.10 and 0.30.")
    output = args.output or Path(f"vortex_cycle_sensitivity_{datetime.now():%Y%m%d_%H%M%S_%f}.png")
    if output.suffix.lower() != ".png":
        parser.error("Use a .png output filename.")
    baseline, comparison, vcrit, peak_wind = plot_sensitivity(args, output)
    print(f"Critical wind speed: {vcrit:.2f} m/s")
    print(f"Mean wind giving the largest count at this fixed frequency: {peak_wind:.2f} m/s")
    for vm, cycles in ((args.vm, baseline), (args.compare_vm, comparison)):
        if isfinite(cycles):
            print(f"vm = {vm:g} m/s: {cycles:,.0f} raw cycles; "
                  f"{max(MINIMUM_CYCLES, cycles):,.0f} with recommended minimum")
        else:
            print(f"vm = {vm:g} m/s: screened out by A.1")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
