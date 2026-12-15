"""Plot PD 6688 A.10 load cycles against frequency and mean wind speed.

Install: python -m pip install numpy matplotlib
Run:     python interactive_vortex_cycles.py

Requires a Matplotlib desktop backend to show the sliders. Defaults are
Tube 0, pinned–pinned, mode 1, in-line row. Edit the fixed inputs below if
you want to use a different set of assumptions.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Button, Slider
import numpy as np


# Fixed inputs. The width for a circular tube is its outside diameter.
WIDTH_M = 0.080
STROUHAL = 0.142062252           # Existing in-line row case, 250 mm centre spacing
LIFE_YEARS = 10.0
BANDWIDTH = 0.30
SECONDS_PER_YEAR = 3.2e7         # PD 6688 conversion for Equation A.10
V0_FACTOR = 0.20                # v0 = 0.20 × characteristic mean wind speed
SCREEN_MULTIPLIER = 1.25       # Screen if vcrit > 1.25 × vm
RECOMMENDED_MINIMUM = 10_000    # Applicable to cases that pass screening
CYCLE_TARGET = 1_000_000        # Previous project comparison, not a fatigue limit
CYCLE_LEVELS = tuple(10**power for power in range(4, 10))

START_FREQUENCY_HZ = 4.860674
START_WIND_MPS = 11.2
FREQUENCY_RANGE_HZ = (1.0, 35.0)
WIND_RANGE_MPS = (5.0, 35.0)


@dataclass(frozen=True)
class CycleResult:
    vcrit_mps: float
    v0_mps: float
    ratio: float
    screened: bool


def evaluate(frequency_hz, vm_mps):
    """Find the selected wind-speed ratio and apply the A.1 screen."""
    vcrit = WIDTH_M * frequency_hz / STROUHAL
    v0 = V0_FACTOR * vm_mps
    ratio = vcrit / v0
    return CycleResult(vcrit, v0, ratio, vcrit > SCREEN_MULTIPLIER * vm_mps)


def raw_cycles(frequency_hz, ratio, bandwidth):
    """Calculate the A.10 count for a scalar ratio or an array of ratios."""
    ratio_squared = ratio**2
    prefactor = 2 * SECONDS_PER_YEAR * LIFE_YEARS * frequency_hz * bandwidth
    return prefactor * ratio_squared * np.exp(-ratio_squared)


def scientific_count(count):
    mantissa, exponent = f"{count:.2e}".split("e")
    return rf"$ {mantissa}\times10^{{{int(exponent)}}} $"


def build_plot():
    """Plot the cycle count on frequency and wind-speed axes."""
    ink, blue, grey = "#182C3E", "#14668A", "#53697B"
    screened_colour = "#E7EBEF"
    fig = plt.figure(figsize=(11, 7.5), facecolor="white")
    ax = fig.add_axes([0.11, 0.34, 0.72, 0.43], facecolor=screened_colour)
    fig.text(0.11, 0.935, "Vortex-shedding load cycles", fontsize=21, color=ink, weight="bold")
    fig.text(
        0.11, 0.887,
        f"PD 6688 A.10   |   Width {WIDTH_M * 1000:g} mm   |   "
        f"St {STROUHAL:.3f}   |   {LIFE_YEARS:g} years   |   Bandwidth {BANDWIDTH:.2f}",
        fontsize=10, color=grey,
    )
    readout = fig.text(0.11, 0.826, "", fontsize=10.5, color=ink, va="center",
                       bbox=dict(boxstyle="round,pad=0.50", fc="#EDF5F8", ec="none"))

    frequencies = np.linspace(*FREQUENCY_RANGE_HZ, 300)
    winds = np.linspace(*WIND_RANGE_MPS, 300)
    frequency_grid, wind_grid = np.meshgrid(frequencies, winds)
    critical_wind = WIDTH_M * frequency_grid / STROUHAL
    ratios = critical_wind / (V0_FACTOR * wind_grid)
    screened = critical_wind > SCREEN_MULTIPLIER * wind_grid
    cycles = np.ma.masked_where(screened, raw_cycles(frequency_grid, ratios, BANDWIDTH))
    palette = LinearSegmentedColormap.from_list("red", ["#FFF3E9", "#FCB39D", "#E75546", "#960E25"])
    # The lowest colour collects values at or below 10,000. The readout
    # still shows the raw count and the recommended minimum separately.
    heatmap = ax.pcolormesh(
        frequencies, winds, cycles, cmap=palette,
        norm=LogNorm(vmin=RECOMMENDED_MINIMUM, vmax=1e9, clip=True), shading="auto",
    )
    scale = fig.colorbar(heatmap, cax=fig.add_axes([0.849, 0.34, 0.022, 0.43]),
                         ticks=CYCLE_LEVELS)
    level_labels = {level: rf"$10^{{{power}}}$" for power, level in enumerate(CYCLE_LEVELS, 4)}
    scale.set_ticks(CYCLE_LEVELS, labels=[r"$\leq 10^{4}$", *list(level_labels.values())[1:]])
    scale.set_label("Raw A.10 cycles", labelpad=8)

    levels = [value for value in CYCLE_LEVELS if cycles.min() < value < cycles.max()]
    contours = ax.contour(frequencies, winds, cycles, levels=levels,
                          colors=["white"], linestyles=":", linewidths=1.25, zorder=4)
    contours.set_path_effects([patheffects.withStroke(linewidth=2.1, foreground=ink)])
    # Label the long branch once per decade. Stagger labels across the plot
    # to keep them clear of the axes and of each other.
    positions = []
    for segments, target_hz in zip(contours.allsegs, np.linspace(27, 12, len(levels))):
        branch = max(segments, key=len)
        index = np.argmin(abs(branch[:, 0] - target_hz))
        positions.append(tuple(branch[index]))
    labels = ax.clabel(contours, fmt=level_labels, colors=ink, fontsize=8.5,
                       inline=False, rightside_up=True, manual=positions)
    for label in labels:
        label.set_bbox(dict(fc="white", ec="none", alpha=0.88, pad=1.1))
        label.set_zorder(6)

    legend_items = [
        Line2D([], [], color=ink, ls=":", lw=1.8, label="Cycle contours"),
        Patch(facecolor=screened_colour, label="Screened by A.1"),
    ]
    fig.legend(handles=legend_items, loc="center left", bbox_to_anchor=(0.105, 0.248),
               frameon=False, ncol=2, fontsize=9)

    marker, = ax.plot([], [], "o", ms=9, color="#F8A446", markeredgecolor=ink,
                      markeredgewidth=1.3, zorder=5)
    ax.set(xlim=FREQUENCY_RANGE_HZ, ylim=WIND_RANGE_MPS,
           xlabel="Natural frequency [Hz]", ylabel="Characteristic mean wind speed [m/s]")

    frequency = Slider(fig.add_axes([0.30, 0.159, 0.43, 0.03]), "Frequency [Hz]",
                       *FREQUENCY_RANGE_HZ, valinit=START_FREQUENCY_HZ, valfmt="%.2f",
                       color=blue, track_color="#DFE7EB")
    wind = Slider(fig.add_axes([0.30, 0.091, 0.43, 0.03]), "Mean wind $v_m$ [m/s]",
                  *WIND_RANGE_MPS, valinit=START_WIND_MPS, valstep=0.1, valfmt="%.1f",
                  color=blue, track_color="#DFE7EB")

    reset = Button(fig.add_axes([0.83, 0.104, 0.075, 0.06]), "Reset",
                   color="#EDF5F8", hovercolor="#D9EDF4")

    def update(_):
        result = evaluate(frequency.val, wind.val)
        marker.set_data([frequency.val], [wind.val])
        marker.set_markerfacecolor("white" if result.screened else "#F8A446")
        if result.screened:
            summary = "Screened by A.1"
        else:
            count = raw_cycles(frequency.val, result.ratio, BANDWIDTH)
            summary = f"{scientific_count(count)} cycles"
            if count < RECOMMENDED_MINIMUM:
                summary = f"{scientific_count(count)} raw → {scientific_count(RECOMMENDED_MINIMUM)} minimum"
        readout.set_text(
            f"Selected {frequency.val:.2f} Hz and {wind.val:.1f} m/s     |     "
            f"Critical wind {result.vcrit_mps:.2f} m/s     v₀ {result.v0_mps:.2f} m/s\n{summary}"
        )
        fig.canvas.draw_idle()

    def reset_values(_):
        frequency.reset()
        wind.reset()

    frequency.on_changed(update)
    wind.on_changed(update)
    reset.on_clicked(reset_values)
    update(None)
    return fig, frequency, wind, reset


if __name__ == "__main__":
    figure, frequency_slider, wind_slider, reset_button = build_plot()
    plt.show()
