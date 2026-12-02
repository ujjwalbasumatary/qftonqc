"""Draw the published Schwinger two-meson comparison from its measured profiles."""

import argparse
import csv
from dataclasses import dataclass
import gzip
import math
from pathlib import Path
import sys
import tomllib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ising-collision"))
from plot_overlaps import apply_style, export


EPSILONS = (0.04, 0.07)
COLORS = ("#0072B2", "#D55E00")
LABELS = (r"Electric field $E_T/e$", r"Entropy $S$ (nats)")


@dataclass
class History:
    times: np.ndarray
    positions: tuple
    values: tuple
    status: str


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def profiles(path, coordinate, observable, start, count):
    """Read a complete ordered space-time grid from the compressed solver output."""
    times, values = [], []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            t, x, value = float(row["time"]), int(row[coordinate]), float(row[observable])
            if x != start + i % count or not (math.isfinite(t) and math.isfinite(value)):
                raise ValueError(f"Invalid sample in {path} at t={t}, {coordinate}={x}")
            if i % count == 0:
                if times and t <= times[-1]:
                    raise ValueError(f"Unordered time at {t} in {path}")
                times.append(t)
                values.append([])
            if t != times[-1]:
                raise ValueError(f"Incomplete grid at {t} in {path}")
            values[-1].append(value)
    if not times or len(values[-1]) != count:
        raise ValueError(f"Incomplete final profile in {path}")
    return np.asarray(times), np.asarray(values)


def load_history(case, epsilon):
    settings = read_toml(case / "run-settings.toml")
    final = read_toml(case / "completion.toml")
    length = settings["length"]
    if not math.isclose(math.pi - settings["model"]["theta"], epsilon, abs_tol=1e-10):
        raise ValueError(f"Unexpected theta in {case}")
    tf, field = profiles(case / "field.csv.gz", "site", "electric_field_over_e", 1, length)
    ts, entropy = profiles(case / "entropy.csv.gz", "bond_after_site", "entropy", 0, length + 1)
    if (not np.array_equal(tf, ts) or tf[0] != 0 or final["stopped_after_checkpoint"]
            or not math.isclose(tf[-1], final["actual_final_time"])
            or not math.isclose(tf[-1], settings["final_time"])):
        raise ValueError(f"Incomplete or inconsistent histories in {case}")
    center = sum(settings["centres"]) / 2
    return History(tf, (np.arange(1, length + 1) - center, np.arange(length + 1) + 0.5 - center),
                   (field, entropy), f"complete to t={tf[-1]:g}")


def center_trace(positions, profiles):
    """Interpolate adjacent site or cut values only when zero lies between them."""
    return np.array([np.interp(0., positions, profile) for profile in profiles])


def draw(histories, output, initial=False):
    available = [h for h in histories if h is not None]
    last = max(h.times[-1] for h in available)
    if initial or last == 0:
        fig, axes = plt.subplots(2, 1, figsize=(5.1, 3.4), sharex=True, layout="constrained")
        for row, ax in enumerate(axes):
            for h, eps, color in zip(histories, EPSILONS, COLORS):
                if h is not None:
                    ax.plot(h.positions[row], h.values[row][0], color=color, label=rf"$\epsilon={eps:g}$")
            ax.set_ylabel(LABELS[row])
        axes[0].legend(ncol=2)
        axes[-1].set_xlabel(r"Position $x/a$ from the initial packet midpoint")
        fig.suptitle(r"Initial two-meson profiles at $t=0$")
        stem = "meson_initial_profiles"
    else:
        complete = all(h is not None and h.status.startswith("complete") for h in histories)
        fig = plt.figure(figsize=(5.8, 4.9), layout="constrained")
        grid = fig.add_gridspec(3, 3, width_ratios=(1, 1, .045))
        traces = grid[2, :].subgridspec(1, 2)
        xlow = min(h.positions[1][0] for h in available)
        xhigh = max(h.positions[1][-1] for h in available)
        for row in range(2):
            low = min(h.values[row].min() for h in available)
            high = max(h.values[row].max() for h in available)
            pad = 1e-6 * max(1, abs(low)) if low == high else 0
            norm = Normalize(low - pad, high + pad)
            cmap = "cividis" if row == 0 else "magma"
            trace = fig.add_subplot(traces[0, row])
            for col, (h, eps, color) in enumerate(zip(histories, EPSILONS, COLORS)):
                ax = fig.add_subplot(grid[row, col])
                if row == 0:
                    status = h.status if h else "awaiting measurements"
                    ax.set_title(rf"$\epsilon={eps:g}$" + ("" if complete else "\n" + status))
                if h is not None:
                    x, z = h.positions[row], h.values[row]
                    if len(h.times) == 1:
                        ax.scatter(x, np.zeros_like(x), c=z[0], norm=norm, cmap=cmap,
                                   s=6, marker="s", linewidths=0, clip_on=False)
                    else:
                        # Nearest-sample cells stop at the measured time endpoints.
                        te = np.r_[h.times[0], (h.times[:-1] + h.times[1:])/2, h.times[-1]]
                        xe = np.r_[x - .5, x[-1] + .5]
                        ax.pcolormesh(xe, te, z, cmap=cmap, norm=norm, shading="flat", rasterized=True)
                    trace.plot(h.times, center_trace(x, z), color=color, label=rf"$\epsilon={eps:g}$",
                               marker="o" if len(h.times) <= 6 else None, markersize=3)
                ax.set(xlim=(xlow, xhigh), ylim=(0, last))
                if complete:
                    ax.set_aspect("equal", adjustable="box")
                    ax.set_yticks(np.linspace(0, last, 4))
                if col == 0:
                    ax.set_ylabel(r"Time $t$")
                else:
                    ax.tick_params(labelleft=False)
                if row == 0:
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel(r"Position $x/a$")
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[row, 2]))
            bar.set_label(r"$E_T/e$" if row == 0 else r"$S$ (nats)")
            if complete:
                bar.ax.set_box_aspect((last / (xhigh - xlow)) / grid.get_width_ratios()[2])
            trace.set(xlim=(0, last), xlabel=r"Time $t$", ylabel=r"$E_T/e$" if row == 0 else r"$S$ (nats)",
                      title=r"Electric field at $x=0$" if row == 0 else r"Entropy at $x=0$")
            if row == 0:
                trace.legend()
        fig.supxlabel(r"$x=0$ is the initial packet midpoint. $S(0,t)$ averages the two adjacent cuts.", fontsize=8)
        stem = "meson_field_entropy_comparison"
    export(fig, stem, output, plt)
    return stem


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=Path("figures"))
    parser.add_argument("--initial-profiles", action="store_true", help="Also draw the two initial profiles.")
    args = parser.parse_args()
    cases = ("epsilon0p04", "epsilon0p07")
    histories = [load_history(here / case, eps) for case, eps in zip(cases, EPSILONS)]
    for eps, history in zip(EPSILONS, histories):
        print(f"epsilon={eps:g}: {len(history.times)} measured profiles through t={history.times[-1]:g}")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    apply_style(plt, use_tex=False)
    draw(histories, args.output_directory)
    if args.initial_profiles:
        draw(histories, args.output_directory, initial=True)


if __name__ == "__main__":
    main()
