from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from contextlib import contextmanager
from pathlib import Path


def get_rcParams(dpi: int = 600, hide_ticks: bool = False) -> dict:  # noqa: N802
    # All sizes are given in points (1/72 inch), so that a plot looks the same with every dpi.
    # Lines are thin, because roads are long and narrow, but at least 1 px wide.
    linewidth = max(0.4, 72 / dpi)

    rcParams = {}  # noqa: N806
    rcParams["lines.linewidth"] = linewidth
    rcParams["lines.markersize"] = linewidth
    rcParams["patch.linewidth"] = linewidth
    rcParams["axes.linewidth"] = linewidth
    rcParams["xtick.major.width"] = linewidth
    rcParams["ytick.major.width"] = linewidth
    rcParams["font.size"] = 7

    rcParams["legend.frameon"] = False

    if hide_ticks:
        rcParams["axes.spines.left"] = False
        rcParams["axes.spines.right"] = False
        rcParams["axes.spines.bottom"] = False
        rcParams["axes.spines.top"] = False
        rcParams["xtick.bottom"] = False
        rcParams["ytick.left"] = False
        rcParams["xtick.labelbottom"] = False
        rcParams["ytick.labelleft"] = False

    return rcParams


def place_legend_below(ax: plt.Axes) -> None:
    """
    Move the legend of the ax below the ax, because it would cover the road inside of it.
    The legend gets as many columns as fit below the ax.
    """
    legend = ax.get_legend()
    if legend is None or not legend.get_texts():
        return

    figure = ax.figure
    renderer = figure.canvas.get_renderer()
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.get_texts()]
    title = legend.get_title().get_text() or None
    max_width = ax.get_position(original=True).width * figure.bbox.width

    # The number of columns cannot be changed afterwards
    for ncols in range(len(handles), 0, -1):
        legend = ax.legend(
            handles, labels, title=title, ncols=ncols, loc="upper center"
        )
        legend_size = legend.get_window_extent(renderer)
        if legend_size.width <= max_width:
            break

    # Height of the tick labels and the axis label
    ax.apply_aspect()
    xaxis_box = ax.xaxis.get_tightbbox(renderer)
    xaxis_height = max(0, ax.bbox.y0 - xaxis_box.y0) if xaxis_box else 0

    # Make room for the legend in the figure, but keep some for the ax
    padding = legend.borderaxespad * legend.get_texts()[0].get_fontsize()
    padding *= figure.dpi / 72
    bottom = (legend_size.height + 2 * padding + xaxis_height) / figure.bbox.height
    if bottom > figure.subplotpars.bottom:
        figure.subplots_adjust(bottom=min(bottom, 0.8 * figure.subplotpars.top))
        ax.apply_aspect()

    legend.set_bbox_to_anchor((0.5, -xaxis_height / ax.bbox.height), ax.transAxes)


@contextmanager
def create_plot_ax(
    plot_dir: str | Path, plot_name: str, dpi: int = 600, figw: int = 9, figh: int = 9
) -> plt.Axes:
    if not isinstance(plot_dir, Path | str):
        msg = "'plot_dir' must be str or Path"
        raise TypeError(msg)
    plot_dir = Path(plot_dir)
    if not plot_dir.exists():
        msg = "Given 'plot_dir' does not exist. Please create it first."
        raise FileNotFoundError(msg)

    with plt.style.context("default"):
        with mpl.rc_context():
            f, ax = plt.subplots(figsize=(figw, figh), dpi=dpi)

            try:
                yield ax
            finally:
                f.savefig(plot_dir / f"{plot_name}.png", bbox_inches="tight")
                plt.close(f)


@contextmanager
def create_scenario_plot_ax(
    plot_dir: str | Path,
    plot_name: str,
    dpi: int = 600,
    figw: int = 9,
    figh: int = 9,
    hide_ticks: bool = False,
    hide_legend: bool = False,
    hide_title: bool = False,
    hide_xlabel: bool = False,
    hide_ylabel: bool = False,
    hide_grid: bool = False,
    clean: bool = False,
) -> plt.Axes:
    if not isinstance(plot_dir, Path | str):
        msg = "'plot_dir' must be str or Path"
        raise TypeError(msg)
    plot_dir = Path(plot_dir)
    if not plot_dir.exists():
        msg = "Given 'plot_dir' does not exist. Please create it first."
        raise FileNotFoundError(msg)

    if clean:
        hide_ticks = True
        hide_legend = True
        hide_title = True
        hide_xlabel = True
        hide_ylabel = True
        hide_grid = True

    if plot_dir:
        if not isinstance(plot_dir, Path | str):
            msg = "'plot_dir' must be str or Path"
            raise TypeError(msg)
        plot_dir = Path(plot_dir)
        if not plot_dir.exists():
            msg = "Given 'plot_dir' does not exist. Please create it first."
            raise FileNotFoundError(msg)

    with plt.style.context("default"):
        with mpl.rc_context(get_rcParams(dpi=dpi, hide_ticks=hide_ticks)):
            f, ax = plt.subplots(figsize=(figw, figh), dpi=dpi)

            try:
                yield ax

            finally:
                if hide_legend and ax.get_legend():
                    ax.get_legend().remove()

                if hide_title:
                    ax.set_title("")

                if hide_xlabel:
                    ax.set_xlabel("")

                if hide_ylabel:
                    ax.set_ylabel("")

                if hide_grid:
                    ax.grid(False)

                ax.set_aspect("equal")
                place_legend_below(ax)

                # Save to file
                f.savefig(plot_dir / f"{plot_name}.png", bbox_inches="tight")
                plt.close(f)
