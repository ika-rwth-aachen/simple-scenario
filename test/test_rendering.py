import matplotlib.pyplot as plt
import pytest

from simple_scenario.rendering import (
    create_scenario_plot_ax,
    get_rcParams,
    place_legend_below,
)


@pytest.fixture
def ax():
    figure, ax = plt.subplots(dpi=100)
    yield ax
    plt.close(figure)


def _plot(ax, n_labels: int, xlim: float, ylim: float) -> None:
    for i in range(n_labels):
        ax.plot([0, xlim], [0, ylim], label=f"Vehicle {i}")
    ax.set(xlim=(0, xlim), ylim=(0, ylim), aspect="equal", xlabel="X position in m")
    ax.legend()


class TestPlaceLegendBelow:
    @pytest.mark.parametrize("n_labels", [1, 5, 40])
    @pytest.mark.parametrize(
        ("xlim", "ylim"), [(500, 20), (100, 100), (20, 500)], ids=["x", "xy", "y"]
    )
    def test_legend_is_visible_and_covers_nothing(self, ax, n_labels, xlim, ylim):
        with plt.rc_context(get_rcParams(dpi=100)):
            _plot(ax, n_labels, xlim, ylim)
            place_legend_below(ax)
            ax.figure.canvas.draw()

        legend = ax.get_legend()
        box = legend.get_window_extent()
        figure_box = ax.figure.bbox
        assert len(legend.get_texts()) == n_labels
        assert box.y1 <= ax.xaxis.get_tightbbox().y0
        assert figure_box.x0 <= box.x0
        assert box.x1 <= figure_box.x1
        assert figure_box.y0 <= box.y0
        assert ax.bbox.height > 0

    def test_no_legend(self, ax):
        place_legend_below(ax)

        assert ax.get_legend() is None

    @pytest.mark.parametrize("clean", [False, True])
    def test_legend_of_image(self, tmp_path, clean):
        with create_scenario_plot_ax(tmp_path, "plot", dpi=50, clean=clean) as ax:
            _plot(ax, 3, 500, 20)

        assert (ax.get_legend() is None) == clean
        if not clean:
            assert ax.get_legend().get_window_extent().y1 <= ax.bbox.y0


def test_sizes_do_not_depend_on_dpi():
    assert get_rcParams(dpi=200) == get_rcParams(dpi=600)


def test_lines_are_visible_with_low_dpi():
    """Lines are at least 1 px wide."""
    assert get_rcParams(dpi=36)["lines.linewidth"] == 2
