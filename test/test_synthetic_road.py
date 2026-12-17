import json
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

from simple_scenario import Scenario
from simple_scenario.road import (
    PolylineSegment,
    SyntheticRoad,
    StraightSegment,
    ArcSegment,
    ClothoidSegment,
)


class TestSyntheticRoad:
    RESULT_DIR = Path(__file__).parent / "results" / "test_road"
    RESULT_DIR.mkdir(exist_ok=True)

    def test_straight_road(self):
        result_dir = self.RESULT_DIR / "test_straight_road"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(100)

        road = SyntheticRoad(3, 3.75, [straight_segment])

        plot_name = "short_road"

        road.render(result_dir, plot_name=f"{plot_name}_default")
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_verbose",
            use_lanelet=False,
            verbose=True,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_no-verbose",
            use_lanelet=False,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_no-verbose",
            use_lanelet=True,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_verbose",
            use_lanelet=True,
            verbose=True,
        )

        road.render_curvature(result_dir, plot_name=plot_name)
        road.render_heading(result_dir, plot_name=plot_name)

    def test_frenet_conversion_of_arrays(self):
        road = SyntheticRoad(1, 3.75, [StraightSegment(100, heading=np.pi / 4)])
        centerline = road.lanelet_map.laneletLayer[1000].centerline
        s = np.array([10.0, 20.0, 30.0])
        t = np.array([-1.0, 0.0, 1.0])

        x, y = road.from_frenet_to_cart(centerline, s, t)
        s_converted, t_converted = road.from_cart_to_frenet(centerline, x, y)

        assert np.allclose(s_converted, s)
        assert np.allclose(t_converted, t)

    def test_lanes(self):
        road = SyntheticRoad(3, 4, [StraightSegment(100)], x0=10, y0=20)

        assert road.width == 12
        assert [
            (
                lane.lanelet_id,
                lane.right_lanelet_id,
                lane.left_lanelet_id,
                lane.right_line[0, 1],
                lane.center_line[0, 1],
                lane.left_line[0, 1],
            )
            for lane in road.lanes
        ] == [
            (1000, None, 1001, 8, 10, 12),
            (1001, 1000, 1002, 12, 14, 16),
            (1002, 1001, None, 16, 18, 20),
        ]

    def test_config_of_polylines(self):
        """The keys of the offset lines become strings in json."""
        segment = PolylineSegment(
            ref_line=[[0, 100], [0, 0]],
            offset_lines={2.0: [[0, 100], [-2, -2]], 4.0: [[0, 100], [-4, -4]]},
        )
        road = SyntheticRoad(1, None, [segment])
        ego_configuration = {
            "start_lanelet_id": 1000,
            "start_s": 0,
            "start_t": 0,
            "target_s": 90,
            "target_t": 0,
        }
        config = {
            "scenario_id": "test",
            "road": road.config,
            "ego_configuration": ego_configuration,
            "duration": 1,
        }
        loaded = Scenario.from_config(json.loads(json.dumps(config))).road

        assert loaded.width == road.width == 4
        assert np.array_equal(loaded.lanes[0].center_line, road.lanes[0].center_line)

    def test_straight_road_at_angle(self):
        result_dir = self.RESULT_DIR / "test_straight_road_at_angle"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(100, heading=np.pi / 4)

        road = SyntheticRoad(3, 3.75, [straight_segment])

        plot_name = "short_road_at_angle"

        road.render(result_dir, plot_name=f"{plot_name}_default")
        road.render(result_dir, plot_name=f"{plot_name}_default_clean", clean=True)
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_verbose",
            use_lanelet=False,
            verbose=True,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_no-verbose",
            use_lanelet=False,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_no-verbose",
            use_lanelet=True,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_verbose",
            use_lanelet=True,
            verbose=True,
        )

        road.render_curvature(result_dir, plot_name=plot_name)
        road.render_heading(result_dir, plot_name=plot_name)

    def test_curved_road(self):
        result_dir = self.RESULT_DIR / "test_curved_road"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(100)
        clothoid_segment = ClothoidSegment(3)
        arc_segment = ArcSegment(1000)

        segments = [straight_segment, clothoid_segment, arc_segment]

        road = SyntheticRoad(2, 3.75, segments)

        plot_name = "curved_road"

        road.render(result_dir, plot_name=f"{plot_name}_default")
        road.render(result_dir, plot_name=f"{plot_name}_default_clean", clean=True)
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_verbose",
            use_lanelet=False,
            verbose=True,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_no-lanelet_no-verbose",
            use_lanelet=False,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_no-verbose",
            use_lanelet=True,
            verbose=False,
        )
        road.render(
            result_dir,
            plot_name=f"{plot_name}_lanelet_verbose",
            use_lanelet=True,
            verbose=True,
        )

        road.render_curvature(result_dir, plot_name=plot_name)
        road.render_heading(result_dir, plot_name=plot_name)

    def test_precise_plot(self):
        result_dir = self.RESULT_DIR / "test_precise_plot"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(1000)

        road = SyntheticRoad(3, 3.75, [straight_segment])

        plot_name = "long_road"

        # Render directly to file
        road.render(result_dir, plot_name=f"{plot_name}")
        road.render(result_dir, plot_name=f"{plot_name}_clean", clean=True)

        f, ax = plt.subplots()
        road.render(plot_dir_or_ax=ax)
        f.savefig(result_dir / "long_road_ax")

        road.render_curvature(result_dir, plot_name)
        road.render_heading(result_dir, plot_name)


if __name__ == "__main__":
    test_road = TestSyntheticRoad()
    test_road.test_curved_road()
