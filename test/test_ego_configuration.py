from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pytest

from simple_scenario import EgoConfiguration
from simple_scenario.rendering import create_scenario_plot_ax
from simple_scenario.road import SyntheticRoad, StraightSegment


class TestEgoConfiguration:
    RESULT_DIR = Path(__file__).parent / "results" / "test_ego_configuration"
    RESULT_DIR.mkdir(exist_ok=True)

    def test_ego_configuration(self):
        result_dir = self.RESULT_DIR / "test_ego_configuration"
        result_dir.mkdir(exist_ok=True)

        road = SyntheticRoad(3, 3.75, [StraightSegment(200)])

        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000,
            start_s=50,
            start_t=0,
            v0=27.78,
            target_s=150,
            target_t=0,
        )

        ego_configuration.compile(road)

        ego_configuration.render(result_dir, "ego_configuration")
        ego_configuration.render(result_dir, "ego_configuration_clean", clean=True)

        with create_scenario_plot_ax(result_dir, "ego_configration_on_road") as ax:
            road.render(ax)
            ego_configuration.render(ax)

    def test_ego_configuration_target_xy(self):
        result_dir = self.RESULT_DIR / "test_ego_configuration_target_xy"
        result_dir.mkdir(exist_ok=True)

        road = SyntheticRoad(3, 3.75, [StraightSegment(200)])

        target_lanelet_id = 1000
        target_s = 150
        target_t = 0.0
        target_x, target_y = road.from_frenet_to_cart(
            road.lanelet_map.laneletLayer[target_lanelet_id].centerline,
            target_s,
            target_t,
        )

        ego_configuration = EgoConfiguration(
            start_lanelet_id=target_lanelet_id,
            start_s=50,
            start_t=0,
            v0=27.78,
            target_s=None,
            target_t=None,
            target_lanelet_id=None,
            target_x=target_x,
            target_y=target_y,
        )

        ego_configuration.compile(road)

        assert ego_configuration.target.lanelet_id == target_lanelet_id
        assert np.isclose(ego_configuration.target.s, target_s)
        assert np.isclose(ego_configuration.target.t, target_t)
        assert np.isclose(ego_configuration.route_length, target_s - 50)

        with create_scenario_plot_ax(
            result_dir, "ego_configration_on_road_clean", clean=True
        ) as ax:
            road.render(ax)
            ego_configuration.render(ax)

    @pytest.mark.parametrize("missing", ["start_s", "start_t", "target_s", "target_t"])
    def test_incomplete_position(self, missing):
        position = {"start_s": 50, "start_t": 0, "target_s": 150, "target_t": 0}
        del position[missing]
        ego_configuration = EgoConfiguration(start_lanelet_id=1000, **position)

        with pytest.raises(ValueError, match=f"{missing} is missing"):
            ego_configuration.compile(SyntheticRoad(3, 3.75, [StraightSegment(200)]))

    def test_given_values_replace_those_of_the_vehicle_type(self):
        default = EgoConfiguration(vehicle_type_name="van")
        ego_configuration = EgoConfiguration(
            vehicle_type_name="van", length=6, a_lon_min=-5
        )

        assert ego_configuration.length == 6
        assert ego_configuration.a_lon_min == -5
        assert ego_configuration.width == default.width
        assert ego_configuration.v_lon_max == default.v_lon_max
        assert ego_configuration.a_lon_max == default.a_lon_max

    def test_positions_after_compile(self):
        ego_configuration = EgoConfiguration(1000, 50, 0, target_s=150, target_t=0)

        for name in ("start", "target"):
            with pytest.raises(Exception, match=r"call \.compile\(\)"):
                getattr(ego_configuration, name)

        ego_configuration.compile(SyntheticRoad(3, 3.75, [StraightSegment(200)]))

        start, target = ego_configuration.start, ego_configuration.target
        assert (start.lanelet_id, start.s, start.t) == (1000, 50, 0)
        assert start.x == pytest.approx(50)
        # Without a target lanelet, the target is on the lanelet of the start
        assert target.lanelet_id == 1000
        assert target.x == pytest.approx(150)

    def test_legend_has_each_label_once(self):
        ego_configuration = EgoConfiguration(1000, 50, 0, target_s=150, target_t=0)
        ego_configuration.compile(SyntheticRoad(3, 3.75, [StraightSegment(200)]))
        figure, ax = plt.subplots()

        ego_configuration.render(ax)

        _, labels = ax.get_legend_handles_labels()
        plt.close(figure)
        assert sorted(labels) == ["Ego start", "Ego target"]


if __name__ == "__main__":
    tester = TestEgoConfiguration()
    tester.test_ego_configuration()
