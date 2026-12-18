import json
from pathlib import Path

import numpy as np
import pytest

from simple_scenario import CR_AVAILABLE, EgoConfiguration, Scenario, Vehicle
from simple_scenario.road import (
    ArcSegment,
    ClothoidSegment,
    StraightSegment,
    SyntheticRoad,
)

pytestmark = pytest.mark.skipif(
    not CR_AVAILABLE, reason="commonroad extra is not installed"
)


class TestCommonroadInterface:
    DATA_DIR = Path(__file__).parent / "assets"

    def _load_config(self, name: str) -> dict:
        with (self.DATA_DIR / name).open() as f:
            return json.load(f)

    def test_speed_limit(self):
        config = self._load_config("a_example.json")
        cr_interface = Scenario.from_config(config).get_cr_interface()

        assert cr_interface.speed_limit_kph == config["road"]["speed_limit"]

    def test_frenet_frame_on_curve(self):
        """The coordinates must not depend on the defaults of the CR version."""
        cr_interface = Scenario.from_x(
            self.DATA_DIR / "scenario_standstill.json"
        ).get_cr_interface()
        wrapper = cr_interface.lanelet_network_wrapper

        for s, t in [(0.3, 0.0), (5.0, 6.0), (400.0, -5.5), (900.0, 1.2)]:
            xy = wrapper.from_ref_frenet_to_cart(s, t)
            assert np.allclose(
                wrapper.from_cart_to_ref_frenet(*xy), (s, t), rtol=0, atol=0.011
            )

    def test_xml_keeps_special_characters_in_file_name(self, tmp_path):
        """CR removes special characters from the id, but the files must stay distinguishable."""
        config = self._load_config("a_example.json")
        for scenario_id in ("a_1", "a1"):
            config["scenario_id"] = scenario_id
            Scenario.from_config(config).save(tmp_path, mode="cr")

        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "ZAM_a1-0_0_T-0.xml",
            "ZAM_a_1-0_0_T-0.xml",
        ]

    def test_xml_round_trip(self, tmp_path):
        config = self._load_config("a_example.json")
        Scenario.from_config(config).save(tmp_path, mode="cr")

        loaded = Scenario.from_cr_xml(tmp_path / "ZAM_a_example-0_0_T-0.xml")

        assert loaded.id == "ZAM_aexample-1_1_T-1"
        assert loaded.road.speed_limit == config["road"]["speed_limit"]
        assert np.isclose(
            loaded.ego_configuration.v0, config["ego_configuration"]["v0"]
        )
        assert len(loaded.vehicles) == len(config["vehicles"])

    def test_legacy_xml_keeps_id(self, tmp_path):
        legacy_id = "ZAM_ValidationScenario+No+PaperScenario1-0_0_T-0"
        scenario = Scenario.from_cr_xml(self.DATA_DIR / f"{legacy_id}.xml")
        assert scenario.id == legacy_id

        scenario.save(tmp_path, mode="cr")
        assert (tmp_path / f"{legacy_id}.xml").exists()

    def test_ego_without_v0(self, tmp_path):
        config = self._load_config("a_example.json")
        del config["ego_configuration"]["v0"]
        scenario = Scenario.from_config(config)

        assert scenario.is_feasible()
        assert (
            scenario.get_cr_interface().planning_problem.initial_state.velocity is None
        )
        with pytest.raises(ValueError, match="needs v0"):
            scenario.save(tmp_path, mode="cr")

    def test_lanelet_assignments(self):
        """While changing lanes, the shape covers two lanelets, but the center only one."""
        config = self._load_config("a_example.json")
        config["vehicles"] = [
            {
                "vehicle_id": 0,
                "start_lanelet_id": 1001,
                "start_s": 150,
                "start_t": 0,
                "v0": 20.0,
                "lc_direction": 1,
                "lc_delay": 1,
                "lc_duration": 4,
            }
        ]
        cr_interface = Scenario.from_config(config).get_cr_interface()

        prediction = cr_interface.scenario.dynamic_obstacles[0].prediction

        step = 27
        assert prediction.center_lanelet_assignment[step] == {1001}
        assert prediction.shape_lanelet_assignment[step] == {1001, 1002}


def create_scenario(*, road=None, vehicles=None, ego_configuration=None, **kwargs):
    ego_configuration = ego_configuration or EgoConfiguration(
        start_lanelet_id=1000,
        start_s=10,
        start_t=0,
        v0=20,
        target_lanelet_id=1001,
        target_s=400,
        target_t=0,
    )
    return Scenario(
        "test",
        road or SyntheticRoad(3, 3.75, [StraightSegment(500)], 120),
        ego_configuration,
        vehicles or [create_vehicle(7)],
        duration=4,
        **kwargs,
    )


def create_vehicle(vehicle_id, start_s=50, **kwargs):
    return Vehicle(
        vehicle_id, start_lanelet_id=1001, start_s=start_s, start_t=0, v0=20, **kwargs
    )


class TestWriteScenario:
    @pytest.mark.parametrize(
        "segments",
        [
            [StraightSegment(500, heading=0.3)],
            [StraightSegment(100), ClothoidSegment(3), ArcSegment(500, 300)],
        ],
        ids=["straight", "curve"],
    )
    def test_goal_region_is_at_the_target(self, segments):
        scenario = create_scenario(road=SyntheticRoad(3, 3.75, segments))
        ego = scenario.ego_configuration

        goal = scenario.get_cr_interface().planning_problem.goal.state_list[0].position

        # The goal region covers the whole road, so only compare the position along the road
        offset = goal.center - np.array([ego.target.x, ego.target.y])
        along_road = np.array([np.cos(goal.orientation), np.sin(goal.orientation)])
        assert offset @ along_road == pytest.approx(0, abs=0.02)
        assert np.linalg.norm(offset) < 3.75

    @pytest.mark.parametrize(("target_s", "goal_s"), [(0, 0), (500, 500), (505, 500)])
    def test_goal_region_at_the_ends_of_the_road(self, target_s, goal_s):
        """This used to abort the whole Python process."""
        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000, start_s=0, start_t=0, target_s=target_s, target_t=0
        )
        scenario = create_scenario(ego_configuration=ego_configuration)
        goal = scenario.get_cr_interface().planning_problem.goal.state_list[0].position
        assert goal.center == pytest.approx([goal_s, -1.5 * 3.75])

    def test_obstacles_have_the_order_of_the_vehicles(self):
        """simple-simulation relies on it, because the ids of the obstacles are different."""
        vehicles = [
            create_vehicle(i, start_s=s) for i, s in ((9, 50), (3, 150), (5, 100))
        ]
        obstacles = (
            create_scenario(vehicles=vehicles)
            .get_cr_interface()
            .scenario.dynamic_obstacles
        )

        assert [o.initial_state.position[0] for o in obstacles] == [50, 150, 100]

    def test_vehicle_with_a_single_time_step(self, tmp_path):
        vehicles = [create_vehicle(7, duration=0.1), create_vehicle(8, start_s=100)]
        scenario = create_scenario(vehicles=vehicles)

        obstacles = scenario.get_cr_interface().scenario.dynamic_obstacles
        assert obstacles[0].prediction is None
        assert obstacles[1].prediction is not None
        assert scenario.is_feasible()
        # The file writer checks the xml schema
        scenario.get_cr_interface().to_xml(tmp_path)

    def test_vehicle_without_trajectory(self):
        scenario = create_scenario(vehicles=[create_vehicle(7, duration=0)])
        with pytest.raises(ValueError, match="Vehicle 7 has no trajectory"):
            scenario.get_cr_interface()

    def test_mapped_road_is_not_supported(self):
        config_file = Path(__file__).parent / "assets/synthetic-curve/lane_change.json"
        scenario = Scenario.from_config_file(config_file)
        with pytest.raises(NotImplementedError, match="MappedRoad"):
            scenario.get_cr_interface()


class TestReadScenario:
    @staticmethod
    def _round_trip(scenario, directory):
        return Scenario.from_cr_xml(scenario.get_cr_interface().to_xml(directory))

    @pytest.mark.parametrize("heading", [0, 0.3, -2.5])
    def test_road_and_ego(self, tmp_path, heading):
        road = SyntheticRoad(
            3, 3.75, [StraightSegment(500, heading=heading)], 120, x0=100, y0=50
        )
        scenario = create_scenario(road=road)
        loaded = self._round_trip(scenario, tmp_path)

        assert loaded.road.n_lanes == 3
        assert loaded.road.lane_width == pytest.approx(3.75, abs=1e-3)
        assert loaded.road.speed_limit == 120
        assert loaded.road.ref_line[[0, -1]] == pytest.approx(
            road.ref_line[[0, -1]], abs=0.01
        )

        ego, loaded_ego = scenario.ego_configuration, loaded.ego_configuration
        assert loaded_ego.start.lanelet_id == ego.start.lanelet_id
        assert loaded_ego.v0 == pytest.approx(ego.v0)
        assert loaded_ego.start.s == pytest.approx(ego.start.s, abs=0.02)
        assert loaded_ego.start.t == pytest.approx(ego.start.t, abs=0.02)
        # CommonRoad does not know the target lane, so the lane of the ego is used
        assert loaded_ego.target.lanelet_id == ego.start.lanelet_id
        assert loaded_ego.target.s == pytest.approx(ego.target.s, abs=0.02)
        assert loaded_ego.target.t == 0

    def test_vehicles(self, tmp_path):
        vehicles = [
            create_vehicle(1, a0=-2),
            create_vehicle(2, 100, vehicle_type_name="custom", length=12, width=2.5),
            create_vehicle(3, 150, vehicle_type_name="van"),
            create_vehicle(4, 200, duration=2),
        ]
        scenario = create_scenario(vehicles=vehicles)
        loaded = self._round_trip(scenario, tmp_path)

        assert loaded.duration == scenario.duration
        assert [v.vehicle_type_name for v in loaded.vehicles] == [
            "medium",
            "custom",
            "van",
            "medium",
        ]
        for vehicle, loaded_vehicle in zip(
            scenario.vehicles, loaded.vehicles, strict=True
        ):
            assert loaded_vehicle.length == pytest.approx(vehicle.length, abs=1e-3)
            assert loaded_vehicle.width == pytest.approx(vehicle.width, abs=1e-3)
            for name in ("x", "y", "heading", "v", "a"):
                assert getattr(loaded_vehicle, name) == pytest.approx(
                    getattr(vehicle, name), abs=2e-3, nan_ok=True
                )

    def test_curved_road_is_not_supported(self, tmp_path):
        road = SyntheticRoad(
            1, 3.75, [StraightSegment(100), ClothoidSegment(3), ArcSegment(500, 300)]
        )
        vehicle = Vehicle(7, start_lanelet_id=1000, start_s=50, start_t=0, v0=20)
        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000,
            start_s=10,
            start_t=0,
            v0=20,
            target_s=400,
            target_t=0,
        )
        scenario = Scenario("test", road, ego_configuration, [vehicle], duration=4)

        with pytest.raises(NotImplementedError, match="straight roads"):
            self._round_trip(scenario, tmp_path)
