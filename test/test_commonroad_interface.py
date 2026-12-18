import json
from pathlib import Path

import numpy as np
import pytest

from simple_scenario import CR_AVAILABLE, Scenario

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
