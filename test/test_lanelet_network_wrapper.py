import numpy as np
import pytest

from pathlib import Path

from simple_scenario import CR_AVAILABLE
from simple_scenario.road import StraightSegment, SyntheticRoad

if CR_AVAILABLE:
    from commonroad.common.file_reader import CommonRoadFileReader

    from simple_scenario import LaneletNetworkWrapper
    from simple_scenario.commonroad_interface import LaneletNetworkCreator


@pytest.fixture
def dynamic_objects_dict() -> dict:
    return {
        "right_rear": {
            "x": 20.0,
            "y": -4.0,
        },
        "right_lead": {
            "x": 100.0,
            "y": -4.0,
        },
        "left_rear": {
            "x": 20.0,
            "y": -2.0,
        },
        "left_lead": {
            "x": 100.0,
            "y": -2.0,
        },
    }


class TestLaneletNetworkWrapper:
    DATA_DIR = Path(__file__).parent / "assets"
    RESULT_DIR = Path(__file__).parent / "results"

    @pytest.mark.skipif(not CR_AVAILABLE, reason="commonroad extra is not installed")
    def test_lanelet_network_wrapper(self, dynamic_objects_dict):
        xml = self.DATA_DIR / "ZAM_ValidationScenario+No+PaperScenario1-0_0_T-0.xml"

        scenario, _ = CommonRoadFileReader(str(xml)).open()

        lanelet_network_wrapper = LaneletNetworkWrapper(scenario.lanelet_network)

        assert lanelet_network_wrapper.lanelet_list

        assert lanelet_network_wrapper.from_ref_frenet_to_cart(0, 0)

        assert len(lanelet_network_wrapper.get_lanelet_dict()) == 2

        lanelet_network_wrapper.get_lanelet_by_id(1000)

        with pytest.raises(ValueError, match=r"Invalid llt_id: \d+"):
            lanelet_network_wrapper.get_lanelet_by_id(0)

        available_neighbour_lanes = (
            lanelet_network_wrapper.find_available_neighbour_lanes(1000)
        )
        assert available_neighbour_lanes.left_lane_available
        assert available_neighbour_lanes.left_lane_lanelet_id == 1001
        assert not available_neighbour_lanes.right_lane_available
        assert available_neighbour_lanes.right_lane_lanelet_id == -1

        ego_x = 50.0
        ego_y = -4.0
        surrounding_vehicles = lanelet_network_wrapper.find_surrounding_vehicles(
            ego_x, ego_y, dynamic_objects_dict
        )

        assert surrounding_vehicles.lead is not None
        assert surrounding_vehicles.left_lead is not None
        assert surrounding_vehicles.left_rear is not None
        assert surrounding_vehicles.right_lead is None
        assert surrounding_vehicles.right_rear is None

        with pytest.raises(ValueError, match="side must be left or right"):
            lanelet_network_wrapper._find_adjacent_vehicles(  # noqa: SLF001
                "hi", None, None, None, None
            )


@pytest.mark.skipif(not CR_AVAILABLE, reason="commonroad extra is not installed")
class TestLaneletNetworkWrapperOfSyntheticRoad:
    @pytest.fixture
    def wrapper(self):
        road = SyntheticRoad(2, 4, [StraightSegment(100, heading=0.3)], speed_limit=80)
        return LaneletNetworkWrapper(LaneletNetworkCreator(road).lanelet_network)

    def test_heading_along_llt(self, wrapper):
        """It used to work only after another conversion on the same lanelet."""
        heading = wrapper.heading_along_llt(1001, np.array([10.0, 50.0]))
        assert heading == pytest.approx([0.3, 0.3])

    def test_position_off_the_road(self, wrapper):
        with pytest.raises(ValueError, match=r"x: -50\.00, y: 20\.00"):
            wrapper.find_lanelet_id_by_position(-50, 20)

    def test_speed_limit(self, wrapper):
        assert wrapper.get_speed_limit_by_llt_id(1000) == 80
        with pytest.raises(ValueError, match="Invalid llt_id: 7"):
            wrapper.get_speed_limit_by_llt_id(7)
