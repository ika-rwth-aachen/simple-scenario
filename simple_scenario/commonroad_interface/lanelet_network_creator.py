import numpy as np

from commonroad.scenario.lanelet import (
    LaneletNetwork,
    Lanelet,
    LaneletType,
    LineMarking,
)
from commonroad.scenario.traffic_sign import (
    TrafficSign,
    TrafficSignElement,
    TrafficSignIDZamunda,
)

from ..road.synthetic_road import SyntheticRoad


class LaneletNetworkCreator:
    def __init__(self, road: SyntheticRoad) -> None:
        self._lanelet_network = self._create_lanelet_network(road)

    @property
    def lanelet_network(self) -> LaneletNetwork:
        return self._lanelet_network

    def _create_lanelet_network(self, road: SyntheticRoad) -> LaneletNetwork:
        """
        Generate CR-LaneletNetwork from Road object
        """

        lanes = road.lanes
        lanelet_ids = [lane.lanelet_id for lane in lanes]

        # (Virtual) speed limit sign, valid for all lanelets
        speed_limit_traffic_sign = TrafficSign(
            max(lanelet_ids) + 100,
            [
                TrafficSignElement(
                    TrafficSignIDZamunda["MAX_SPEED"], [str(road.speed_limit)]
                )
            ],
            {lanelet_ids[0]},
            position=np.array([0, 0]),
            virtual=True,
        )

        def get_marking(neighbor_lanelet_id: int | None) -> LineMarking:
            return (
                LineMarking.SOLID if neighbor_lanelet_id is None else LineMarking.DASHED
            )

        lanelet_list = [
            Lanelet(
                lane.left_line,
                lane.center_line,
                lane.right_line,
                lane.lanelet_id,
                adjacent_left=lane.left_lanelet_id,
                adjacent_left_same_direction=lane.left_lanelet_id is not None,
                adjacent_right=lane.right_lanelet_id,
                adjacent_right_same_direction=lane.right_lanelet_id is not None,
                line_marking_left_vertices=get_marking(lane.left_lanelet_id),
                line_marking_right_vertices=get_marking(lane.right_lanelet_id),
                lanelet_type={LaneletType.HIGHWAY},
                traffic_signs={speed_limit_traffic_sign.traffic_sign_id},
            )
            for lane in lanes
        ]

        # cleanup_ids would remove the references to the traffic sign, because it is added afterwards
        lanelet_network = LaneletNetwork.create_from_lanelet_list(
            lanelet_list, cleanup_ids=False
        )
        lanelet_network.add_traffic_sign(speed_limit_traffic_sign, set(lanelet_ids))

        return lanelet_network
