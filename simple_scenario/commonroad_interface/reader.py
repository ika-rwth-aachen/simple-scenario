from __future__ import annotations

import numpy as np

from lxml import etree
from typing import TYPE_CHECKING

from commonroad.common.file_reader import CommonRoadFileReader

from ..ego_configuration import EgoConfiguration
from ..lanelet_network_wrapper import LaneletNetworkWrapper
from ..road import StraightSegment, SyntheticRoad
from ..vehicle import Vehicle

if TYPE_CHECKING:
    from pathlib import Path


def read_cr_xml(cr_xml_path: Path) -> dict:
    """
    Read a CR xml file and return the arguments to create a Scenario from it.
    """

    # Load file
    scenario, planning_problem_set = CommonRoadFileReader(str(cr_xml_path)).open()
    # CR changes ids that do not follow its naming scheme, so take the original one
    scenario_id = etree.parse(str(cr_xml_path)).getroot().get("benchmarkID")

    # Extract planning problem
    planning_problems = list(planning_problem_set.planning_problem_dict.values())
    if len(planning_problems) != 1:
        msg = "Need exactly one planning problem"
        raise Exception(msg)
    planning_problem = planning_problems[0]

    # Road
    lanelet_network_wrapper = LaneletNetworkWrapper(scenario.lanelet_network)

    n_lanes = len(lanelet_network_wrapper.lanelet_list)
    # Check that is it a straight road
    road_lengths = [
        lanelet.distance[-1] - lanelet.distance[0]
        for lanelet in lanelet_network_wrapper.lanelet_list
    ]
    is_straight_road = all(road_lengths == road_lengths[0])
    if not is_straight_road:
        msg = "Can only handle straight roads atm."
        raise NotImplementedError(msg)
    road_length = road_lengths[0]

    lane_widths = []
    for lanelet in lanelet_network_wrapper.lanelet_list:
        diff = lanelet.left_vertices - lanelet.right_vertices
        dist = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)
        if not np.all(dist == dist[0]):
            msg = "All lanes must have the same lane width throughout the lane."
            raise NotImplementedError(msg)

        lane_widths.append(dist[0])

    if not all(lane_widths == lane_widths[0]):
        msg = "All lanes must have the same lane width"
        raise NotImplementedError(msg)
    lane_width = lane_widths[0]

    speed_limits = []
    for lanelet in lanelet_network_wrapper.lanelet_list:
        centerline = lanelet_network_wrapper.get_llt_centerline(lanelet.lanelet_id)
        speed_limit = lanelet_network_wrapper.get_speed_limit_by_pos(
            centerline[0, 0], centerline[0, 1]
        )
        speed_limits.append(speed_limit)

    if not np.all(np.isclose(speed_limits, speed_limits[0])):
        msg = "The speed limit must be the same on all lanes"
        raise NotImplementedError(msg)
    speed_limit = speed_limits[0]

    # Starting position
    p0 = lanelet_network_wrapper.lanelet_list[-1].left_vertices[0]

    # Ego configuration
    ego_initial_pos_cart = planning_problem.initial_state.position
    ego_initial_lanelet_id = lanelet_network_wrapper.find_lanelet_id_by_position(
        *ego_initial_pos_cart
    )
    ego_initial_pos_frenet = lanelet_network_wrapper.from_cart_to_llt_frenet(
        ego_initial_lanelet_id, *ego_initial_pos_cart
    )
    # Extract goal region
    if len(planning_problem.goal.state_list) != 1:
        msg = "Planning problem must contain exactly one goal region."
        raise NotImplementedError(msg)
    goal_region = planning_problem.goal.state_list[0]
    # Assumption: A slim rectangle spanning over all lanes of the road at some s
    goal_region_center_x, goal_region_center_y = np.mean(
        goal_region.position.vertices, axis=0
    )
    goal_region_center_s, goal_region_center_t = (
        lanelet_network_wrapper.from_cart_to_ref_frenet(
            goal_region_center_x, goal_region_center_y
        )
    )

    ego_configuration = EgoConfiguration(
        start_lanelet_id=ego_initial_lanelet_id,
        start_s=ego_initial_pos_frenet[0],
        start_t=ego_initial_pos_frenet[1],
        v0=planning_problem.initial_state.velocity,
        target_s=goal_region_center_s,
        target_t=goal_region_center_t,
    )

    road = SyntheticRoad(
        n_lanes,
        lane_width,
        [StraightSegment(road_length)],
        speed_limit,
        x0=p0[0],
        y0=p0[1],
    )

    # Vehicles
    if len(scenario.obstacles) == 0:
        msg = "There must be at least one vehicle."
        raise NotImplementedError(msg)

    durations = []
    vehicles = []
    for obstacle in scenario.obstacles:
        # Caution: Initial state is separate from rest of trajectory
        all_states = [
            obstacle.initial_state,
            *obstacle.prediction.trajectory.state_list,
        ]
        n_states = len(all_states)
        durations.append(n_states)

        all_x = [obstacle.initial_state.position[0]]
        all_y = [obstacle.initial_state.position[1]]
        all_heading = [obstacle.initial_state.orientation]
        all_v = [obstacle.initial_state.velocity]

        for state in obstacle.prediction.trajectory.state_list:
            all_x.append(state.position[0])
            all_y.append(state.position[1])
            all_heading.append(state.orientation)
            all_v.append(state.velocity)

        all_x = np.array(all_x)
        all_y = np.array(all_y)
        all_heading = np.array(all_heading)
        all_v = np.array(all_v)

        # Calculate acceleration
        all_a = np.diff(all_v)
        all_a = np.append(all_a, all_a[-1])

        vehicle = Vehicle.from_data(
            vehicle_id=obstacle.obstacle_id,
            x=all_x,
            y=all_y,
            heading=all_heading,
            v=all_v,
            a=all_a,
        )

        vehicles.append(vehicle)

    if len(durations) > 1 and not np.all(np.array(durations) == durations[0]):
        msg = "All vehicles must have the same amount of states."
        raise NotImplementedError(msg)
    duration_steps = durations[0]

    dt = scenario.dt
    duration = duration_steps * dt

    return {
        "scenario_id": scenario_id,
        "road": road,
        "ego_configuration": ego_configuration,
        "vehicles": vehicles,
        "duration": duration,
        "dt": dt,
    }
