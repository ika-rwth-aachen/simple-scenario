from __future__ import annotations

import numpy as np

from loguru import logger
from lxml import etree
from typing import TYPE_CHECKING

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle

from ..ego_configuration import EgoConfiguration
from ..lanelet_network_wrapper import LaneletNetworkWrapper
from ..road import StraightSegment, SyntheticRoad
from ..vehicle import Vehicle

if TYPE_CHECKING:
    from commonroad.planning.planning_problem import PlanningProblem
    from pathlib import Path

# Coordinates in CR xml files are rounded
TOLERANCE = 1e-2


def read_cr_xml(cr_xml_path: Path) -> dict:
    """
    Read a CR xml file and return the arguments to create a Scenario from it.

    Only supports straight roads with parallel lanes, which are sorted from right to left.
    """
    cr_scenario, planning_problem_set = CommonRoadFileReader(str(cr_xml_path)).open()
    # CR changes ids that do not follow its naming scheme, so take the original one
    scenario_id = etree.parse(str(cr_xml_path)).getroot().get("benchmarkID")

    planning_problems = list(planning_problem_set.planning_problem_dict.values())
    if len(planning_problems) != 1:
        msg = "Need exactly one planning problem"
        raise NotImplementedError(msg)

    if len(cr_scenario.obstacles) == 0:
        msg = "There must be at least one vehicle."
        raise NotImplementedError(msg)

    lanelet_network_wrapper = LaneletNetworkWrapper(cr_scenario.lanelet_network)

    # Vehicles may appear later or disappear earlier
    obstacle_states = [_get_states(obstacle) for obstacle in cr_scenario.obstacles]
    n_steps = max(states[-1].time_step for states in obstacle_states) + 1

    return {
        "scenario_id": scenario_id,
        "road": _read_road(lanelet_network_wrapper),
        "ego_configuration": _read_ego_configuration(
            planning_problems[0], lanelet_network_wrapper
        ),
        "vehicles": [
            _read_vehicle(obstacle, states, n_steps, cr_scenario.dt)
            for obstacle, states in zip(
                cr_scenario.obstacles, obstacle_states, strict=True
            )
        ],
        "duration": n_steps * cr_scenario.dt,
        "dt": cr_scenario.dt,
    }


def _read_road(lanelet_network_wrapper: LaneletNetworkWrapper) -> SyntheticRoad:
    lanelets = lanelet_network_wrapper.lanelet_list

    if not all(
        _is_straight(line)
        for lanelet in lanelets
        for line in (lanelet.left_vertices, lanelet.right_vertices)
    ):
        msg = "Can only handle straight roads atm."
        raise NotImplementedError(msg)

    lane_widths = np.concatenate(
        [
            np.linalg.norm(lanelet.left_vertices - lanelet.right_vertices, axis=1)
            for lanelet in lanelets
        ]
    )
    if not np.allclose(lane_widths, lane_widths[0], rtol=0, atol=TOLERANCE):
        msg = "All lanes must have the same lane width throughout the lane."
        raise NotImplementedError(msg)

    speed_limits = [
        lanelet_network_wrapper.get_speed_limit_by_llt_id(lanelet.lanelet_id)
        for lanelet in lanelets
    ]
    if not np.allclose(speed_limits, speed_limits[0]):
        msg = "The speed limit must be the same on all lanes"
        raise NotImplementedError(msg)

    ref_line = lanelet_network_wrapper.ref_line
    start = ref_line[0]
    direction = ref_line[-1] - start

    lengths = [
        np.linalg.norm(lanelet.left_vertices[-1] - lanelet.left_vertices[0])
        for lanelet in lanelets
    ]
    if not np.allclose(lengths, lengths[0], rtol=0, atol=TOLERANCE):
        msg = "All lanes must have the same length."
        raise NotImplementedError(msg)

    # Without rounding, the road could get one sampling point more
    segment = StraightSegment(
        round(float(lengths[-1]), 2),
        heading=float(np.arctan2(direction[1], direction[0])),
    )

    return SyntheticRoad(
        len(lanelets),
        float(np.round(np.mean(lane_widths), 3)),
        [segment],
        speed_limits[0],
        x0=float(start[0]),
        y0=float(start[1]),
    )


def _is_straight(line: np.ndarray) -> bool:
    direction = (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
    offset = line - line[0]
    lateral_offset = direction[0] * offset[:, 1] - direction[1] * offset[:, 0]
    return np.all(np.abs(lateral_offset) < TOLERANCE)


def _read_ego_configuration(
    planning_problem: PlanningProblem, lanelet_network_wrapper: LaneletNetworkWrapper
) -> EgoConfiguration:
    goal_states = planning_problem.goal.state_list
    if len(goal_states) != 1:
        msg = "Planning problem must contain exactly one goal region."
        raise NotImplementedError(msg)

    initial_state = planning_problem.initial_state
    lanelet_id = lanelet_network_wrapper.find_lanelet_id_by_position(
        *initial_state.position
    )
    start_s, start_t = lanelet_network_wrapper.from_cart_to_llt_frenet(
        lanelet_id, *initial_state.position
    )

    # Assumption: A slim rectangle spanning over all lanes of the road at some s.
    # It does not tell the target lane, so the ego vehicle stays in its lane.
    goal_center = np.mean(goal_states[0].position.vertices, axis=0)
    target_s, _ = lanelet_network_wrapper.from_cart_to_llt_frenet(
        lanelet_id, *goal_center
    )

    return EgoConfiguration(
        start_lanelet_id=lanelet_id,
        start_s=start_s,
        start_t=start_t,
        v0=initial_state.velocity,
        target_s=target_s,
        target_t=0,
    )


def _get_states(obstacle: DynamicObstacle) -> list:
    if not isinstance(obstacle, DynamicObstacle) or not isinstance(
        obstacle.prediction, TrajectoryPrediction | None
    ):
        msg = f"Obstacle {obstacle.obstacle_id}: Can only handle dynamic obstacles with a trajectory."
        raise NotImplementedError(msg)

    # The initial state is separate from the rest of the trajectory
    if obstacle.prediction is None:
        return [obstacle.initial_state]
    return [obstacle.initial_state, *obstacle.prediction.trajectory.state_list]


def _read_vehicle(
    obstacle: DynamicObstacle, states: list, n_steps: int, dt: float
) -> Vehicle:
    time_steps = np.array([state.time_step for state in states])
    v = np.array([state.velocity for state in states])

    if len(states) > 1:
        a = np.diff(v) / (np.diff(time_steps) * dt)
        a = np.append(a, a[-1])
    else:
        a = np.zeros(1)

    def to_all_steps(values: list | np.ndarray) -> np.ndarray:
        values_of_all_steps = np.full(n_steps, np.nan)
        values_of_all_steps[time_steps] = values
        return values_of_all_steps

    return Vehicle.from_data(
        vehicle_id=obstacle.obstacle_id,
        x=to_all_steps([state.position[0] for state in states]),
        y=to_all_steps([state.position[1] for state in states]),
        heading=to_all_steps([state.orientation for state in states]),
        v=to_all_steps(v),
        a=to_all_steps(a),
        **_read_dimensions(obstacle),
    )


def _read_dimensions(obstacle: DynamicObstacle) -> dict:
    shape = obstacle.obstacle_shape

    if not isinstance(shape, Rectangle):
        logger.warning(
            "Obstacle {}: The shape is not a rectangle, use the dimensions of a medium vehicle.",
            obstacle.obstacle_id,
        )
        return {"vehicle_type_name": "medium"}

    for vehicle_type_name in Vehicle.VEHICLE_TYPE_PARAMETERS:
        if vehicle_type_name == "custom":
            continue
        parameters = Vehicle.get_vehicle_parameters_of_vehicle_type(vehicle_type_name)
        if np.allclose(
            (shape.length, shape.width), (parameters.l, parameters.w), rtol=0, atol=1e-3
        ):
            return {"vehicle_type_name": vehicle_type_name}

    return {
        "vehicle_type_name": "custom",
        "length": shape.length,
        "width": shape.width,
    }
