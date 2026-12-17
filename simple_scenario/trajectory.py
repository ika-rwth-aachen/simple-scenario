"""
Compute how a vehicle moves along the lanes of a road.
"""

from __future__ import annotations

import lanelet2
import lanelet2.geometry
import numpy as np

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .road.road import Road

if TYPE_CHECKING:
    from lanelet2.core import LaneletMap


@dataclass(frozen=True)
class Motion:
    """
    How a vehicle moves along its lane.

    v0: Initial speed in m/s
    a0: Acceleration in m/s^2
    a_delay: Time to wait before applying the acceleration
    inverse_driving_direction: If True, the vehicle drives against the direction of its lane
    """

    v0: float
    a0: float = 0
    a_delay: float = 0
    inverse_driving_direction: bool = False


@dataclass(frozen=True)
class LaneChange:
    """
    A change to a neighbouring lane.

    direction: 0: no lane change, 1: left, -1: right (seen in the direction of the lane)
    delay: Time to wait before the lane change
    duration: Time the lane change takes, only used if type is "polynomial"
    type: "polynomial" or "vy"
    vy: Lateral speed in m/s, only used if type is "vy"
    """

    direction: int = 0
    delay: float = 0
    duration: float = 3
    type: str = "polynomial"
    vy: float = 0


@dataclass(frozen=True)
class Trajectory:
    """
    Cartesian positions, heading, speed and acceleration at each time step.
    """

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    v: np.ndarray
    a: np.ndarray


def compute_trajectory(  # noqa: PLR0912
    road: Road,
    *,
    start_lanelet_id: int,
    start_s: float,
    start_t: float,
    target_lanelet_id: int | None,
    motion: Motion,
    lane_change: LaneChange,
    n_steps: int,
    dt: float,
) -> Trajectory:
    """
    Compute the trajectory of a vehicle that starts at (start_s, start_t) of the given lanelet.

    target_lanelet_id: The lanelet the vehicle is heading for, if None, start_lanelet_id is used.
    n_steps: Number of time steps of the trajectory, at least 1
    """

    # a
    acceleration_vector = _compute_acceleration(motion, n_steps, dt)
    speed_change_vector = acceleration_vector * dt

    # v
    speed_vector = motion.v0 * np.ones_like(speed_change_vector)
    speed_vector[1:] = speed_vector[1:] + np.cumsum(speed_change_vector)[:-1]
    speed_vector[speed_vector < 1e-2] = 0.0

    # s
    driving_direction = -1 if motion.inverse_driving_direction else 1
    lon_position_change_vector = driving_direction * speed_vector * dt
    lon_position_vector = start_s * np.ones_like(speed_change_vector)
    lon_position_vector[1:] = (
        lon_position_vector[1:] + np.cumsum(lon_position_change_vector)[:-1]
    )

    # t
    lat_offset_vector = start_t * np.ones((n_steps,))

    # -- Determine route --
    source_lanelet = road.lanelet_map.laneletLayer[start_lanelet_id]
    if target_lanelet_id is not None:
        target_lanelet = road.lanelet_map.laneletLayer[target_lanelet_id]
    else:
        target_lanelet = source_lanelet

    # Establish routing_graph, route without lane changes, get shortest path and transform it into a lanelet_sequence
    routing_graph = lanelet2.routing.RoutingGraph(
        road.lanelet_map, _create_traffic_rules()
    )
    route = routing_graph.getRoute(source_lanelet, target_lanelet)

    if route is None:
        msg = f"No valid route found. Please check the route (start_lanelet_id: {start_lanelet_id} -> target_lanelet_id: {target_lanelet_id})."
        raise ValueError(msg)

    # FOR DEBUGGIN MAPS
    # projector = lanelet2.projection.UtmProjector(lanelet2.io.Origin(50.9098472225444, 6.22742895630397))  # noqa: ERA001
    # lanelet2.io.write("route.osm", route.laneletSubmap().laneletMap(), projector)  # noqa: ERA001
    # lanelet2.io.write("routing_graph.osm", routing_graph.getDebugLaneletMap(0), projector)  # noqa: ERA001
    # FOR DEBUGGIN MAPS

    # -- Handle lane change --
    if lane_change.direction in (-1, 1):
        # Make sure that the requested movement is possible on the route
        # Change the lat offset values according to requested lane change

        # -- Section up to lane change --
        # Find shortest path from source_lanelet to target_lanelet in the route (including lane changes)
        lanelet_path = route.shortestPath()
        # Get initial part of the route until the first lane change
        lanelet_sequence = lanelet_path.getRemainingLane(source_lanelet)

        # Find lanelet at lc position
        lc_start_step = int(lane_change.delay / dt)
        lc_start_s = lon_position_vector[lc_start_step]

        if lc_start_s > lanelet2.geometry.length(lanelet_sequence.centerline):
            msg = f"Path up to lane change position is not long enough. Please check the route (lanelet_id: {start_lanelet_id} -> target_lanelet_id: {target_lanelet_id})."
            raise ValueError(msg)

        # -- Lane change section --

        # Find lanelet at lc position
        lc_start_x, lc_start_y = Road.from_frenet_to_cart(
            lanelet_sequence.centerline, lc_start_s, 0
        )
        lc_source_llt_id = Road.find_lanelet_id_by_position_on_lanelet_map(
            road.lanelet_map, lc_start_x, lc_start_y
        )
        if lc_source_llt_id is None:
            msg = f"Lane change after {lane_change.delay}s at s={lc_start_s}: No valid start lanelet at this position. Maybe there are more than one?"
            raise ValueError(msg)
        lc_source_lanelet = road.lanelet_map.laneletLayer[lc_source_llt_id]

        # Check that there is a valid neighbour for the lane change
        if lane_change.direction == -1:
            lc_target_lanelet = routing_graph.right(lc_source_lanelet)

        elif lane_change.direction == 1:
            lc_target_lanelet = routing_graph.left(lc_source_lanelet)

        if lc_target_lanelet is None:
            direction = "left" if lane_change.direction == 1 else "right"
            msg = f"Lane change after {lane_change.delay}s at s={lc_start_s} from lanelet {lc_source_llt_id} to the {direction} not possible. No valid neighbour lanelet. (x={lc_start_x}, y={lc_start_y})"
            raise ValueError(msg)

        # Perform the lane change
        if lane_change.type == "polynomial":
            lc_traj = _generate_lc_trajectory(
                road.lanelet_map,
                lon_position_vector[lc_start_step],
                speed_vector[lc_start_step],
                lc_source_lanelet.id,
                lc_target_lanelet.id,
                lane_change.duration,
                dt,
            )

            n_lc_steps = lc_traj.shape[0]

            lat_offset_vector[lc_start_step : lc_start_step + n_lc_steps] = lc_traj[
                :, 1
            ]

        elif lane_change.type == "vy":
            n_lc_remaining = n_steps - lc_start_step
            lat_offset_change_vector = (
                lane_change.vy * dt * np.ones(n_lc_remaining) * lane_change.direction
            )
            lat_offset_vector[lc_start_step + 1 :] = (
                lat_offset_vector[lc_start_step]
                + np.cumsum(lat_offset_change_vector)[:-1]
            )

            # End of LC
            # Find max possible t position (in source lanelet's Frenet frame)
            x_src, y_src = Road.from_frenet_to_cart(
                lc_source_lanelet.centerline, lc_start_s, 0
            )
            s_tgt, _ = Road.from_cart_to_frenet(
                lc_target_lanelet.centerline, x_src, y_src
            )
            x_tgt, y_tgt = Road.from_frenet_to_cart(
                lc_target_lanelet.centerline, s_tgt, 0
            )
            _, max_t = Road.from_cart_to_frenet(
                lc_source_lanelet.centerline, x_tgt, y_tgt
            )

            if lane_change.direction == 1:
                lat_offset_vector[lat_offset_vector > max_t] = max_t
            else:
                lat_offset_vector[lat_offset_vector < max_t] = max_t

            # Compute n_lc_steps: number of trajectory samples from lc_start_step
            # (inclusive) until the lateral offset first reaches/clamps to max_t.
            # ceil(...) gives the number of increments needed; +1 accounts for the
            # start step itself (which holds the pre-change offset).  Minimum of 1
            # avoids lc_end_idx = lc_start_step - 1 when lateral_distance == 0.
            lateral_distance = abs(max_t - lat_offset_vector[lc_start_step])
            n_lc_steps = max(
                min(
                    int(np.ceil(lateral_distance / (lane_change.vy * dt))) + 1,
                    n_steps - lc_start_step,
                ),
                1,
            )

        # -- Section after lane change --

        # Check whether the rest of the route is long enough

        # Find x, y position after lane change
        lc_end_idx = lc_start_step + n_lc_steps - 1
        lc_end_s = lon_position_vector[lc_end_idx]
        lc_end_t = lat_offset_vector[lc_end_idx]
        lc_end_x, lc_end_y = Road.from_frenet_to_cart(
            lc_source_lanelet.centerline, lc_end_s, lc_end_t
        )

        # Find s, t position w.r.t. the lc_target_lanelet
        lc_end_s_in_lc_target_lanelet, lc_end_t_in_lc_target_lanelet = (
            Road.from_cart_to_frenet(lc_target_lanelet.centerline, lc_end_x, lc_end_y)
        )

        # Update the remainder of the lon_position_vector and lat_offset_vector to be relative to the new lanelet
        # There may be a s-offset between the lanelets
        lon_position_vector[lc_start_step + n_lc_steps :] = lon_position_vector[
            lc_start_step + n_lc_steps :
        ] + (lc_end_s_in_lc_target_lanelet - lc_end_s)
        # Assuming that the vehicle is staying a the offset t from the end of the lane change
        lat_offset_vector[lc_start_step + n_lc_steps :] = lc_end_t_in_lc_target_lanelet

        # Get remaining route until the target_lanelet
        route_after_lc = routing_graph.getRoute(lc_target_lanelet, target_lanelet)
        shortest_path_after_lc = route_after_lc.shortestPath()
        # Only keep non-lc path
        lanelet_sequence_after_lc = shortest_path_after_lc.getRemainingLane(
            lc_target_lanelet
        )

        remaining_path_length = (
            lanelet2.geometry.length(lanelet_sequence_after_lc.centerline)
            - lc_end_s_in_lc_target_lanelet
        )

        remaining_driven_dist = lon_position_vector[-1] - lc_end_s
        if remaining_driven_dist > remaining_path_length:
            msg = f"The vehicle is reaching the end of the given path. Please check the route (lanelet_id: {start_lanelet_id} -> target_lanelet_id: {target_lanelet_id})."
            raise ValueError(msg)

        # -- Compute global x, y for the whole lane change trajectory --

        x = np.zeros_like(lon_position_vector)
        y = np.zeros_like(lat_offset_vector)

        # Until end of lane change
        x[: lc_end_idx + 1], y[: lc_end_idx + 1] = Road.from_frenet_to_cart(
            lanelet_sequence.centerline,
            lon_position_vector[: lc_end_idx + 1],
            lat_offset_vector[: lc_end_idx + 1],
        )
        # After lane change
        x[lc_end_idx + 1 :], y[lc_end_idx + 1 :] = Road.from_frenet_to_cart(
            lanelet_sequence_after_lc.centerline,
            lon_position_vector[lc_end_idx + 1 :],
            lat_offset_vector[lc_end_idx + 1 :],
        )

    else:
        # -- No lane change --

        # Find shortest path from source_lanelet to target_lanelet in the route (including lane changes)
        lanelet_path = route.shortestPath()
        # Get initial part of the route until the first lane change
        lanelet_sequence = lanelet_path.getRemainingLane(source_lanelet)

        # Check that the lanelet_sequence is long enough
        total_driven_dist = lon_position_vector[-1]
        if total_driven_dist > lanelet2.geometry.length(lanelet_sequence.centerline):
            msg = f"The vehicle is reaching the end of the given path. Please check the route (lanelet_id: {start_lanelet_id} -> target_lanelet_id: {target_lanelet_id})."
            raise ValueError(msg)

        # Positions to cartesian
        x, y = Road.from_frenet_to_cart(
            lanelet_sequence.centerline, lon_position_vector, lat_offset_vector
        )

    # Heading, Assumption: Heading does not change in last time step
    if lane_change.type == "vy":
        if driving_direction == 1:
            heading = np.zeros_like(acceleration_vector)
        elif driving_direction == -1:
            heading = np.pi * np.ones_like(acceleration_vector)
    else:
        # Get initial heading guess from the road
        x_diff0, y_diff0 = Road.from_frenet_to_cart(
            lanelet_sequence.centerline,
            np.array([lon_position_vector[0], lon_position_vector[0] + 0.5]),
            np.zeros((2,)),
        )
        initial_heading_guess = np.arctan2(np.diff(y_diff0), np.diff(x_diff0))
        # Handle standstills (heading remains constant)
        standstill = np.isclose(
            np.diff(x, append=x[-1]) + np.diff(y, append=y[-1]), 0, atol=1e-3
        )
        if np.all(standstill):
            heading = initial_heading_guess * np.ones_like(x)
        else:
            heading = np.arctan2(np.diff(y, append=y[-1]), np.diff(x, append=x[-1]))

            standstill_start_idcs = np.where(
                np.diff(standstill.astype(int), prepend=0) == 1
            )[0]
            standstill_end_idcs = np.where(
                np.diff(standstill.astype(int), append=0) == -1
            )[0]
            for start_idx, end_idx in zip(
                standstill_start_idcs, standstill_end_idcs, strict=True
            ):
                if start_idx == 0:
                    value = initial_heading_guess
                else:
                    value = heading[start_idx - 1]
                heading[start_idx : end_idx + 1] = value

    return Trajectory(x=x, y=y, heading=heading, v=speed_vector, a=acceleration_vector)


def _create_traffic_rules() -> lanelet2.traffic_rules.TrafficRules:
    return lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )


def _compute_acceleration(motion: Motion, n_steps: int, dt: float) -> np.ndarray:
    acceleration_vector = motion.a0 * np.ones((n_steps,))

    # Delay
    delay_steps = int(motion.a_delay / dt)
    acceleration_vector[:delay_steps] = 0.0

    return acceleration_vector


def _generate_lc_trajectory(
    lanelet_map: LaneletMap,
    s_lc0: float,
    v0: float,
    llt_id_lc0: int,
    llt_id_lc1: int,
    lc_duration: float,
    dt: float,
) -> np.ndarray:
    """
    Return LC trajectory in frenet frame of llt_lc0 (before lc)
    TODO: Adapt for lower speeds (see sad-rl for solution)
    """
    # !! COPIED FROM: https://gitlab.ika.rwth-aachen.de/lva/pilots/-/blob/main/pilots/highway_pilot/highway_pilot.py?ref_type=heads#L591
    # CHANGED!

    llt_lc0 = lanelet_map.laneletLayer[llt_id_lc0]
    llt_lc1 = lanelet_map.laneletLayer[llt_id_lc1]

    # Keep velocity, constant acceleration over lc_duration
    a = 0
    v1 = v0 + a * lc_duration

    # s position after lc
    s_lc1 = s_lc0 + ((v0 + v1) / 2) * lc_duration

    # Lateral positions in ref_frame
    x_lc0, y_lc0 = Road.from_frenet_to_cart(llt_lc0.centerline, s_lc0, 0)
    x_lc1, y_lc1 = Road.from_frenet_to_cart(llt_lc1.centerline, s_lc1, 0)

    _, t_lc0 = Road.from_cart_to_frenet(llt_lc0.centerline, x_lc0, y_lc0)
    _, t_lc1 = Road.from_cart_to_frenet(llt_lc0.centerline, x_lc1, y_lc1)

    # 5th order polynomial
    d = lc_duration
    p = np.array(
        [
            [0**5, 0**4, 0**3, 0**2, 0**1, 1],  # lateral start position
            [d**5, d**4, d**3, d**2, d**1, 1],  # lateral end positioin
            [0, 0, 0, 0, 1, 0],  # lateral start velocity
            [5 * d**4, 4 * d**3, 3 * d**2, 2 * d, 1, 0],  # lateral end velocity
            [0, 0, 0, 2, 0, 0],  # lateral start acceleration
            [20 * d**3, 12 * d**2, 6 * d, 2, 0, 0],
        ]
    )  # lateral end acceleration
    pv = np.linalg.solve(p, [t_lc0, t_lc1, 0.0, 0.0, 0, 0])

    trajectory_pts = []
    time_steps = np.arange(0, lc_duration + dt, dt)

    for t in time_steps:
        delta_s = s_lc0 + v0 * t + 0.5 * a * t * t
        delta_t = (
            pv[0] * t**5
            + pv[1] * t**4
            + pv[2] * t**3
            + pv[3] * t**2
            + pv[4] * t**1
            + pv[5]
        )
        trajectory_pts.append([delta_s, delta_t])

    trajectory_pts = np.array(trajectory_pts)

    return trajectory_pts
