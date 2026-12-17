"""
Compute how a vehicle moves along the lanes of a road.
"""

from __future__ import annotations

import lanelet2
import lanelet2.geometry
import numpy as np

from dataclasses import dataclass
from lanelet2.core import LaneletSequence
from typing import TYPE_CHECKING

from .road.road import Road

if TYPE_CHECKING:
    from collections.abc import Iterable

    from lanelet2.core import Lanelet
    from lanelet2.routing import Route, RoutingGraph

# Slower vehicles are considered to stand still (in m/s)
STANDSTILL_SPEED = 1e-2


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

    def __post_init__(self) -> None:
        if self.direction == 0:
            return

        if self.type == "vy" and self.vy <= 0:
            msg = (
                f"vy must be positive for a lane change of type 'vy', but is {self.vy}."
            )
            raise ValueError(msg)

        if self.type == "polynomial" and self.duration <= 0:
            msg = f"duration must be positive for a lane change of type 'polynomial', but is {self.duration}."
            raise ValueError(msg)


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


class LanePath:
    """
    Consecutive lanelets of one lane.

    s and t always refer to the center line of the whole path, never to the one of a single lanelet. A position has
    different coordinates on two lane paths, so convert it via x, y when switching between them.
    """

    def __init__(self, lanelets: Iterable[Lanelet]) -> None:
        self._lanelets = list(lanelets)
        self._centerline = LaneletSequence(self._lanelets).centerline
        self._lanelet_end_s = np.cumsum(
            [
                lanelet2.geometry.length(lanelet2.geometry.to2D(lanelet.centerline))
                for lanelet in self._lanelets
            ]
        )

    @property
    def length(self) -> float:
        return self._lanelet_end_s[-1]

    def contains(self, s: np.ndarray | float) -> bool:
        tolerance = 1e-6
        return bool(np.min(s) >= -tolerance and np.max(s) <= self.length + tolerance)

    def lanelet_at(self, s: float) -> Lanelet:
        index = np.searchsorted(self._lanelet_end_s, s, side="right")
        return self._lanelets[min(index, len(self._lanelets) - 1)]

    def to_cart(
        self, s: np.ndarray | float, t: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        # lanelet2 would count negative values from the end of the center line
        s = np.clip(np.atleast_1d(s).astype(float), 0, self.length)
        t = np.broadcast_to(np.asarray(t, dtype=float), s.shape)
        x, y = Road.from_frenet_to_cart(self._centerline, s, t)
        # Road returns scalars for arrays with one element
        return np.atleast_1d(x), np.atleast_1d(y)

    def to_frenet(self, x: float, y: float) -> tuple[float, float]:
        return Road.from_cart_to_frenet(self._centerline, float(x), float(y))

    def heading(self, s: np.ndarray) -> np.ndarray:
        """
        Direction of the lane at s.
        """
        ds = min(0.5, self.length)
        s = np.clip(s, 0, self.length - ds)
        x0, y0 = self.to_cart(s, 0)
        x1, y1 = self.to_cart(s + ds, 0)
        return np.arctan2(y1 - y0, x1 - x0)


def count_steps(duration: float, dt: float) -> int:
    """
    Return the number of complete time steps within the duration.
    """
    # The quotient may be slightly below a whole number, e.g. 4.3 / 0.1 = 42.99999999999999
    tolerance = 1e-6
    return int(np.floor(duration / dt + tolerance))


def compute_trajectory(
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

    During a lane change, the vehicle covers its distance along the center line of the target lane.
    """

    if target_lanelet_id is None:
        target_lanelet_id = start_lanelet_id

    route_info = f"Please check the route (lanelet_id: {start_lanelet_id} -> target_lanelet_id: {target_lanelet_id})."

    acceleration_vector, speed_vector, distance_vector = _compute_motion(
        motion, n_steps, dt
    )

    start_lanelet = road.lanelet_map.laneletLayer[start_lanelet_id]
    target_lanelet = road.lanelet_map.laneletLayer[target_lanelet_id]
    routing_graph = _create_routing_graph(road)
    route = routing_graph.getRoute(start_lanelet, target_lanelet)
    if route is None:
        msg = f"No valid route found. {route_info}"
        raise ValueError(msg)

    s = start_s + distance_vector

    if lane_change.direction == 0:
        lane_path = _create_lane_path_towards_target(route, start_lanelet)
        _check_stays_on_lane_path(lane_path, s, route_info)

        x, y = lane_path.to_cart(s, start_t)
        lane_heading = lane_path.heading(s)

    else:
        # The route may contain the lane change at any position. The one of the vehicle is given by lane_change.
        lane_path = LanePath(route.remainingLane(start_lanelet))

        lc_start_step = count_steps(lane_change.delay, dt)
        if lc_start_step >= n_steps:
            msg = f"The lane change starts after {lane_change.delay}s, which is after the end of the trajectory ({n_steps * dt:g}s)."
            raise ValueError(msg)

        lc_start_s = s[lc_start_step]
        if not lane_path.contains(s[: lc_start_step + 1]):
            msg = f"Path up to lane change position is not long enough. {route_info}"
            raise ValueError(msg)

        lc_lanelet = _get_neighbour_lanelet(
            routing_graph, lane_path.lanelet_at(lc_start_s), lane_change
        )
        lc_route = routing_graph.getRoute(lc_lanelet, target_lanelet)
        if lc_route is None:
            msg = f"No valid route found after the lane change to lanelet {lc_lanelet.id}. {route_info}"
            raise ValueError(msg)
        target_lane_path = _create_lane_path_towards_target(lc_route, lc_lanelet)

        # Switch to the target lane path right at the start of the lane change. From there on, it is long enough.
        # The lane path of the start lane may end before the lane change does.
        (lc_start_x,), (lc_start_y,) = lane_path.to_cart(lc_start_s, start_t)
        lc_start_s_target, lc_start_t_target = target_lane_path.to_frenet(
            lc_start_x, lc_start_y
        )
        s_target = lc_start_s_target + (s[lc_start_step:] - lc_start_s)
        _check_stays_on_lane_path(target_lane_path, s_target, route_info)

        elapsed_time = np.arange(n_steps - lc_start_step) * dt
        t_target = _compute_lateral_offset(lane_change, lc_start_t_target, elapsed_time)

        x = np.zeros((n_steps,))
        y = np.zeros((n_steps,))
        x[:lc_start_step], y[:lc_start_step] = lane_path.to_cart(
            s[:lc_start_step], start_t
        )
        x[lc_start_step:], y[lc_start_step:] = target_lane_path.to_cart(
            s_target, t_target
        )
        lane_heading = np.concatenate(
            (lane_path.heading(s[:lc_start_step]), target_lane_path.heading(s_target))
        )

    if motion.inverse_driving_direction:
        # Turn by 180 degrees, but stay within (-pi, pi]
        lane_heading = np.where(
            lane_heading > 0, lane_heading - np.pi, lane_heading + np.pi
        )

    if lane_change.direction != 0 and lane_change.type == "vy":
        # The vehicle slides to the side without yawing
        heading = lane_heading
    else:
        heading = _compute_heading_of_movement(x, y, lane_heading[0], dt)

    return Trajectory(x=x, y=y, heading=heading, v=speed_vector, a=acceleration_vector)


def _compute_motion(
    motion: Motion, n_steps: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return acceleration, speed and driven distance (negative in inverse driving direction) at each time step.
    """
    acceleration_vector = motion.a0 * np.ones((n_steps,))
    delay_steps = count_steps(motion.a_delay, dt)
    acceleration_vector[:delay_steps] = 0.0

    speed_vector = motion.v0 * np.ones((n_steps,))
    speed_vector[1:] = speed_vector[1:] + np.cumsum(acceleration_vector * dt)[:-1]
    speed_vector[speed_vector < STANDSTILL_SPEED] = 0.0

    driving_direction = -1 if motion.inverse_driving_direction else 1
    distance_vector = np.zeros((n_steps,))
    distance_vector[1:] = np.cumsum(driving_direction * speed_vector * dt)[:-1]

    return acceleration_vector, speed_vector, distance_vector


def _create_routing_graph(road: Road) -> RoutingGraph:
    traffic_rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return lanelet2.routing.RoutingGraph(road.lanelet_map, traffic_rules)


def _create_lane_path_towards_target(route: Route, lanelet: Lanelet) -> LanePath:
    """
    Follow the shortest path of the route, but stop where it changes the lane.
    """
    return LanePath(route.shortestPath().getRemainingLane(lanelet))


def _check_stays_on_lane_path(
    lane_path: LanePath, s: np.ndarray, route_info: str
) -> None:
    if not lane_path.contains(s):
        end = "start" if np.min(s) < 0 else "end"
        msg = f"The vehicle is reaching the {end} of the given path. {route_info}"
        raise ValueError(msg)


def _get_neighbour_lanelet(
    routing_graph: RoutingGraph, lanelet: Lanelet, lane_change: LaneChange
) -> Lanelet:
    if lane_change.direction == 1:
        neighbour = routing_graph.left(lanelet)
    else:
        neighbour = routing_graph.right(lanelet)

    if neighbour is None:
        direction = "left" if lane_change.direction == 1 else "right"
        msg = f"Lane change after {lane_change.delay}s from lanelet {lanelet.id} to the {direction} not possible. No valid neighbour lanelet."
        raise ValueError(msg)

    return neighbour


def _compute_heading_of_movement(
    x: np.ndarray, y: np.ndarray, start_heading: float, dt: float
) -> np.ndarray:
    """
    Return the direction of the movement to the next time step.

    While the vehicle stands still and at the last time step, the heading remains constant. start_heading is used until
    the vehicle moves for the first time.
    """
    dx = np.diff(x, append=x[-1])
    dy = np.diff(y, append=y[-1])
    is_moving = np.hypot(dx, dy) > STANDSTILL_SPEED * dt

    last_moving_step = np.maximum.accumulate(
        np.where(is_moving, np.arange(x.shape[0]), -1)
    )
    return np.where(
        last_moving_step >= 0, np.arctan2(dy, dx)[last_moving_step], start_heading
    )


def _compute_lateral_offset(
    lane_change: LaneChange, start_t: float, elapsed_time: np.ndarray
) -> np.ndarray:
    """
    Return the lateral offset to the target lane, from start_t at the start of the lane change to 0 at its end.
    """
    if lane_change.type == "vy":
        remaining_offset = np.abs(start_t) - lane_change.vy * elapsed_time
        return np.sign(start_t) * np.maximum(remaining_offset, 0)

    # Polynomial of 5th order without lateral speed and acceleration at the start and the end
    # Not adapted to low speeds yet (see sad-rl for a solution)
    u = np.clip(elapsed_time / lane_change.duration, 0, 1)
    return start_t * (1 - (10 * u**3 - 15 * u**4 + 6 * u**5))
