from __future__ import annotations

import numpy as np

from dataclasses import dataclass
from functools import partial
from loguru import logger
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from lxd_io.recording import Recording
    from pathlib import Path

from .. import CR_AVAILABLE, LXD_AVAILABLE

if CR_AVAILABLE:
    from ..lanelet_network_wrapper import LaneletNetworkWrapper
    from ..commonroad_interface import LaneletNetworkCreator

if LXD_AVAILABLE:
    from lxd_io import Dataset

from .. import EgoConfiguration, Vehicle, Scenario
from ..road import SyntheticRoad, PolylineSegment


def _to_scenario_steps(
    values: np.ndarray, track_start: int, n_steps: int
) -> np.ndarray:
    """
    Shift the values of a track to the time steps of the scenario, with NaN where the track has no values.

    track_start: Time step of the first value, may be negative
    """
    steps = track_start + np.arange(len(values))
    is_in_scenario = (steps >= 0) & (steps < n_steps)

    scenario_values = np.full(n_steps, np.nan)
    scenario_values[steps[is_in_scenario]] = values[is_in_scenario]
    return scenario_values


@dataclass(frozen=True)
class _HighdRoad:
    """
    One of the two roads of a highway.

    goal_s: Position of the goal line along the ref_line in m
    """

    name: str
    driving_direction: int
    road: SyntheticRoad
    goal_s: float
    wrapper: LaneletNetworkWrapper

    @property
    def sign(self) -> int:
        """Sign of speeds in the dataset, if a vehicle drives forward."""
        return 1 if self.driving_direction == 2 else -1


class HighdExtractor:
    def __init__(self, dataset_dir: str | Path) -> None:
        if not (CR_AVAILABLE and LXD_AVAILABLE):
            msg = "Please install the commonroad and lxd extras to use this feature. `pip install simple_scenario[commonroad, lxd]`"
            raise ModuleNotFoundError(msg)

        self._dataset = Dataset(dataset_dir)

        # Roads by recording id and driving direction
        self._roads = {}

        self._default_speed_limit = 130
        self._start_line_s = 500 + 50  # 500 m (because the road starts at -500 m)

    @property
    def dataset(self) -> Dataset:
        return self._dataset

    def extract_simple_scenarios(self) -> dict[int, Generator[Scenario]]:
        all_scenarios = {}

        for recording_id in self._dataset.recording_ids:
            all_scenarios[recording_id] = self.extract_recording_scenarios(recording_id)

        return all_scenarios

    def get_specific_scenario(
        self, recording_id: int, track_id: int
    ) -> tuple[str, Scenario | None, str | None]:
        return self._extract_track_scenario(recording_id, track_id)

    def extract_recording_scenarios(
        self,
        recording_id: int,
        first_track_idx_to_process: int = -1,
        last_track_idx_to_process: int = -1,
    ) -> Generator[tuple[str, Scenario | None, str | None]]:
        recording = self._dataset.get_recording(recording_id)

        for track_idx, track_id in enumerate(recording.track_ids):
            # Skip track_idcs that should not be processed here.
            if (
                first_track_idx_to_process != -1
                and last_track_idx_to_process != -1
                and not (
                    first_track_idx_to_process <= track_idx <= last_track_idx_to_process
                )
            ):
                continue

            try:
                scenario_id, scenario, extraction_error_msg = (
                    self._extract_track_scenario(recording_id, track_id)
                )
            except Exception as e:  # noqa: BLE001
                logger.error(
                    f"Recording {recording.id}: Skip track with idx '{track_idx}' id '{track_id}', because of exception during extraction: {e}"
                )
                scenario_id = f"highd_r{recording_id:02d}_t{track_id:05d}_error"
                scenario = None
                extraction_error_msg = "exception_during_extraction"

            yield scenario_id, scenario, extraction_error_msg

    def _extract_track_scenario(
        self, recording_id: int, track_id: int
    ) -> tuple[str, Scenario | None, str | None]:
        recording = self._dataset.get_recording(recording_id)
        track = recording.get_track(track_id)

        driving_direction = track.get_meta_data("drivingDirection")
        road = self._get_road(recording, driving_direction)
        scenario_id = f"highd_r{recording_id:02d}_t{track_id:05d}_{road.name}"

        # Remove trucks
        track_class = track.get_meta_data("class")
        if track_class != "Car":
            logger.info(
                f"Recording {recording_id:02d}: Skip track {track_id:04d}, because it is not a Car, but a {track_class}."
            )
            return scenario_id, None, "track_class_not_car"

        # Check whether it is starting before the start line and reaches the goal line
        trajectory = track.get_local_trajectory()
        # Invert, because we want the y axis to point upwards (map is already flipped)
        trajectory[:, -1] = -trajectory[:, -1]
        s = road.wrapper.point_array_from_cart_to_ref_frenet(trajectory)[:, 0]

        if s[0] > self._start_line_s or s[-1] < road.goal_s:
            logger.info(
                f"Recording {recording_id:02d}: Skip track (id={track_id}), because it is too short."
            )
            return scenario_id, None, "track_too_short"

        logger.info(f"Extract simple scenario for track {track_id:05d}")

        # The scenario starts at the moment the ego vehicle crosses the start line
        ego_start_idx = np.flatnonzero(s > self._start_line_s)[0]
        ego_end_idx = np.flatnonzero(s > road.goal_s)[0]
        # Increase duration by 25% (distance is reduced from 400 to 300 meters, 25%)
        n_steps = int(np.ceil((ego_end_idx - ego_start_idx + 1) * 1.25))

        ego_start_position = trajectory[ego_start_idx]
        ego_start_llt_id = road.wrapper.find_lanelet_id_by_position(*ego_start_position)
        ego_start_llt_s, ego_start_llt_t = road.wrapper.from_cart_to_llt_frenet(
            ego_start_llt_id, *ego_start_position
        )
        ego_configuration = EgoConfiguration(
            start_lanelet_id=ego_start_llt_id,
            start_s=ego_start_llt_s,
            start_t=ego_start_llt_t,
            v0=road.sign * track.get_data("xVelocity")[ego_start_idx],
            target_s=road.goal_s,
            target_t=0,
        )

        dt = 1 / recording.get_meta_data("frameRate")

        scenario = Scenario(
            scenario_id,
            road.road.copy(),
            ego_configuration,
            self._extract_vehicles(
                recording,
                track_id,
                road,
                first_frame=track.get_meta_data("initialFrame") + ego_start_idx,
                n_steps=n_steps,
            ),
            from_data=True,
            duration=n_steps * dt,
            dt=dt,
        )

        return scenario_id, scenario, None

    def _get_road(self, recording: Recording, driving_direction: int) -> _HighdRoad:
        names = {1: "upper", 2: "lower"}
        if driving_direction not in names:
            msg = f"drivingDirection should be 1 (upper road) or 2 (lower road), but not {driving_direction}"
            raise ValueError(msg)

        key = (recording.id, driving_direction)
        if key not in self._roads:
            name = names[driving_direction]

            # Speed limit for ADS is 130 km/h.
            speed_limit = recording.get_meta_data("speedLimit")
            if speed_limit == -1:
                speed_limit = self._default_speed_limit
            else:
                speed_limit = round(speed_limit * 3.6)

            road, goal_s = self.create_road_from_highd_parameters(
                recording.get_meta_data(f"{name}LaneMarkings"),
                name,
                speed_limit=speed_limit,
            )
            self._roads[key] = _HighdRoad(
                name=name,
                driving_direction=driving_direction,
                road=road,
                goal_s=goal_s,
                wrapper=LaneletNetworkWrapper(
                    LaneletNetworkCreator(road).lanelet_network
                ),
            )

        return self._roads[key]

    @staticmethod
    def _extract_vehicles(
        recording: Recording,
        ego_track_id: int,
        road: _HighdRoad,
        *,
        first_frame: int,
        n_steps: int,
    ) -> list[Vehicle]:
        """
        Extract all vehicles that drive in the direction of the ego vehicle during the scenario.
        """
        vehicles = []

        for track_id in sorted(recording.track_ids):
            track = recording.get_track(track_id)
            track_start = track.get_meta_data("initialFrame") - first_frame
            track_end = track.get_meta_data("finalFrame") - first_frame + 1
            n_common_steps = min(track_end, n_steps) - max(track_start, 0)

            if (
                track_id == ego_track_id
                or track.get_meta_data("drivingDirection") != road.driving_direction
                # Need at least two time steps
                or n_common_steps < 2
            ):
                continue

            to_scenario_steps = partial(
                _to_scenario_steps, track_start=track_start, n_steps=n_steps
            )

            length = track.get_meta_data("width")
            width = track.get_meta_data("height")
            x = track.get_data("x") + length / 2
            heading = 0.0 if road.sign == 1 else np.pi

            vehicles.append(
                Vehicle.from_data(
                    vehicle_id=1000 + len(vehicles),
                    x=to_scenario_steps(x),
                    y=to_scenario_steps(-(track.get_data("y") + width / 2)),
                    heading=to_scenario_steps(np.full(len(x), heading)),
                    v=to_scenario_steps(road.sign * track.get_data("xVelocity")),
                    a=to_scenario_steps(road.sign * track.get_data("xAcceleration")),
                    vehicle_type_name="custom",
                    length=length,
                    width=width,
                )
            )

        return vehicles

    def create_road_from_highd_parameters(
        self,
        lane_markings_str: str,
        road_part: str,
        speed_limit: int,
        goal_position_from_end_of_road: float = -100,
    ) -> SyntheticRoad:
        """
        Create a Road object from the highD map parameters.
        """

        possible_road_parts = ("lower", "upper")

        if road_part not in possible_road_parts:
            raise ValueError

        dx = 5
        x_buffer = 500
        x_min = -x_buffer
        x_max = 450 + x_buffer
        x_values = np.arange(x_min, x_max + dx, dx).astype(float)

        lane_marking_offsets = [-float(elem) for elem in lane_markings_str.split(";")]

        all_linestrings = {}

        for offset in lane_marking_offsets:
            linestring_points_x = x_values.copy().tolist()
            linestring_points_y = [offset] * len(linestring_points_x)

            linestring = [linestring_points_x, linestring_points_y]
            all_linestrings[offset] = linestring

        # Add centerlines
        n_lanes = len(lane_marking_offsets) - 1
        for i_lanelet in range(n_lanes):
            left_line_offset = lane_marking_offsets[i_lanelet]
            right_line_offset = lane_marking_offsets[i_lanelet + 1]
            centerline_offset = round(
                left_line_offset + (right_line_offset - left_line_offset) / 2, 2
            )
            centerline_x = x_values.copy().tolist()
            centerline_y = [centerline_offset] * len(centerline_x)
            linestring = [centerline_x, centerline_y]

            all_linestrings[centerline_offset] = linestring
        all_linestrings = dict(sorted(all_linestrings.items()))

        if road_part == "lower":
            ref_line_y = max(lane_marking_offsets)  # leftmost in driving direction
            ref_line = all_linestrings[ref_line_y]
            offset_lines = {
                abs(round(offset - ref_line_y, 2)): linestring
                for offset, linestring in all_linestrings.items()
                if offset != ref_line_y
            }
            offset_lines = dict(sorted(offset_lines.items()))
            x0 = x_min
            y0 = ref_line_y
        else:
            # Invert all linestrings
            inverted_linestrings = {}
            for offset, linestring in all_linestrings.items():
                xvals = np.flip(linestring[0])
                new_linestring = [xvals.tolist(), linestring[1]]
                inverted_linestrings[offset] = new_linestring

            ref_line_y = min(lane_marking_offsets)  # leftmost in driving direction
            ref_line = inverted_linestrings[ref_line_y]
            offset_lines = {
                abs(round(ref_line_y - offset, 2)): linestring
                for offset, linestring in inverted_linestrings.items()
                if offset != ref_line_y
            }
            offset_lines = dict(sorted(offset_lines.items()))
            x0 = x_max
            y0 = ref_line_y

        polyline_segment = PolylineSegment(ref_line=ref_line, offset_lines=offset_lines)

        goal_position_s = x_max + goal_position_from_end_of_road
        lane_width = None

        road = SyntheticRoad(
            n_lanes=n_lanes,
            lane_width=lane_width,
            segments=[polyline_segment],
            speed_limit=speed_limit,
            x0=x0,
            y0=y0,
        )

        return road, goal_position_s
