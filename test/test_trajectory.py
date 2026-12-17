from pathlib import Path

import numpy as np
import pytest

from simple_scenario.road import (
    ArcSegment,
    ClothoidSegment,
    MappedRoad,
    StraightSegment,
    SyntheticRoad,
)
from simple_scenario.trajectory import LaneChange, Motion, compute_trajectory

DATA_DIR = Path(__file__).parent / "assets" / "synthetic-curve"

DT = 0.1
LANE_WIDTH = 3.75

POLYNOMIAL = {"type": "polynomial", "duration": 3}
VY = {"type": "vy", "vy": 1.25}


@pytest.fixture(scope="module")
def straight_road():
    return SyntheticRoad(3, LANE_WIDTH, [StraightSegment(600)])


@pytest.fixture(scope="module")
def curved_road():
    return SyntheticRoad(
        3,
        LANE_WIDTH,
        [StraightSegment(100), ClothoidSegment(3), ArcSegment(500, 900)],
    )


@pytest.fixture(scope="module")
def mapped_road():
    """
    Two lanes with two lanelets each (length in m), driving direction from left to right:
    1001 (342.7) -> 13880 (88.1)
    1000 (351.2) -> 13881 (91.4)
    """
    return MappedRoad(
        DATA_DIR / "synthetic-curve.xodr", DATA_DIR / "synthetic-curve.osm"
    )


def compute(road, duration=10, **kwargs):
    motion_names = ("v0", "a0", "a_delay", "inverse_driving_direction")
    motion = Motion(**{k: kwargs.pop(k) for k in motion_names if k in kwargs})
    arguments = {
        "start_t": 0,
        "target_lanelet_id": None,
        "lane_change": LaneChange(),
        **kwargs,
    }
    return compute_trajectory(
        road, motion=motion, n_steps=round(duration / DT), dt=DT, **arguments
    )


def max_step(trajectory):
    return np.hypot(np.diff(trajectory.x), np.diff(trajectory.y)).max()


def final_lanelet_id(road, trajectory):
    return road.find_lanelet_id_by_position(
        float(trajectory.x[-1]), float(trajectory.y[-1])
    )


class TestLaneChange:
    @pytest.mark.parametrize("lc_type", [POLYNOMIAL, VY])
    @pytest.mark.parametrize(
        ("start_lanelet_id", "start_s", "direction", "target_lanelet_id"),
        [
            pytest.param(1001, 100, -1, 13881, id="within the first lanelet"),
            pytest.param(1001, 318, -1, 13881, id="across the end of the lanelet"),
            pytest.param(1001, 332, -1, 13881, id="on the second lanelet"),
            pytest.param(1000, 340, 1, 13880, id="left on the second lanelet"),
        ],
    )
    def test_no_jump_on_route_with_two_lanelets(
        self,
        mapped_road,
        *,
        lc_type,
        start_lanelet_id,
        start_s,
        direction,
        target_lanelet_id,
    ):
        v0 = 10.0
        trajectory = compute(
            mapped_road,
            duration=9,
            start_lanelet_id=start_lanelet_id,
            start_s=start_s,
            target_lanelet_id=target_lanelet_id,
            v0=v0,
            lane_change=LaneChange(direction=direction, delay=2, **lc_type),
        )

        assert max_step(trajectory) < 1.1 * v0 * DT
        # The first case does not reach the second lanelet
        expected = target_lanelet_id if start_s > 300 else 1000
        assert final_lanelet_id(mapped_road, trajectory) == expected

    @pytest.mark.parametrize("lc_type", [POLYNOMIAL, VY])
    @pytest.mark.parametrize("start_s", [10, 120, 250])
    def test_no_jump_on_curved_road(self, curved_road, lc_type, start_s):
        v0 = 20.0
        trajectory = compute(
            curved_road,
            start_lanelet_id=1000,
            start_s=start_s,
            v0=v0,
            lane_change=LaneChange(direction=1, delay=2, **lc_type),
        )

        assert max_step(trajectory) < 1.05 * v0 * DT
        assert final_lanelet_id(curved_road, trajectory) == 1001

    @pytest.mark.parametrize("lc_type", [POLYNOMIAL, VY])
    @pytest.mark.parametrize("start_t", [-0.8, 0, 0.8])
    def test_starts_at_lateral_offset_and_ends_at_center(
        self, straight_road, lc_type, start_t
    ):
        trajectory = compute(
            straight_road,
            start_lanelet_id=1000,
            start_s=10,
            start_t=start_t,
            v0=20.0,
            lane_change=LaneChange(direction=1, delay=2, **lc_type),
        )

        center_1000 = -2.5 * LANE_WIDTH
        center_1001 = -1.5 * LANE_WIDTH
        assert trajectory.y[:21] == pytest.approx(center_1000 + start_t)
        assert trajectory.y[-1] == pytest.approx(center_1001)
        # Monotonous from the start offset to the center of the target lane
        assert np.all(np.diff(trajectory.y) >= -1e-9)
        assert np.diff(trajectory.y).max() < 0.35

    def test_polynomial_is_symmetric_and_takes_duration(self, straight_road):
        trajectory = compute(
            straight_road,
            start_lanelet_id=1000,
            start_s=10,
            v0=20.0,
            lane_change=LaneChange(direction=1, delay=2, duration=4),
        )

        progress = (trajectory.y - trajectory.y[0]) / LANE_WIDTH
        assert progress[20] == pytest.approx(0)
        assert progress[40] == pytest.approx(0.5)
        assert progress[60] == pytest.approx(1)
        assert progress[59] < 1

    def test_vy_moves_with_lateral_speed(self, straight_road):
        trajectory = compute(
            straight_road,
            start_lanelet_id=1000,
            start_s=10,
            v0=20.0,
            lane_change=LaneChange(direction=1, delay=2, type="vy", vy=1.25),
        )

        # 3.75 m with 1.25 m/s
        assert np.diff(trajectory.y)[20:50] == pytest.approx(1.25 * DT)
        assert np.diff(trajectory.y)[50:] == pytest.approx(0, abs=1e-9)

    @pytest.mark.parametrize("lc_type", [POLYNOMIAL, VY])
    def test_is_cut_off_at_the_end_of_the_trajectory(self, straight_road, lc_type):
        arguments = {
            "start_lanelet_id": 1000,
            "start_s": 10,
            "v0": 20.0,
            "lane_change": LaneChange(direction=1, delay=2, **lc_type),
        }
        short = compute(straight_road, duration=4, **arguments)
        long = compute(straight_road, duration=10, **arguments)

        assert short.y == pytest.approx(long.y[:40])
