import csv
from pathlib import Path

import numpy as np
import pytest

from simple_scenario import CR_AVAILABLE, LXD_AVAILABLE

if LXD_AVAILABLE and CR_AVAILABLE:
    from simple_scenario.lxd import HighdExtractor


class TestSimpleScenarioExtractor:
    DATA_DIR = Path(__file__).parent / "assets/highD-dataset-v1.0"

    RESULT_DIR = Path(__file__).parent / "results" / "test_simple_scenario_extractor"
    RESULT_DIR.mkdir(exist_ok=True)

    @pytest.mark.skipif(
        not (CR_AVAILABLE and LXD_AVAILABLE),
        reason="commonroad and lxd extras are not installed",
    )
    def test_simple_scenario_extraction_highd(self):
        result_dir = self.RESULT_DIR / "test_simple_scenario_extraction_highd"
        result_dir.mkdir(exist_ok=True)

        extractor = HighdExtractor(self.DATA_DIR)

        simple_scenarios = extractor.extract_simple_scenarios()

        _, s, _ = next(simple_scenarios[1])

        s.get_cr_interface()

        s.render(result_dir, dpi=600)
        s.render_gif(result_dir, dpi=600)


FRAME_RATE = 25
LANE_MARKINGS = {1: [8.51, 12.59, 16.43], 2: [21.00, 24.96, 28.80]}
LENGTH = 4.5
WIDTH = 2


def write_dataset(directory: Path, tracks: list[dict], duration: float) -> Path:
    """
    Write a dataset with vehicles at constant speed.

    tracks: Driving direction (1: to the left, 2: to the right), speed, x position of the center at the first frame,
    first and last frame. The ids start at 1.
    """
    data_dir = directory / "highD-dataset-v1.0" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "01_highway.png").touch()

    def write(name: str, rows: list[dict]) -> None:
        with (data_dir / f"01_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    write(
        "recordingMeta",
        [
            {
                "id": 1,
                "frameRate": FRAME_RATE,
                "locationId": 2,
                "duration": duration,
                "speedLimit": -1,
                "upperLaneMarkings": ";".join(map(str, LANE_MARKINGS[1])),
                "lowerLaneMarkings": ";".join(map(str, LANE_MARKINGS[2])),
            }
        ],
    )
    write(
        "tracksMeta",
        [
            {
                "id": i,
                "width": LENGTH,
                "height": WIDTH,
                "initialFrame": track["frames"][0],
                "finalFrame": track["frames"][1],
                "class": track.get("class", "Car"),
                "drivingDirection": track["direction"],
            }
            for i, track in enumerate(tracks, start=1)
        ],
    )
    rows = []
    for i, track in enumerate(tracks, start=1):
        v = track["v"] if track["direction"] == 2 else -track["v"]
        y = np.mean(LANE_MARKINGS[track["direction"]][:2]) - WIDTH / 2
        for step, frame in enumerate(range(track["frames"][0], track["frames"][1] + 1)):
            x = track["x"] + v * step / FRAME_RATE - LENGTH / 2
            rows.append(
                {
                    "frame": frame,
                    "id": i,
                    "x": round(x, 3),
                    "y": y,
                    "width": LENGTH,
                    "height": WIDTH,
                    "xVelocity": v,
                    "xAcceleration": 0.0,
                }
            )
    write("tracks", rows)
    return data_dir.parent


@pytest.mark.skipif(
    not (CR_AVAILABLE and LXD_AVAILABLE),
    reason="commonroad and lxd extras are not installed",
)
class TestHighdVehicles:
    """
    The scenario starts when the ego vehicle passes x = 50 m (to the right) or x = 400 m (to the left). With 30 m/s, it
    reaches its target after 10 s. The scenario is 25 % longer.
    """

    @pytest.mark.parametrize(("direction", "x_start"), [(1, 420), (2, 30)])
    def test_vehicles(self, tmp_path, direction, x_start):
        # The ego vehicle passes the start line at frame 18
        first_frame = 18
        sign = 1 if direction == 2 else -1

        def get_x(distance):
            return x_start + sign * distance

        tracks = [
            {"x": x_start, "frames": (1, 400)},
            {"x": get_x(50), "frames": (1, 400)},
            {"x": get_x(60), "frames": (1, 100)},
            {"x": get_x(-20), "frames": (200, 400)},
            # Appears after the ego vehicle has reached its target
            {"x": get_x(-20), "frames": (300, 400)},
            {"x": get_x(50), "frames": (1, 400), "direction": 3 - direction},
            {"x": get_x(10), "frames": (1, first_frame - 1)},
        ]
        tracks = [{"v": 30, "direction": direction, **track} for track in tracks]
        dataset = write_dataset(tmp_path, tracks, duration=20)

        _, scenario, error = HighdExtractor(dataset).get_specific_scenario(1, 1)

        assert error is None
        assert scenario.duration == pytest.approx(12.5, abs=0.1)
        assert scenario.ego_configuration.v0 == 30
        assert scenario.ego_configuration.start_x == pytest.approx(
            get_x(30 * (first_frame - 1) / FRAME_RATE), abs=0.02
        )

        # The vehicles in the other direction and before the start are missing
        expected_tracks = tracks[1:5]
        assert len(scenario.vehicles) == len(expected_tracks)

        for vehicle, track in zip(scenario.vehicles, expected_tracks, strict=True):
            assert vehicle.x.shape == (scenario.n_steps,)
            assert (vehicle.length, vehicle.width) == (LENGTH, WIDTH)
            assert vehicle.v0 == 30

            frames = first_frame + scenario.steps
            exists = (frames >= track["frames"][0]) & (frames <= track["frames"][1])
            expected_x = track["x"] + sign * 30 * (frames - track["frames"][0]) / (
                FRAME_RATE
            )
            assert vehicle.x == pytest.approx(
                np.where(exists, expected_x, np.nan), abs=2e-3, nan_ok=True
            )
            assert set(vehicle.v[exists]) == {30}
            assert set(vehicle.heading[exists]) == {0 if direction == 2 else np.pi}

    def test_recording_ends_before_the_scenario(self, tmp_path):
        tracks = [
            {"x": x, "v": 30, "direction": 2, "frames": (1, 290)} for x in (30, 80)
        ]
        dataset = write_dataset(tmp_path, tracks, duration=290 / FRAME_RATE)

        _, scenario, _ = HighdExtractor(dataset).get_specific_scenario(1, 1)

        (vehicle,) = scenario.vehicles
        assert vehicle.x.shape == (scenario.n_steps,)
        assert np.isnan(vehicle.x[-1])
        assert scenario.is_feasible()

    @pytest.mark.parametrize(
        ("changes", "expected_error"),
        [({"class": "Truck"}, "track_class_not_car"), ({"x": 60}, "track_too_short")],
    )
    def test_skipped_tracks(self, tmp_path, changes, expected_error):
        track = {"x": 30, "v": 30, "direction": 2, "frames": (1, 400), **changes}
        dataset = write_dataset(tmp_path, [track], duration=20)

        _, scenario, error = HighdExtractor(dataset).get_specific_scenario(1, 1)

        assert scenario is None
        assert error == expected_error


if __name__ == "__main__":
    tester = TestSimpleScenarioExtractor()
    tester.test_simple_scenario_extraction_highd()
