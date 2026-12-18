from __future__ import annotations

import json
import numpy as np
import pytest
import xml.etree.ElementTree as ET

from pathlib import Path
from PIL import Image, ImageChops

from simple_scenario import (
    Scenario,
    EgoConfiguration,
    Vehicle,
    CR_AVAILABLE,
    FromDataConfigError,
)
from simple_scenario.rendering import create_scenario_plot_ax, place_legend_below
from simple_scenario.road import SyntheticRoad, StraightSegment


class TestScenario:
    DATA_DIR = Path(__file__).parent / "assets"
    RESULT_DIR = Path(__file__).parent / "results" / "test_scenario"
    RESULT_DIR.mkdir(exist_ok=True)

    @staticmethod
    def _check_feasible(scenario: Scenario):
        if CR_AVAILABLE:
            assert scenario.is_feasible()
        else:
            with pytest.raises(ModuleNotFoundError):
                assert scenario.is_feasible()

    @staticmethod
    def _get_cr_interface(scenario: Scenario):
        if CR_AVAILABLE:
            scenario.get_cr_interface()
        else:
            with pytest.raises(ModuleNotFoundError):
                scenario.get_cr_interface()

    @staticmethod
    def _save_to_file(scenario: Scenario, result_dir: Path):
        if scenario._initialized_from_data:  # noqa: SLF001
            with pytest.raises(
                ValueError,
                match="Cannot save to config if the scenario has been initialized from data.",
            ):
                scenario.save(result_dir)
            with pytest.raises(
                ValueError,
                match="Cannot save to openx if the scenario has been initialized from data.",
            ):
                scenario.save(result_dir, mode="openx")
            with pytest.raises(
                ValueError,
                match="Cannot save to lanelet2 if the scenario has been initialized from data.",
            ):
                scenario.save(result_dir, mode="lanelet2")
        else:
            scenario.save(result_dir)
            scenario.save(result_dir, mode="openx")
            scenario.save(result_dir, mode="lanelet2")

        if CR_AVAILABLE:
            scenario.save(result_dir, mode="cr")
        else:
            with pytest.raises(ModuleNotFoundError):
                scenario.save(result_dir, mode="cr")

    @staticmethod
    def _get_world_positions(xosc_path: Path) -> list:
        root = ET.parse(xosc_path).getroot()  # noqa: S314
        return list(root.findall(".//WorldPosition"))

    @staticmethod
    def _minimal_openx_config(
        scenario_id: str,
        ego_z: float | None = None,
        vehicle_z: float | None = None,
    ) -> dict:
        config = {
            "scenario_id": scenario_id,
            "road": {
                "n_lanes": 2,
                "lane_width": 3.75,
                "segments": [{"length": 200, "heading": 0.0}],
                "speed_limit": 120,
                "x0": 0,
                "y0": 0,
            },
            "ego_configuration": {
                "start_lanelet_id": 1000,
                "start_s": 10,
                "start_t": 0,
                "target_s": 120,
                "target_t": 0,
                "v0": 10,
                "vehicle_type_name": "medium",
            },
            "vehicles": [
                {
                    "vehicle_id": 1,
                    "start_lanelet_id": 1000,
                    "start_s": 20,
                    "start_t": 0,
                    "v0": 8,
                    "vehicle_type_name": "medium",
                }
            ],
            "duration": 1.0,
            "dt": 0.2,
        }

        if ego_z is not None:
            config["ego_configuration"]["z"] = ego_z
        if vehicle_z is not None:
            config["vehicles"][0]["z"] = vehicle_z

        return config

    def test_scenario_creation(self):
        """
        Create a simple scenario in a pythonic way and save it to file (osm and json file!)
        """

        result_dir = self.RESULT_DIR / "test_scenario_creation"
        result_dir.mkdir(exist_ok=True)

        dt = 0.1
        duration = 10

        # Create road
        road = SyntheticRoad(3, 3.75, [StraightSegment(500, heading=0)])

        # Create ego configuration
        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000,
            start_s=50,
            start_t=0,
            v0=27.78,
            target_s=450,
            target_t=0,
        )
        ego_configuration.compile(road)

        # Create vehicles

        # A vehicle in front of the ego vehicle
        vehicle0_thw0 = 3
        vehicle0_start_s = (
            ego_configuration.start.s + ego_configuration.v0 * vehicle0_thw0
        )
        vehicle0 = Vehicle(
            0,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle0_start_s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        # A vehicle in front of vehicle 0
        vehicle1_thw0 = 3
        vehicle1_start_s = vehicle0.start.s + vehicle0.v0 * vehicle1_thw0
        vehicle1 = Vehicle(
            1,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle1_start_s,
            start_t=0,
            v0=vehicle0.v0,
        )

        # A vehicle on another lane
        vehicle2 = Vehicle(
            2,
            start_lanelet_id=1001,
            start_s=ego_configuration.start.s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        vehicles = [vehicle0, vehicle1, vehicle2]

        # Create scenario
        scenario = Scenario("test", road, ego_configuration, vehicles, duration, dt=dt)

        # Render overview
        scenario.render(result_dir, "default")
        scenario.render(result_dir, "clean", clean=True)
        # Render timestep
        scenario.render(result_dir, timestep=50, plot_name_suffix="timestep_50")
        # Render GIF
        scenario.render_gif(result_dir, dpi=300)

        # Test ax mode
        with create_scenario_plot_ax(
            result_dir, f"scenario_{scenario.id}_axmode"
        ) as ax:
            scenario.render(ax)

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_scenario_creation_big_road(self):
        """
        Create a simple scenario in a pythonic way and save it to file (osm and json file!)
        """

        result_dir = self.RESULT_DIR / "test_scenario_creation_big_road"
        result_dir.mkdir(exist_ok=True)

        dt = 0.1
        duration = 10

        # Create road
        road = SyntheticRoad(5, 3.75, [StraightSegment(500, heading=0)])

        # Create ego configuration
        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000,
            start_s=50,
            start_t=0,
            v0=27.78,
            target_s=450,
            target_t=0,
        )
        ego_configuration.compile(road)

        # Create vehicles

        # A vehicle in front of the ego vehicle
        vehicle0_thw0 = 3
        vehicle0_start_s = (
            ego_configuration.start.s + ego_configuration.v0 * vehicle0_thw0
        )
        vehicle0 = Vehicle(
            0,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle0_start_s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        # A vehicle in front of vehicle 0
        vehicle1_thw0 = 3
        vehicle1_start_s = vehicle0.start.s + vehicle0.v0 * vehicle1_thw0
        vehicle1 = Vehicle(
            1,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle1_start_s,
            start_t=0,
            v0=vehicle0.v0,
        )

        # A vehicle on another lane
        vehicle2 = Vehicle(
            2,
            start_lanelet_id=1001,
            start_s=ego_configuration.start.s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        vehicles = [vehicle0, vehicle1, vehicle2]

        # Create scenario
        scenario = Scenario(
            "test_big_road", road, ego_configuration, vehicles, duration, dt=dt
        )

        # Render overview
        scenario.render(result_dir, "default")
        scenario.render(result_dir, "clean", clean=True)
        # Render timestep
        scenario.render(result_dir, "timestep_50", timestep=50)
        # Render GIF
        scenario.render_gif(result_dir, dpi=300)

        # Test ax mode
        with create_scenario_plot_ax(
            result_dir, f"scenario_{scenario.id}_axmode"
        ) as ax:
            scenario.render(ax)

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_render_gif_height_is_rounded(self, tmp_path):
        """With this road length, height * dpi is slightly below a whole number."""
        road = SyntheticRoad(2, 3.5, [StraightSegment(610)], speed_limit=60)
        ego_configuration = EgoConfiguration(
            1001, 100, 0, target_s=241.524, target_t=0, v0=8.33
        )
        scenario = Scenario("gif", road, ego_configuration, [], duration=0.2)

        assert scenario.render_gif(tmp_path).exists()

    @pytest.mark.parametrize("crop_gif", [False, True])
    def test_render_gif_frames(self, tmp_path, crop_gif):
        config = json.loads((self.DATA_DIR / "a_example.json").read_text())
        scenario = Scenario.from_config({**config, "duration": 0.5})

        gif_file = scenario.render_gif(tmp_path, dpi=50, crop_gif=crop_gif)

        with Image.open(gif_file) as gif:
            assert gif.n_frames == 5
            full_size = (320, 240)
            assert (gif.size == full_size) != crop_gif
            # The white space is cropped except for a small border
            border = 2
            width, height = gif.size
            content_box = ImageChops.invert(gif.convert("RGB")).getbbox()
            expected_box = (border, border, width - border, height - border)
            assert (content_box == expected_box) == crop_gif

    def test_render_gif_keeps_legend(self, tmp_path, monkeypatch):
        """The legend must not change if a vehicle has no position anymore."""
        config = json.loads((self.DATA_DIR / "a_example.json").read_text())
        scenario = Scenario.from_config({**config, "duration": 0.5})
        scenario.vehicles[0].x[3:] = np.nan

        labels = []

        def record_labels(ax):
            place_legend_below(ax)
            labels.append([text.get_text() for text in ax.get_legend().get_texts()])

        monkeypatch.setattr(
            "simple_scenario.scenario.place_legend_below", record_labels
        )
        scenario.render_gif(tmp_path, dpi=50)

        expected_labels = ["Ego start", "Ego target"]
        expected_labels += [f"Vehicle {vehicle.id}" for vehicle in scenario.vehicles]
        assert labels == [expected_labels] * 5

    def test_load_from_config(self):
        result_dir = self.RESULT_DIR / "test_load_from_config"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "scenario_config.json"

        with config_file.open("r") as f:
            config = json.load(f)

        scenario = Scenario.from_config(config)

        scenario.render(result_dir, "from_config")

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_openx_export_with_z(self):
        result_dir = self.RESULT_DIR / "test_openx_export_with_z"
        result_dir.mkdir(exist_ok=True)

        scenario = Scenario.from_config(
            self._minimal_openx_config("test_openx_z", ego_z=1.25, vehicle_z=2.5)
        )
        scenario.save(result_dir, mode="openx")

        assert np.isclose(scenario.ego_configuration.start.z, 1.25)
        assert np.isclose(scenario.vehicles[0].start.z, 2.5)

        xosc_path = result_dir / "test_openx_z.xosc"
        world_positions = self._get_world_positions(xosc_path)
        z_values = [
            float(position.attrib["z"])
            for position in world_positions
            if "z" in position.attrib
        ]

        assert len(z_values) == len(world_positions)
        assert any(np.isclose(z, 1.25) for z in z_values)
        assert any(np.isclose(z, 2.5) for z in z_values)

    def test_openx_export_without_z_keeps_previous_behavior(self):
        result_dir = self.RESULT_DIR / "test_openx_export_without_z"
        result_dir.mkdir(exist_ok=True)

        scenario = Scenario.from_config(self._minimal_openx_config("test_openx_no_z"))
        scenario.save(result_dir, mode="openx")

        xosc_path = result_dir / "test_openx_no_z.xosc"
        world_positions = self._get_world_positions(xosc_path)

        assert all("z" not in position.attrib for position in world_positions)

    def test_load_from_config_file(self):
        result_dir = self.RESULT_DIR / "test_load_from_config_file"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "scenario_config.json"

        scenario = Scenario.from_config_file(config_file)

        scenario.render(result_dir, "from_config_file")

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_load_from_cr_xml(self):
        result_dir = self.RESULT_DIR / "test_load_from_config_file"
        result_dir.mkdir(exist_ok=True)

        xml = self.DATA_DIR / "ZAM_ValidationScenario+No+PaperScenario1-0_0_T-0.xml"

        if CR_AVAILABLE:
            scenario = Scenario.from_cr_xml(xml)

            scenario.render(result_dir, "from_cr_xml")

            # Save to file
            self._save_to_file(scenario, result_dir)

            # Check feasibility
            self._check_feasible(scenario)
        else:
            with pytest.raises(ModuleNotFoundError):
                scenario = Scenario.from_cr_xml(xml)

    def test_load_from_x_config(self):
        result_dir = self.RESULT_DIR / "test_load_from_x_config"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "scenario_config.json"

        with config_file.open("r") as f:
            config = json.load(f)

        scenario = Scenario.from_x(config)

        scenario.render(result_dir, "from_x_config")

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_load_from_x_config_file(self):
        result_dir = self.RESULT_DIR / "test_load_from_x_config_file"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "scenario_config.json"

        scenario = Scenario.from_x(config_file)

        scenario.render(result_dir, "from_x_config_file")

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_load_from_x_unknown_file_type(self):
        with pytest.raises(ValueError, match=r"\.yaml"):
            Scenario.from_x("scenario.yaml")

    def test_load_from_x_cr_xml(self):
        result_dir = self.RESULT_DIR / "test_load_from_x_cr_xml"
        result_dir.mkdir(exist_ok=True)

        xml = self.DATA_DIR / "ZAM_ValidationScenario+No+PaperScenario1-0_0_T-0.xml"

        if CR_AVAILABLE:
            scenario = Scenario.from_x(xml)

            scenario.render(result_dir, "from_x_cr_xml")

            # Get cr interface
            self._get_cr_interface(scenario)

            # Save to file
            self._save_to_file(scenario, result_dir)

            # Check feasibility
            self._check_feasible(scenario)
        else:
            with pytest.raises(ModuleNotFoundError):
                scenario = Scenario.from_x(xml)

    def test_load_from_x_object(self):
        result_dir = self.RESULT_DIR / "test_load_from_x_object"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "scenario_config.json"

        scenario = Scenario.from_x(config_file)
        same_scenario = Scenario.from_x(scenario)

        same_scenario.render(result_dir, "test_load_from_x_object")

        # Get cr interface
        self._get_cr_interface(scenario)

        # Save to file
        self._save_to_file(scenario, result_dir)

        # Check feasibility
        self._check_feasible(scenario)

    def test_scenario_cr_interface(self):
        """
        Create a simple scenario in a pythonic way and save it to file (osm and json file!)
        """

        dt = 0.1
        duration = 10

        # Create road
        road = SyntheticRoad(3, 3.75, [StraightSegment(500, heading=0)])

        # Create ego configuration
        ego_configuration = EgoConfiguration(
            start_lanelet_id=1000,
            start_s=50,
            start_t=0,
            v0=27.78,
            target_s=450,
            target_t=0,
        )
        ego_configuration.compile(road)

        # Create vehicles

        # A vehicle in front of the ego vehicle
        vehicle0_thw0 = 3
        vehicle0_start_s = (
            ego_configuration.start.s + ego_configuration.v0 * vehicle0_thw0
        )
        vehicle0 = Vehicle(
            0,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle0_start_s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        # A vehicle in front of vehicle 0
        vehicle1_thw0 = 3
        vehicle1_start_s = vehicle0.start.s + vehicle0.v0 * vehicle1_thw0
        vehicle1 = Vehicle(
            1,
            start_lanelet_id=ego_configuration.start.lanelet_id,
            start_s=vehicle1_start_s,
            start_t=0,
            v0=vehicle0.v0,
        )

        # A vehicle on another lane
        vehicle2 = Vehicle(
            2,
            start_lanelet_id=1001,
            start_s=ego_configuration.start.s,
            start_t=0,
            v0=ego_configuration.v0,
        )

        vehicles = [vehicle0, vehicle1, vehicle2]

        # Create scenario
        scenario = Scenario("test", road, ego_configuration, vehicles, duration, dt=dt)

        # Get cr interface
        self._get_cr_interface(scenario)

        # Check feasibility
        self._check_feasible(scenario)

    def test_heading_calcuation_standstill(self):
        config_json = self.DATA_DIR / "scenario_standstill.json"
        scenario = Scenario.from_x(config_json)

        assert np.all(scenario.vehicles[0].heading != 0)
        self._get_cr_interface(scenario)

        self._check_feasible(scenario)


class TestReuse:
    """Parts of a scenario may be used in other scenarios as well."""

    @staticmethod
    def _create_scenario(ego_configuration, vehicles, duration=4, **kwargs):
        road = SyntheticRoad(3, 3.75, [StraightSegment(500)], **kwargs)
        return Scenario("test", road, ego_configuration, vehicles, duration)

    @staticmethod
    def _create_ego_configuration():
        return EgoConfiguration(
            start_lanelet_id=1000, start_s=0, start_t=0, target_s=400, target_t=0
        )

    @staticmethod
    def _create_vehicle(**kwargs):
        return Vehicle(7, start_lanelet_id=1000, start_s=50, start_t=0, v0=20, **kwargs)

    def test_on_another_road(self):
        ego_configuration = self._create_ego_configuration()
        vehicle = self._create_vehicle()

        first = self._create_scenario(ego_configuration, [vehicle])
        second = self._create_scenario(ego_configuration, [vehicle], 6, x0=1000)

        assert first.vehicles[0].x.shape == (40,)
        assert first.vehicles[0].x[0] == pytest.approx(50)
        assert first.ego_configuration.start.x == pytest.approx(0)

        assert second.vehicles[0].x.shape == (60,)
        assert second.vehicles[0].x[0] == pytest.approx(1050)
        assert second.ego_configuration.start.x == pytest.approx(1000)

    def test_given_parts_are_not_shared(self):
        """Changing the given objects afterwards must not change the scenario."""
        ego_configuration = self._create_ego_configuration()
        vehicle = self._create_vehicle()
        scenario = self._create_scenario(ego_configuration, [vehicle])

        assert scenario.vehicles[0] is not vehicle
        assert scenario.ego_configuration is not ego_configuration

        road = SyntheticRoad(3, 3.75, [StraightSegment(500)], x0=1000)
        vehicle.compile(road, 2, 0.1)
        ego_configuration.compile(road)

        assert scenario.vehicles[0].x.shape == (40,)
        assert scenario.vehicles[0].x[0] == pytest.approx(50)
        assert scenario.ego_configuration.start.x == pytest.approx(0)

    def test_compile_again(self):
        """The positions of the first road must not be mistaken for the given ones."""
        ego_configuration = self._create_ego_configuration()
        vehicle = self._create_vehicle()
        for x0 in (0, 1000):
            road = SyntheticRoad(3, 3.75, [StraightSegment(500)], x0=x0)
            vehicle.compile(road, 4, 0.1)
            ego_configuration.compile(road)
            assert vehicle.x[0] == pytest.approx(x0 + 50)
            assert vehicle.start.x == pytest.approx(x0 + 50)
            assert ego_configuration.start.x == pytest.approx(x0)

    def test_vehicle_from_data(self):
        """The config of a scenario cannot contain data, even if only one vehicle has some."""
        data = np.ones(40)
        vehicle = Vehicle.from_data(8, 100 * data, -5 * data, 0 * data, data, 0 * data)
        scenario = self._create_scenario(
            self._create_ego_configuration(), [self._create_vehicle(), vehicle]
        )
        assert scenario.vehicles[1] is vehicle
        with pytest.raises(FromDataConfigError):
            _ = scenario.config

    def test_copy_of_data(self):
        data = np.ones(40)
        vehicle = Vehicle.from_data(8, 100 * data, -5 * data, 0 * data, data, 0 * data)
        road = SyntheticRoad(3, 3.75, [StraightSegment(500)])
        options = {
            "reference_to_map": "Town10HD",
            "carla_metrics": ["collision"],
            "stop_on_ego_route_complete": True,
        }
        scenario = Scenario(
            "test",
            road,
            self._create_ego_configuration(),
            [vehicle],
            4,
            from_data=True,
            **options,
        )
        copy = scenario.copy()

        assert copy.id == "test_copy"
        assert copy.vehicles[0] is not vehicle
        assert copy.vehicles[0].x == pytest.approx(vehicle.x)
        assert copy.ego_configuration.start.x == scenario.ego_configuration.start.x
        for name, value in options.items():
            assert copy._config[name] == value  # noqa: SLF001
        assert scenario.copy(including_vehicles=False).vehicles == []


class TestSavedConfig:
    """The saved config keeps its format and has the given positions, not those that follow from them."""

    DEMO_DIR = Path(__file__).parents[1] / "demo"
    POSITION_KEYS = [
        "start_lanelet_id",
        "start_s",
        "start_t",
        "start_x",
        "start_y",
        "start_lat",
        "start_lon",
        "z",
        "target_lanelet_id",
        "target_s",
        "target_t",
        "target_x",
        "target_y",
        "target_lat",
        "target_lon",
    ]
    EGO_CONFIGURATION_KEYS = [
        *POSITION_KEYS,
        "v0",
        "vehicle_type_name",
        "length",
        "width",
        "v_lon_max",
        "a_lon_min",
        "a_lon_max",
        "controller",
    ]
    VEHICLE_KEYS = [
        "vehicle_id",
        *POSITION_KEYS,
        "v0",
        "a0",
        "a_delay",
        "a_profile",
        "lc_direction",
        "lc_delay",
        "lc_duration",
        "lc_type",
        "lc_vy",
        "inverse_driving_direction",
        "vehicle_type_name",
        "length",
        "width",
        "from_data",
        "depends_on_ego",
        "duration",
    ]

    @pytest.mark.parametrize(
        "config_file",
        sorted([*DEMO_DIR.glob("*.json"), *DEMO_DIR.glob("examples/*.json")]),
        ids=lambda config_file: config_file.stem,
    )
    def test_round_trip(self, config_file, tmp_path):
        given = json.loads(config_file.read_text())
        scenario = Scenario.from_config_file(config_file)
        scenario.save(tmp_path, "config")
        saved_file = tmp_path / f"{scenario.id}.json"
        saved = json.loads(saved_file.read_text())

        parts = [
            (
                saved["ego_configuration"],
                given["ego_configuration"],
                self.EGO_CONFIGURATION_KEYS,
            )
        ]
        parts += [
            (saved_vehicle, given_vehicle, self.VEHICLE_KEYS)
            for saved_vehicle, given_vehicle in zip(
                saved["vehicles"], given["vehicles"], strict=True
            )
        ]
        for saved_part, given_part, keys in parts:
            assert list(saved_part) == keys
            assert {key: saved_part[key] for key in given_part} == given_part
            for key in self.POSITION_KEYS:
                assert saved_part[key] == given_part.get(key)

        again_dir = tmp_path / "again"
        again_dir.mkdir()
        Scenario.from_config(scenario.config).save(again_dir, "config")
        assert (again_dir / saved_file.name).read_text() == saved_file.read_text()


if __name__ == "__main__":
    tester = TestScenario()
    tester.test_scenario_creation()
