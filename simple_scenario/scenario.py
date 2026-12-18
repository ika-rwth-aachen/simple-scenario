from __future__ import annotations

import io
import json
import matplotlib.pyplot as plt
import numpy as np

from copy import deepcopy
from loguru import logger
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path
from PIL import Image, ImageChops, ImageOps
from tqdm import tqdm

from . import CR_AVAILABLE

if CR_AVAILABLE:
    from commonroad_dc import pycrcc
    from commonroad.common.solution import VehicleType
    from commonroad.scenario.state import KSState
    from commonroad.scenario.trajectory import Trajectory
    from commonroad_dc.boundary import boundary
    from commonroad_dc.collision.trajectory_queries.trajectory_queries import (
        obb_enclosure_polygons_static,
    )
    from commonroad_dc.feasibility.feasibility_checker import trajectory_feasibility
    from commonroad_dc.feasibility.vehicle_dynamics import (
        VehicleDynamics,
        VehicleParameterMapping,
    )

    from .commonroad_interface import CommonroadInterface, read_cr_xml

from .from_data_config_error import FromDataConfigError
from .ego_configuration import EgoConfiguration
from .openscenario import create_openscenario
from .rendering import Renderable, get_rcParams, place_legend_below
from .road import (
    SyntheticRoad,
    StraightSegment,
    ClothoidSegment,
    ArcSegment,
    MappedRoad,
    PolylineSegment,
)
from .trajectory import count_steps
from .vehicle import Vehicle


class Scenario(Renderable):
    COMPILE_MODES = (
        "config",  # Such that it can be used to init again with Scenario.from_config()
        "cr",  # Save to commroad xml
        "openx",
        "lanelet2",
    )

    def __init__(
        self,
        scenario_id: str,
        road: SyntheticRoad,
        ego_configuration: EgoConfiguration,
        vehicles: list[Vehicle] | None,
        duration: float,
        dt: float = 0.1,
        from_data: bool = False,
        check_feasibility: bool = False,
        reference_to_map: str | Path | None = None,
        carla_metrics: list[str] | None = None,
        stop_on_ego_route_complete: bool = False,
    ) -> None:
        logger.info(f"Create simple scenario '{scenario_id}'")

        if abs(round(duration / dt) - duration / dt) > 1e-6:
            msg = "'duration' must be a multiple of 'dt'."
            raise ValueError(msg)

        if vehicles is None:
            vehicles = []

        vehicle_ids = [vehicle.id for vehicle in vehicles]
        if len(set(vehicle_ids)) != len(vehicle_ids):
            msg = f"There are multiple vehicles with the same id. (Unique IDs: {set(vehicle_ids)}, all IDs: {vehicle_ids})"
            raise ValueError(msg)

        if isinstance(reference_to_map, Path):
            reference_to_map = str(reference_to_map)

        # Save parameter values in config
        self._config = {
            "scenario_id": scenario_id,
            "road": road.config,
            "ego_configuration": ego_configuration.config,
            "vehicles": [v.config for v in vehicles],
            "duration": duration,
            "dt": dt,
            "reference_to_map": reference_to_map,
            "carla_metrics": carla_metrics,
            "stop_on_ego_route_complete": stop_on_ego_route_complete,
        }

        self._scenario_id = scenario_id
        self._road = road
        self._ego_configuration = ego_configuration
        self._vehicles = vehicles
        self._duration = duration
        self._dt = dt
        self._reference_to_map = reference_to_map
        self._carla_metrics = carla_metrics
        self._stop_on_ego_route_complete = stop_on_ego_route_complete

        # CR interface
        self._cr_interface = None

        self._compile()

        # The config cannot contain data
        self._initialized_from_data = from_data or any(
            vehicle.initialized_from_data for vehicle in self._vehicles
        )

        # Results of is_feasible() for each combination of checks
        self._is_feasible = {}
        if check_feasibility:
            self.is_feasible()

    def __str__(self) -> str:
        return f"<Scenario {self._scenario_id} ({self._duration:.2f}s, dt: {self._dt:.2f}s, {len(self._vehicles)} vehicles)>"

    def __repr__(self) -> str:
        return self.__str__()

    def copy(
        self, copied_scenario_id_suffix: str = "copy", including_vehicles: bool = True
    ) -> Scenario:
        try:
            scenario_config_empty = deepcopy(self.config)
            scenario_config_empty["scenario_id"] += f"_{copied_scenario_id_suffix}"
            if not including_vehicles:
                scenario_config_empty["vehicles"] = []
            scenario_copy = Scenario.from_config(scenario_config_empty)

        except FromDataConfigError:
            # Scenario has been created from data, cannot use config
            scenario_copy = Scenario(
                scenario_id=f"{self._scenario_id}_{copied_scenario_id_suffix}",
                road=self._road.copy(),
                ego_configuration=self._ego_configuration.copy(),
                vehicles=[vehicle.copy() for vehicle in self._vehicles]
                if including_vehicles
                else None,
                duration=self._duration,
                dt=self._dt,
                from_data=True,
                reference_to_map=self._reference_to_map,
                carla_metrics=deepcopy(self._carla_metrics),
                stop_on_ego_route_complete=self._stop_on_ego_route_complete,
            )
        return scenario_copy

    @property
    def config(self) -> dict:
        if self._initialized_from_data:
            msg = "Not possible to access config when initialized from data."
            raise FromDataConfigError(msg)
        return self._config

    @classmethod
    def from_x(
        cls, scenario_or_config_or_file: Scenario | Path | str | dict
    ) -> Scenario:
        """
        Magic function that determines input.
        """

        if isinstance(scenario_or_config_or_file, cls):
            scenario = scenario_or_config_or_file

        elif isinstance(scenario_or_config_or_file, dict):
            scenario = cls.from_config(scenario_or_config_or_file)

        elif isinstance(scenario_or_config_or_file, Path | str):
            scenario_or_config_or_file = Path(scenario_or_config_or_file)

            if scenario_or_config_or_file.suffix == ".json":
                scenario = cls.from_config_file(scenario_or_config_or_file)

            elif scenario_or_config_or_file.suffix == ".xml":
                scenario = cls.from_cr_xml(scenario_or_config_or_file)

            else:
                msg = f"Unknown file type: {scenario_or_config_or_file.suffix}. Need .json or .xml."
                raise ValueError(msg)

        else:
            msg = "Invalid value for 'scenario_or_config_or_file'."
            raise TypeError(msg)

        return scenario

    @classmethod
    def from_config_file(cls, config_file: tuple[str, Path]) -> Scenario:
        """
        Load from a json config file.
        """

        if not isinstance(config_file, Path | str):
            msg = "Wrong input type for config_file. Please provide a str or Path to the json."
            raise TypeError(msg)

        config_file = Path(config_file)

        if config_file.suffix != ".json":
            msg = "Please provid a path to a json file as config_file."
            raise TypeError(msg)

        with config_file.open("r") as f:
            config = json.load(f)

        # Relative to absolute paths
        if "from" in config.get("road", {}):
            for map_file_key in ("lanelet2_map_file", "opendrive_map_file"):
                map_file = config["road"]["from"].get(map_file_key, None)
                if map_file is not None:
                    config["road"]["from"][map_file_key] = (
                        config_file.parent / map_file
                    ).resolve()

        scenario = cls.from_config(config)

        return scenario

    @classmethod
    def from_config(cls, config: dict) -> Scenario:
        """
        All input paramters of all init functions of road, vehicles etc
        """

        compiled_config = deepcopy(config)

        # -- Road --
        # Check whether it is a real road or synthetic road
        # real road uses "from"
        is_real_road = (
            len(compiled_config["road"]) == 1 and "from" in compiled_config["road"]
        )

        if is_real_road:
            road = MappedRoad(**compiled_config["road"]["from"])

        else:
            if len(config["road"]["segments"]) == 1:
                segment_config = config["road"]["segments"][0]
                segment_class = (
                    PolylineSegment if "ref_line" in segment_config else StraightSegment
                )
                segments = [segment_class(**segment_config)]
            elif len(config["road"]["segments"]) == 3:
                segments = [
                    StraightSegment(**config["road"]["segments"][0]),
                    ClothoidSegment(**config["road"]["segments"][1]),
                    ArcSegment(**config["road"]["segments"][2]),
                ]
            else:
                msg = "Only 1 or 3 segments road segments are supported via config."
                raise ValueError(msg)
            compiled_config["road"]["segments"] = segments

            road = SyntheticRoad(**compiled_config["road"])

        compiled_config["road"] = road

        # -- Ego configuration --
        ego_configuration = EgoConfiguration(**config["ego_configuration"])
        compiled_config["ego_configuration"] = ego_configuration

        # -- Vehicles --
        if "vehicles" in config:
            vehicles = [
                Vehicle(**vehicle_config) for vehicle_config in config["vehicles"]
            ]
        else:
            vehicles = []
        compiled_config["vehicles"] = vehicles

        # -- openDRIVE reference --
        if config.get("reference_to_map"):
            compiled_config["reference_to_map"] = config["reference_to_map"]

        # -- CARLA metrics --
        if config.get("carla_metrics"):
            compiled_config["carla_metrics"] = config["carla_metrics"]

        # -- Stop on ego route complete --
        if config.get("stop_on_ego_route_complete") is not None:
            compiled_config["stop_on_ego_route_complete"] = config[
                "stop_on_ego_route_complete"
            ]

        # -- Scenario --
        scenario = cls(**compiled_config)

        return scenario

    @classmethod
    def from_cr_xml(cls, cr_xml_path: str | Path) -> Scenario:
        if not isinstance(cr_xml_path, Path | str):
            msg = "Wrong input type for cr_xml_path. Please provide a str or Path to the xml."
            raise TypeError(msg)

        cr_xml_path = Path(cr_xml_path)

        if cr_xml_path.suffix != ".xml":
            msg = f"Wrong file type. Need xml. Have: {cr_xml_path.suffix}."
            raise ValueError(msg)

        if not cr_xml_path.exists():
            msg = f"File at cr_xml_path={cr_xml_path} does not exist."
            raise FileNotFoundError(msg)

        if not CR_AVAILABLE:
            msg = "Please install the commonroad extra to use this feature. `pip install simple_scenario[commonroad]`"
            raise ModuleNotFoundError(msg)

        return cls(**read_cr_xml(cr_xml_path), from_data=True)

    def _compile(self) -> None:
        """
        Create absolute cartesian trajectories
        """

        # Always compile copies: the given objects may be used in other scenarios
        # or changed by the caller afterwards. Vehicles from data are not compiled.
        self._ego_configuration = self._ego_configuration.copy()
        self._ego_configuration.compile(self._road)

        self._vehicles = [
            vehicle if vehicle.initialized_from_data else vehicle.copy()
            for vehicle in self._vehicles
        ]
        for vehicle in self._vehicles:
            if not vehicle.initialized_from_data:
                vehicle.compile(self._road, self._duration, self._dt)

    @property
    def id(self) -> str:
        return self._scenario_id

    @property
    def road(self) -> SyntheticRoad:
        return self._road

    @property
    def ego_configuration(self) -> EgoConfiguration:
        return self._ego_configuration

    @property
    def vehicles(self) -> list[Vehicle]:
        return self._vehicles

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def carla_metrics(self) -> list[dict] | None:
        """
        Criteria of the CARLA scenario runner, see tutorials/tuto-carla-metrics.md.
        """
        return self._carla_metrics

    @property
    def stop_on_ego_route_complete(self) -> bool:
        """
        True, if the OpenSCENARIO simulation stops when the ego vehicle has reached its target.
        """
        return self._stop_on_ego_route_complete

    @property
    def step_start(self) -> int:
        """
        The first step of the scenario.
        """
        return 0

    @property
    def step_end(self) -> int:
        """
        The last step of the scenario. (Index, hint: If you are using )
        """
        return self.n_steps - 1

    @property
    def n_steps(self) -> int:
        """
        Total number of steps in the scenario.
        """
        return count_steps(self._duration, self._dt)

    @property
    def steps(self) -> np.ndarray:
        """
        Array with all steps (step indices) in the scenario.
        """
        return np.arange(self.step_start, self.step_end + 1)

    def get_boundary_rect(
        self, show_full_road: bool = False
    ) -> tuple[float, float, float, float]:
        # Ego configuration
        xmin, ymin, xmax, ymax = self._ego_configuration.get_boundary_rect()

        # Vehicles
        for vehicle in self._vehicles:
            vehicle_xmin, vehicle_ymin, vehicle_xmax, vehicle_ymax = (
                vehicle.get_boundary_rect()
            )
            if np.isnan([vehicle_xmin, vehicle_ymin, vehicle_xmax, vehicle_ymax]).any():
                continue
            xmin = min(xmin, vehicle_xmin)
            ymin = min(ymin, vehicle_ymin)
            xmax = max(xmax, vehicle_xmax)
            ymax = max(ymax, vehicle_ymax)

        # Road
        if show_full_road:
            road_xmin, road_ymin, road_xmax, road_ymax = self._road.get_boundary_rect()
            xmin = min(xmin, road_xmin)
            ymin = min(ymin, road_ymin)
            xmax = max(xmax, road_xmax)
            ymax = max(ymax, road_ymax)

        return (xmin, ymin, xmax, ymax)

    @property
    def cr_interface(self) -> None:
        msg = "The cr_interface property is deprecated, because it is slow and slows down debugging. Use get_cr_interface() instead."
        raise RuntimeError(msg)

    def get_cr_interface(self) -> CommonroadInterface:
        if not CR_AVAILABLE:
            msg = "Please install the commonroad extra for this feature: pip install simple_scenario[commonroad]"
            raise ModuleNotFoundError(msg)

        if self._cr_interface is None:
            self._cr_interface = self._create_cr_interface()
        return self._cr_interface

    def _create_cr_interface(self) -> CommonroadInterface:
        commonroad_interface = CommonroadInterface(
            self._config, self._ego_configuration, self._vehicles, self._road
        )

        return commonroad_interface

    def is_feasible(
        self, check_trajectories: bool = True, check_collision: bool = True
    ) -> bool:
        checks = (check_trajectories, check_collision)
        if checks not in self._is_feasible:
            self._is_feasible[checks] = self.check_feasibility(*checks)
        return self._is_feasible[checks]

    def check_feasibility(  # noqa: PLR0912
        self, check_trajectories: bool = True, check_collision: bool = True
    ) -> bool:
        logger.debug(f"Scenario '{self._scenario_id}': Check feasibility")

        if not CR_AVAILABLE:
            msg = "Please install the commonroad extra to use this feature. `pip install simple_scenario[commonroad]`"
            raise ModuleNotFoundError(msg)

        if check_trajectories:
            allowed_error_posx = 5e-2  # 5cm
            allowed_error_posy = 5e-2  # 5cm
            allowed_error_orientation = 3e-2

            vehicle_dynamic = VehicleDynamics.KS(VehicleType.BMW_320i)
            vehicle_parameters = VehicleParameterMapping.from_vehicle_type(
                VehicleType.BMW_320i
            )
            l_wb = vehicle_parameters.a + vehicle_parameters.b

            for vehicle in self._vehicles:
                valid_mask = ~np.isnan(vehicle.x) & ~np.isnan(vehicle.y)
                # A single state cannot contradict the vehicle dynamics
                if np.count_nonzero(valid_mask) < 2:
                    continue

                x = vehicle.x[valid_mask]
                y = vehicle.y[valid_mask]
                heading = vehicle.heading[valid_mask]
                v = vehicle.v[valid_mask]

                psi_dot = np.diff(heading, append=heading[-1]) / self._dt
                safe_v = np.nan * np.ones_like(v)
                safe_v[~np.isclose(v, 0, atol=1e-3)] = v[~np.isclose(v, 0, atol=1e-3)]
                steering_angle = np.arctan(np.divide(psi_dot * l_wb, safe_v))
                steering_angle[np.isnan(steering_angle)] = 0.0

                new_state_list = []
                for i, _ in enumerate(x):
                    new_state_list.append(
                        KSState(
                            position=np.array((x[i], y[i])),
                            steering_angle=steering_angle[i],
                            velocity=v[i],
                            orientation=heading[i],
                            time_step=i,
                        )
                    )

                object_trajectory = Trajectory(0, new_state_list)
                feasible, _ = trajectory_feasibility(
                    object_trajectory,
                    vehicle_dynamic,
                    self._dt,
                    e=np.array(
                        [
                            allowed_error_posx,
                            allowed_error_posy,
                            allowed_error_orientation,
                        ]
                    ),
                )

                if not feasible:
                    msg = f"scenario '{self._scenario_id}': Not feasible, because of trajectory."
                    logger.error(msg)
                    return False

        if check_collision:
            # Check collision (see https://gitlab.ika.rwth-aachen.de/lva/scenario-sim-env/-/blob/main/scenario_sim_env/simulation_core.py?ref_type=heads#L217)
            cr_scenario = self.get_cr_interface().scenario

            # Road
            road_inclusion_polygon_group = boundary.create_road_polygons(
                cr_scenario,
                method="lane_polygons",
                buffer=1,
                resample=1,
                triangulate=False,
            )
            _, road_boundary_collision_object = boundary.create_road_boundary_obstacle(
                cr_scenario
            )

            # Collision objects
            for timestep in self.steps:
                # Create collision objects
                collision_objs = []
                for do in cr_scenario.dynamic_obstacles:
                    # Vehicles may appear later or disappear earlier
                    state = do.state_at_time(timestep)
                    if state is None:
                        continue

                    collision_obj = pycrcc.RectOBB(
                        do.obstacle_shape.length / 2,
                        do.obstacle_shape.width / 2,
                        state.orientation,
                        state.position[0],
                        state.position[1],
                    )
                    collision_objs.append(collision_obj)

                    # From then on, vehicles have to cross the road boundary to leave the road
                    is_first_timestep = timestep == do.initial_state.time_step
                    is_offroad = road_boundary_collision_object.collide(
                        collision_obj
                    ) or (
                        is_first_timestep
                        and not obb_enclosure_polygons_static(
                            road_inclusion_polygon_group, collision_obj
                        )[0]
                    )

                    if is_offroad:
                        msg = f"scenario '{self._scenario_id}': Not feasible, because of offroad (timestep: {timestep})."
                        logger.error(msg)
                        return False

                for collision_obj in collision_objs:
                    # Check vehicle collision

                    for other_collision_obj in collision_objs:
                        if collision_obj is other_collision_obj:
                            continue

                        is_collision = collision_obj.collide(other_collision_obj)

                        if is_collision:
                            msg = f"scenario '{self._scenario_id}': Not feasible, because of collision (timestep: {timestep})."
                            logger.error(msg)
                            return False

        return True

    def render(
        self,
        plot_dir_or_ax: Path | plt.Axes,
        plot_name_suffix: str | None = None,
        dpi: int = 600,
        figw: int = 9,
        figh: int = 9,
        clean: bool = False,
        *args,
        **kwargs,
    ) -> None:
        plot_name = f"{self._scenario_id}"
        if plot_name_suffix:
            plot_name += f"_{plot_name_suffix}"

        super().render(
            plot_dir_or_ax,
            *args,
            plot_name=plot_name,
            dpi=dpi,
            figw=figw,
            figh=figh,
            clean=clean,
            **kwargs,
        )

    def _plot_in_ax(
        self,
        ax: plt.Axes,
        timestep: int | None = None,
        include_traces: bool = False,
    ) -> None:
        # Plot road
        self._road.render(ax)

        # Plot ego configuration
        self._ego_configuration.render(ax)

        # Plot vehicles and their trajectories
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i_vehicle, vehicle in enumerate(self._vehicles):
            vehicle.render(
                ax,
                timestep=timestep,
                include_trace=include_traces,
                color=colors[i_vehicle % len(colors)],
            )

    def _format_ax(
        self,
        ax: plt.Axes,
        timestep: int | None = None,
        include_traces: bool = False,  # noqa: ARG002
    ) -> None:
        # Set axis limits
        margin = 10
        xmin, ymin, xmax, ymax = self.get_boundary_rect()
        ax.set_xlim(xmin - margin, xmax + margin)
        ax.set_ylim(ymin - margin, ymax + margin)

        title = f"Scenario '{self._scenario_id}'"
        if timestep is not None:
            title += f" ({timestep * self._dt:.1f}s)"
        ax.set_title(title)

        ax.legend()

        ax.set_aspect("equal")

    def render_gif(
        self,
        save_dir: Path,
        include_traces: bool = True,
        plot_name_suffix: str = "",
        dpi: int = 300,
        crop_gif: bool = True,
    ) -> Path:
        logger.debug(f"Create gif of scenario '{self._scenario_id}'")

        if isinstance(self._road, MappedRoad):
            msg = "Cannot create gif of mapped road. (Would work, but takes a long time, because the road may be very large.)"
            raise NotImplementedError(msg)

        save_dir = Path(save_dir)

        frames = []
        boxes = []
        for timestep in tqdm(self.steps, desc="Creating gif frames"):
            frame = self._create_gif_frame(timestep, include_traces, dpi)
            # Crop right away, because all frames together need a lot of memory
            box = (
                ImageChops.invert(frame).getbbox() if crop_gif else (0, 0, *frame.size)
            )
            frames.append(frame.crop(box))
            boxes.append(box)
        frames = self._align_gif_frames(frames, boxes)
        if crop_gif:
            border = round(0.05 * dpi)
            frames = [ImageOps.expand(frame, border, "white") for frame in frames]
        frames = self._quantize_gif_frames(frames)

        plot_name = f"{self._scenario_id}"
        if plot_name_suffix:
            plot_name += f"_{plot_name_suffix}"

        gif_filepath = save_dir / f"{plot_name}.gif"

        logger.debug(f"Start gif file creation: {gif_filepath}")
        # Create the GIF file
        with io.BytesIO() as gif_buffer:
            frames[0].save(
                gif_buffer,
                save_all=True,
                append_images=frames[1:],
                format="gif",
                loop=0,
            )
            gif_file_content = gif_buffer.getvalue()

        with gif_filepath.open("wb") as f:
            f.write(gif_file_content)

        logger.debug(f"Successfully created gif file: {gif_filepath}")

        return gif_filepath

    def _create_gif_frame(
        self, timestep: int, include_traces: bool, dpi: int
    ) -> Image.Image:
        with plt.rc_context(get_rcParams(dpi=dpi, hide_ticks=True)):
            f, ax = plt.subplots(dpi=dpi, facecolor="white")
            self._plot_in_ax(ax, timestep, include_traces)
            self._format_ax(ax, timestep, include_traces)

            canvas = FigureCanvasAgg(f)
            place_legend_below(ax)
            canvas.draw()
            plt.close(f)

            return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")

    @staticmethod
    def _align_gif_frames(
        frames: list[Image.Image], boxes: list[tuple[int, int, int, int]]
    ) -> list[Image.Image]:
        """
        Give all frames the same size, so that the content does not jump.
        """
        left, top = (min(box[i] for box in boxes) for i in (0, 1))
        right, bottom = (max(box[i] for box in boxes) for i in (2, 3))

        aligned_frames = []
        for frame, box in zip(frames, boxes, strict=True):
            aligned_frame = Image.new("RGB", (right - left, bottom - top), "white")
            aligned_frame.paste(frame, (box[0] - left, box[1] - top))
            aligned_frames.append(aligned_frame)
        return aligned_frames

    @staticmethod
    def _quantize_gif_frames(frames: list[Image.Image]) -> list[Image.Image]:
        """
        Give all frames one palette, so that the GIF stores only the pixels that change
        between frames. With a palette per frame (Pillow's default), it is several times larger.
        """
        # Sample the colors of all frames at a quarter of the resolution to save memory
        width, height = (max(1, size // 4) for size in frames[0].size)
        sample = Image.new("RGB", (width, height * len(frames)))
        for i, frame in enumerate(frames):
            sample.paste(
                frame.resize((width, height), Image.Resampling.NEAREST), (0, i * height)
            )
        palette = sample.quantize(128, method=Image.Quantize.FASTOCTREE)

        def to_palette(image: Image.Image) -> Image.Image:
            return image.quantize(palette=palette, dither=Image.Dither.NONE)

        frames = [to_palette(frame) for frame in frames]

        # The palette mixes white with light gray. Keep the background pure white.
        white = to_palette(Image.new("RGB", (1, 1), "white")).getpixel((0, 0))
        colors = palette.getpalette()
        colors[3 * white : 3 * white + 3] = [255, 255, 255]
        for frame in frames:
            frame.putpalette(colors)
        return frames

    def save(self, result_dir: Path | str | list, mode: str = "config") -> None:
        """
        modes: see self.COMPILE_MODES
        """

        if mode not in self.COMPILE_MODES:
            msg = "Compile mode not available"
            raise ValueError(msg)

        if isinstance(result_dir, list) and not (
            mode == "openx" and 0 < len(result_dir) <= 2
        ):
            msg = "Too less or many result directories provided."
            raise ValueError(msg)

        result_dir = result_dir if isinstance(result_dir, list) else [result_dir]
        result_dir = [Path(d) if d is not None else d for d in result_dir]

        save_handlers = {
            "config": self._save_config,
            "cr": self._save_cr,
            "openx": self._save_openx,
            "lanelet2": self._save_lanelet2,
        }
        save_handlers[mode](result_dir)

    def _save_config(self, result_dir: list[Path | None]) -> None:
        if self._initialized_from_data:
            msg = (
                "Cannot save to config if the scenario has been initialized from data."
            )
            raise ValueError(msg)

        config_file = result_dir[0] / f"{self._scenario_id}.json"

        with config_file.open("w") as f:
            json.dump(self._config, f, indent=2)

    def _save_cr(self, result_dir: list[Path | None]) -> None:
        self.get_cr_interface().to_xml(result_dir[0])

    def _save_openx(self, result_dir: list[Path | None]) -> None:
        if self._initialized_from_data:
            msg = "Cannot save to openx if the scenario has been initialized from data."
            raise ValueError(msg)

        scr_dir = result_dir[0]
        odr_dir = result_dir[0] if len(result_dir) == 1 else result_dir[1]

        # OpenDRIVE
        if odr_dir is None and scr_dir is not None and not self._reference_to_map:
            logger.warning(
                "OpenSCENARIO needs a road, so OpenDRIVE is exported to the same folder. "
                "Set reference_to_map to use another map."
            )
            odr_dir = scr_dir
        if odr_dir is not None:
            odr_path = self._road.save_opendrive_map(odr_dir, self._scenario_id)

        # OpenSCENARIO
        if self._reference_to_map:
            odr_path = Path(self._reference_to_map)

        if scr_dir is not None:
            osc = create_openscenario(self, odr_path)
            osc.write_xml(str(scr_dir / f"{self._scenario_id}.xosc"))

    def _save_lanelet2(self, result_dir: list[Path | None]) -> None:
        if self._initialized_from_data:
            msg = "Cannot save to lanelet2 if the scenario has been initialized from data."
            raise ValueError(msg)

        self._road.save_lanelet2_map(result_dir[0], self._scenario_id)
