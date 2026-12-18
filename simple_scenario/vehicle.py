from __future__ import annotations

import numpy as np

from matplotlib.patches import Rectangle
from typing import TYPE_CHECKING
from vehiclemodels.parameters_vehicle1 import parameters_vehicle1
from vehiclemodels.parameters_vehicle2 import parameters_vehicle2
from vehiclemodels.parameters_vehicle3 import parameters_vehicle3

from .rendering import Renderable
from .trajectory import LaneChange, Motion, Trajectory, compute_trajectory

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from omegaconf import DictConfig

    from .road.road import Road


class Vehicle(Renderable):
    VEHICLE_TYPE_PARAMETERS = {
        "small": parameters_vehicle1,  # VehicleType.FORD_ESCORT,
        "medium": parameters_vehicle2,  # VehicleType.BMW_320i,
        "van": parameters_vehicle3,  # VehicleType.VW_VANAGON
        # "semi_trailer": 4  # Currently not available
        "custom": None,  # Take width and length from parameters
    }

    ACCELERATION_PROFILES = ["constant"]

    LC_TYPES = ("polynomial", "vy")

    def __init__(
        self,
        vehicle_id: int,
        *,
        start_lanelet_id: int | None = None,
        start_s: float | None = None,
        start_t: float | None = None,
        start_x: float | None = None,
        start_y: float | None = None,
        start_lat: float | None = None,
        start_lon: float | None = None,
        z: float | None = None,
        target_lanelet_id: int | None = None,
        target_s: float | None = None,
        target_t: float | None = None,
        target_x: float | None = None,
        target_y: float | None = None,
        target_lat: float | None = None,
        target_lon: float | None = None,
        v0: float | None = None,
        a0: float = 0,
        a_delay: float = 0,
        a_profile: str = "constant",
        lc_direction: int = 0,
        lc_delay: float = 0,
        lc_duration: float = 3,
        lc_type: str = "polynomial",
        lc_vy: float = 0,
        inverse_driving_direction: bool = False,
        vehicle_type_name: str = "medium",
        length: float | None = None,
        width: float | None = None,
        from_data: bool = False,
        depends_on_ego: bool = False,
        duration: float | None = None,
    ) -> None:
        """
        vehicle_id: Unique ID of the vehicle
        start_lanelet_id: ID of initial lanelet the vehicle is starting on
        start_s: Initial longitudinal position relative to the given lanelet in m
        start_t: Initial lateral offset to the center line of the given lanelet in m
        start_x: Start x coordinate, used instead of start_lanelet_id/start_s/start_t if provided
        start_y: Start y coordinate, used instead of start_lanelet_id/start_s/start_t if provided
        start_lat: Start latitude coordinate, used instead of start_lanelet_id/start_s/start_t if provided
        start_lon: Start longitude coordinate, used instead of start_lanelet_id/start_s/start_t if provided
        z: Constant altitude in meters for OpenSCENARIO world positions
        target_lanelet_id: ID of the target lanelet, if None, start_lanelet_id is used
        target_s: Target longitudinal position in lanelet with target_lanelet_id
        target_t: Target lateral offset to the center line of the given lanelet in m
        target_x: Target x coordinate, used instead of target_s/target_t/target_lanelet_id if provided
        target_y: Target y coordinate, used instead of target_s/target_t/target_lanelet_id if provided
        target_lat: Target latitude coordinate, used instead of target_s/target_t/target_lanelet_id if provided
        target_lon: Target longitude coordinate, used instead of target_s/target_t/target_lanelet_id if provided
        v0: Initial speed in m/s
        a0: Acceleration in m/s^2
        a_delay: Time to wait before applying acceleration
        a_profile: How the acceleration changes over time
        lc_direction: Direction of lane change. 0: no lane change, 1: left, -1: right
        lc_delay: Time to wait before lane change
        lc_duration: Time the lane change takes to be completed, only used if lc_type is "polynomial"
        lc_type: How the lc is done. "polynomial": smooth movement, "vy": constant lateral speed without yawing
        lc_vy: Lateral speed in m/s, only used if lc_type is "vy"
        inverse_driving_direction: If True, the vehicle is driving in the opposite direction
        vehicle_type_name: Type of the vehicle
        length: Length of the vehicle, only used if vehicle_type_name is "custom"
        width: Width of the vehicle, only used if vehicle_type_name is "custom"
        from_data: If True, the vehicle is created from data and no compilation is needed
        depends_on_ego: If True, the vehicle's behavior depends on the ego vehicle movement
        duration: Optional duration for this vehicle's trajectory in seconds
        """

        if a_profile not in self.ACCELERATION_PROFILES:
            msg = f"Unsupported acceleration profile specifed: {a_profile}. Choose from: {self.ACCELERATION_PROFILES}."
            raise AttributeError(msg)

        if lc_direction not in (-1, 0, 1):
            msg = "lc_direction can be -1, 0, or 1"
            raise ValueError(msg)

        if lc_type not in self.LC_TYPES:
            msg = f"Unsupported lc type specifed: {lc_type}. Choose from: {self.LC_TYPES}."
            raise AttributeError(msg)

        if vehicle_type_name not in self.VEHICLE_TYPE_PARAMETERS:
            msg = "Vehicle type is not available"
            raise ValueError(msg)

        if vehicle_type_name == "custom" and (length is None or width is None):
            msg = "If vehicle type is 'custom', parameters 'length' and 'width' must be not None"
            raise ValueError(msg)

        if vehicle_type_name != "custom" and (length is not None or width is not None):
            msg = "If vehicle type is not 'custom', parameters 'length' and 'width' must be None"
            raise ValueError(msg)

        self._config = {
            "vehicle_id": vehicle_id,
            "start_lanelet_id": start_lanelet_id,
            "start_s": start_s,
            "start_t": start_t,
            "start_x": start_x,
            "start_y": start_y,
            "start_lat": start_lat,
            "start_lon": start_lon,
            "z": z,
            "target_lanelet_id": target_lanelet_id,
            "target_s": target_s,
            "target_t": target_t,
            "target_x": target_x,
            "target_y": target_y,
            "target_lat": target_lat,
            "target_lon": target_lon,
            "v0": v0,
            "a0": a0,
            "a_delay": a_delay,
            "a_profile": a_profile,
            "lc_direction": lc_direction,
            "lc_delay": lc_delay,
            "lc_duration": lc_duration,
            "lc_type": lc_type,
            "lc_vy": lc_vy,
            "inverse_driving_direction": inverse_driving_direction,
            "vehicle_type_name": vehicle_type_name,
            "length": length,
            "width": width,
            "from_data": from_data,
            "depends_on_ego": depends_on_ego,
            "duration": duration,
        }

        self._start_position = {
            "lanelet_id": start_lanelet_id,
            "s": start_s,
            "t": start_t,
            "x": start_x,
            "y": start_y,
            "lat": start_lat,
            "lon": start_lon,
            "z": z,
        }

        self._target_position = {
            "lanelet_id": target_lanelet_id
            if target_lanelet_id is not None
            else start_lanelet_id,
            "s": target_s,
            "t": target_t,
            "x": target_x,
            "y": target_y,
            "lat": target_lat,
            "lon": target_lon,
        }

        self._vehicle_id = vehicle_id
        self._v0 = v0
        self._a0 = a0
        self._motion = Motion(
            v0=v0,
            a0=a0,
            a_delay=a_delay,
            inverse_driving_direction=inverse_driving_direction,
        )
        self._lane_change = LaneChange(
            direction=lc_direction,
            delay=lc_delay,
            duration=lc_duration,
            type=lc_type,
            vy=lc_vy,
        )
        self._inverse_driving_direction = inverse_driving_direction
        self._vehicle_type_name = vehicle_type_name
        self._vehicle_parameters = None
        if self._vehicle_type_name == "custom":
            self._length = length
            self._width = width
        else:
            vehicle_parameters = self.get_vehicle_parameters_of_vehicle_type(
                vehicle_type_name
            )
            self._vehicle_parameters = vehicle_parameters
            self._length = vehicle_parameters.l
            self._width = vehicle_parameters.w
        self._depends_on_ego = depends_on_ego
        self._duration = duration

        # Compiled values
        self._compiled = False
        self._x = None
        self._y = None
        self._heading = None
        self._v = None
        self._a = None

        # If the vehicle is created directly from data, this is True
        self._initialized_from_data = from_data

    @classmethod
    def get_vehicle_parameters_of_vehicle_type(cls, vehicle_type_name: str) -> dict:
        if vehicle_type_name not in cls.VEHICLE_TYPE_PARAMETERS:
            msg = "Vehicle type is not available"
            raise ValueError(msg)

        if vehicle_type_name == "custom":
            msg = "If vehicle type is 'custom', parameters must be selected manually."
            raise ValueError(msg)

        vehicle_parameters = cls.VEHICLE_TYPE_PARAMETERS[vehicle_type_name]()
        return vehicle_parameters

    @classmethod
    def from_data(
        cls,
        vehicle_id: int,
        x: np.ndarray,
        y: np.ndarray,
        heading: np.ndarray,
        v: np.ndarray,
        a: np.ndarray,
        vehicle_type_name: str = "medium",
        length: float | None = None,
        width: float | None = None,
        depends_on_ego: bool = False,
        duration: float | None = None,
    ) -> Vehicle:
        if x.shape[0] == 0:
            msg = "All data arrays must have some values."
            raise ValueError(msg)

        if len(x.shape) != 1:
            msg = "All data arrays must be of shape (X,)."
            raise ValueError(msg)

        if not (x.shape == y.shape == heading.shape == v.shape == a.shape):
            msg = "All data arrays must have same shape"
            raise ValueError(msg)

        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            v0=v[0],
            a0=a[0],
            vehicle_type_name=vehicle_type_name,
            length=length,
            width=width,
            from_data=True,
            depends_on_ego=depends_on_ego,
            duration=duration,
        )

        vehicle.set_data(x, y, heading, v, a)

        return vehicle

    @property
    def config(self) -> dict:
        return self._config

    @property
    def id(self) -> int:
        return self._vehicle_id

    @property
    def vehicle_parameters(self) -> DictConfig:
        if self._vehicle_type_name == "custom":
            msg = (
                "If vehicle_type_name is 'custom', vehicle_parameters are not available"
            )
            raise ValueError(msg)
        return self._vehicle_parameters

    @property
    def start_lanelet_id(self) -> int:
        if self._initialized_from_data:
            msg = "Not possible to access start_lanelet_id when initialized from data."
            raise Exception(msg)
        return self._start_position["lanelet_id"]

    @property
    def start_s(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_s when initialized from data."
            raise Exception(msg)
        return self._start_position["s"]

    @property
    def start_t(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_t when initialized from data."
            raise Exception(msg)
        return self._start_position["t"]

    @property
    def start_x(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_x when initialized from data."
            raise Exception(msg)
        return self._start_position["x"]

    @property
    def start_y(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_y when initialized from data."
            raise Exception(msg)
        return self._start_position["y"]

    @property
    def start_lat(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_lat when initialized from data."
            raise Exception(msg)
        return self._start_position["lat"]

    @property
    def start_lon(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access start_lon when initialized from data."
            raise Exception(msg)
        return self._start_position["lon"]

    @property
    def z(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access z when initialized from data."
            raise Exception(msg)
        return self._start_position["z"]

    @property
    def target_lanelet_id(self) -> int:
        if self._initialized_from_data:
            msg = "Not possible to access target_lanelet_id when initialized from data."
            raise Exception(msg)
        return self._target_position["lanelet_id"]

    @property
    def target_s(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_s when initialized from data."
            raise Exception(msg)
        return self._target_position["s"]

    @property
    def target_t(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_t when initialized from data."
            raise Exception(msg)
        return self._target_position["t"]

    @property
    def target_x(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_x when initialized from data."
            raise Exception(msg)
        return self._target_position["x"]

    @property
    def target_y(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_y when initialized from data."
            raise Exception(msg)
        return self._target_position["y"]

    @property
    def target_lat(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_lat when initialized from data."
            raise Exception(msg)
        return self._target_position["lat"]

    @property
    def target_lon(self) -> float:
        if self._initialized_from_data:
            msg = "Not possible to access target_lon when initialized from data."
            raise Exception(msg)
        return self._target_position["lon"]

    @property
    def v0(self) -> float:
        return self._v0

    @property
    def a0(self) -> float:
        return self._a0

    @property
    def inverse_driving_direction(self) -> bool:
        return self._inverse_driving_direction

    @property
    def vehicle_type_name(self) -> str:
        return self._vehicle_type_name

    @property
    def length(self) -> float:
        return self._length

    @property
    def width(self) -> float:
        return self._width

    @property
    def depends_on_ego(self) -> bool:
        return self._depends_on_ego

    @property
    def duration(self) -> float | None:
        return self._duration

    @property
    def x(self) -> np.ndarray:
        self._check_is_compiled()
        return self._x

    @property
    def y(self) -> np.ndarray:
        self._check_is_compiled()
        return self._y

    @property
    def heading(self) -> np.ndarray:
        self._check_is_compiled()
        return self._heading

    @property
    def v(self) -> np.ndarray:
        self._check_is_compiled()
        return self._v

    @property
    def a(self) -> np.ndarray:
        self._check_is_compiled()
        return self._a

    @property
    def initialized_from_data(self) -> bool:
        return self._initialized_from_data

    def _check_is_compiled(self) -> None:
        if not self._compiled:
            msg = "Please call .compile() before accessing this data."
            raise Exception(msg)

    def set_data(
        self, x: np.array, y: np.array, heading: np.array, v: np.array, a: np.array
    ) -> None:
        if not self._initialized_from_data:
            msg = "Cannot set data unless the vehicle is initialized with 'from_data=True'."
            raise Exception(msg)

        self._x = x
        self._y = y
        self._heading = heading
        self._v = v
        self._a = a

        self._compiled = True

    @property
    def compiled(self) -> bool:
        return self._compiled

    def compile(
        self,
        road: Road,
        duration: float,
        dt: float,
    ) -> None:
        """
        Create absolute cartesian coordinates etc
        """

        road.resolve_position(self._start_position)
        road.resolve_position(self._target_position)

        for name, value in (
            ("start_s", self._start_position["s"]),
            ("start_t", self._start_position["t"]),
            ("v0", self._v0),
        ):
            if value is None:
                msg = f"Vehicle {self._vehicle_id}: {name} is missing, so the trajectory cannot be computed."
                raise ValueError(msg)

        full_n_steps = self._n_steps_from_duration_dt(duration, dt)
        active_duration = (
            duration if self._duration is None else min(self._duration, duration)
        )
        n_steps = self._n_steps_from_duration_dt(active_duration, dt)

        if n_steps > 0:
            try:
                trajectory = compute_trajectory(
                    road,
                    start_lanelet_id=self._start_position["lanelet_id"],
                    start_s=self._start_position["s"],
                    start_t=self._start_position["t"],
                    target_lanelet_id=self._target_position["lanelet_id"],
                    motion=self._motion,
                    lane_change=self._lane_change,
                    n_steps=n_steps,
                    dt=dt,
                )
            except ValueError as e:
                msg = f"Vehicle {self._vehicle_id}: {e}"
                raise ValueError(msg) from e
        else:
            empty = np.empty((0,))
            trajectory = Trajectory(x=empty, y=empty, heading=empty, v=empty, a=empty)

        # The vehicle does not exist after its own duration
        padding = (0, max(0, full_n_steps - max(0, n_steps)))
        self._x = np.pad(trajectory.x, padding, constant_values=np.nan)
        self._y = np.pad(trajectory.y, padding, constant_values=np.nan)
        self._heading = np.pad(trajectory.heading, padding, constant_values=np.nan)
        self._v = np.pad(trajectory.v, padding, constant_values=np.nan)
        self._a = np.pad(trajectory.a, padding, constant_values=np.nan)

        self._compiled = True

    def get_boundary_rect(self) -> tuple[float, float, float, float]:
        valid_mask = ~np.isnan(self._x) & ~np.isnan(self._y)
        if not np.any(valid_mask):
            return (np.nan, np.nan, np.nan, np.nan)
        return (
            np.nanmin(self._x[valid_mask]),
            np.nanmin(self._y[valid_mask]),
            np.nanmax(self._x[valid_mask]),
            np.nanmax(self._y[valid_mask]),
        )

    @staticmethod
    def _n_steps_from_duration_dt(duration: float, dt: float) -> int:
        n_steps = int(np.floor(duration / dt))
        return n_steps

    def _plot_in_ax(
        self,
        ax: plt.Axes,
        timestep: int | None = None,
        include_trace: bool = False,
        color: str | None = None,
    ) -> None:
        if timestep and not (0 <= timestep < self._x.shape[0]):
            msg = "timestep is out of possible range."
            raise ValueError(msg)

        if color is None:
            color = "r"

        if timestep is None:
            if np.isnan(self._x[0]) or np.isnan(self._y[0]):
                return
            x = self._x[0]
            y = self._y[0]
            heading = self._heading[0]
        else:
            if np.isnan(self._x[timestep]) or np.isnan(self._y[timestep]):
                return
            x = self._x[timestep]
            y = self._y[timestep]
            heading = self._heading[timestep]

        rect_patch = Rectangle(
            (x - self.length / 2, y - self.width / 2),
            self.length,
            self.width,
            angle=np.rad2deg(heading),
            rotation_point="center",
            alpha=0.8,
            zorder=30,
            facecolor=color,
            label=f"Vehicle {self._vehicle_id}",
        )

        ax.add_patch(rect_patch)

        # Plot trajectory
        if include_trace:
            if timestep is None:
                ax.plot(
                    self._x, self._y, "-", color=rect_patch.get_facecolor(), zorder=31
                )
            else:
                ax.plot(
                    self._x[timestep:],
                    self._y[timestep:],
                    "-",
                    color=rect_patch.get_facecolor(),
                    zorder=31,
                )
        elif timestep is None:
            ax.plot(self._x, self._y, "x", color=rect_patch.get_facecolor(), zorder=31)

    def _format_ax(self, ax: plt.Axes, *args, **kwargs) -> None:  # noqa: ARG002
        margin = 5
        valid_mask = ~np.isnan(self._x) & ~np.isnan(self._y)
        if not np.any(valid_mask):
            return
        ax.set_xlim(
            np.nanmin(self._x[valid_mask]) - margin,
            np.nanmax(self._x[valid_mask]) + margin,
        )
        ax.set_ylim(
            np.nanmin(self._y[valid_mask]) - margin,
            np.nanmax(self._y[valid_mask]) + margin,
        )

        ax.set_aspect("equal")

        ax.set(title="Vehicle", xlabel="X position in m", ylabel="Y position in m")
