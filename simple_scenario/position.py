"""
Start and target position of vehicles.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Position:
    """
    A position on a road, given by lat/lon, x/y or lanelet_id/s/t.

    If there is more than one, lat/lon is used before x/y and x/y before lanelet_id/s/t. See Road.resolve_position to
    get the missing values.
    """

    lanelet_id: int | None = None
    s: float | None = None
    t: float | None = None
    x: float | None = None
    y: float | None = None
    lat: float | None = None
    lon: float | None = None
    z: float | None = None

    @classmethod
    def get_start(cls, config: dict) -> Position:
        return cls(
            **{
                name: config[f"start_{name}"]
                for name in ("lanelet_id", "s", "t", "x", "y", "lat", "lon")
            },
            z=config["z"],
        )

    @classmethod
    def get_target(cls, config: dict) -> Position:
        target = {
            name: config[f"target_{name}"]
            for name in ("lanelet_id", "s", "t", "x", "y", "lat", "lon")
        }
        if target["lanelet_id"] is None:
            target["lanelet_id"] = config["start_lanelet_id"]
        return cls(**target)


def _create_property(position_name: str, value_name: str, doc: str) -> property:
    name = "z" if value_name == "z" else f"{position_name}_{value_name}"

    def get_value(self: StartAndTarget) -> float | int | None:
        self._check_position_is_available(name)
        return getattr(getattr(self, f"_{position_name}_position"), value_name)

    return property(get_value, doc=doc)


class StartAndTarget:
    """
    Read access to the start and target position for classes that have _start_position and _target_position.
    """

    _start_position: Position
    _target_position: Position

    def _check_position_is_available(self, name: str) -> None:
        raise NotImplementedError

    start_lanelet_id = _create_property(
        "start", "lanelet_id", "Lanelet ID of the start position."
    )
    start_s = _create_property(
        "start", "s", "Longitudinal start position along the lanelet in m."
    )
    start_t = _create_property(
        "start", "t", "Lateral offset of the start position to the center line in m."
    )
    start_x = _create_property("start", "x", "x coordinate of the start position.")
    start_y = _create_property("start", "y", "y coordinate of the start position.")
    start_lat = _create_property("start", "lat", "Latitude of the start position.")
    start_lon = _create_property("start", "lon", "Longitude of the start position.")
    z = _create_property("start", "z", "Constant altitude in m.")

    target_lanelet_id = _create_property(
        "target", "lanelet_id", "Lanelet ID of the target position."
    )
    target_s = _create_property(
        "target", "s", "Longitudinal target position along the lanelet in m."
    )
    target_t = _create_property(
        "target", "t", "Lateral offset of the target position to the center line in m."
    )
    target_x = _create_property("target", "x", "x coordinate of the target position.")
    target_y = _create_property("target", "y", "y coordinate of the target position.")
    target_lat = _create_property("target", "lat", "Latitude of the target position.")
    target_lon = _create_property("target", "lon", "Longitude of the target position.")
