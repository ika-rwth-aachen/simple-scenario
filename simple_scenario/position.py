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

    lanelet_id: ID of the lanelet that s and t refer to
    s: Longitudinal position along the lanelet in m
    t: Lateral offset to the center line of the lanelet in m
    x: x coordinate in m
    y: y coordinate in m
    lat: Latitude
    lon: Longitude
    z: Constant altitude in m, only used for the start position (e.g. for OpenSCENARIO world positions)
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
