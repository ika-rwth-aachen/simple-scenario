from __future__ import annotations

from typing import TYPE_CHECKING

from commonroad_clcs.pycrccosy import CurvilinearCoordinateSystem
from commonroad_clcs.util import resample_polyline_cpp

if TYPE_CHECKING:
    import numpy as np


def create_frenet_frame(
    polyline: np.ndarray, sampling_dist: float = 0.5
) -> CurvilinearCoordinateSystem:
    """
    Create a frenet coordinate system along a polyline.

    Uses the plain binding on purpose: the wrapper class commonroad_clcs.clcs.CurvilinearCoordinateSystem
    resamples and smooths the polyline by default, which would shift the coordinates.
    """
    frenet_frame = CurvilinearCoordinateSystem(
        resample_polyline_cpp(polyline, sampling_dist),
        default_projection_domain_limit=20.0,
        eps=0.1,
        eps2=1e-4,
    )
    frenet_frame.compute_and_set_curvature()

    return frenet_frame
