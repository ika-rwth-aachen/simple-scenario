from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class Lane:
    """
    A lane of a synthetic road. Left and right are relative to the driving direction.

    The lines have the same number of points and neighboring lanes share the line between them.
    """

    lanelet_id: int
    left_line: np.ndarray
    center_line: np.ndarray
    right_line: np.ndarray
    # None, if there is no lane on that side
    left_lanelet_id: int | None
    right_lanelet_id: int | None
