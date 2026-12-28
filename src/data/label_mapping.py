"""Map raw Cityscapes ``labelIds`` masks to the four-class training scheme.

Class indices follow ``configs/unet.yaml``: ``0`` road, ``1`` vehicle,
``2`` pedestrian, ``3`` background, ``255`` ignore (excluded from loss).
"""

from __future__ import annotations

import numpy as np

ROAD = 0
VEHICLE = 1
PEDESTRIAN = 2
BACKGROUND = 3
IGNORE_INDEX = 255

# Cityscapes gtFine labelIds grouped into the four training classes. Ids not
# listed here (buildings, sky, vegetation, sidewalks, poles, signage, ...)
# fall back to background. Ids for pixels without a reliable ground-truth
# label (unlabeled, ego vehicle, rectification border, out of roi, license
# plate) are mapped to ignore_index instead of background.
_ROAD_IDS = (7,)
_VEHICLE_IDS = (26, 27, 28, 29, 30, 31, 32, 33)
_PEDESTRIAN_IDS = (24, 25)
_IGNORE_IDS = (0, 1, 2, 3)
_LICENSE_PLATE_ID = -1

_MAX_LABEL_ID = 33
_LOOKUP_TABLE = np.full(_MAX_LABEL_ID + 1, BACKGROUND, dtype=np.uint8)
for _label_id in _ROAD_IDS:
    _LOOKUP_TABLE[_label_id] = ROAD
for _label_id in _VEHICLE_IDS:
    _LOOKUP_TABLE[_label_id] = VEHICLE
for _label_id in _PEDESTRIAN_IDS:
    _LOOKUP_TABLE[_label_id] = PEDESTRIAN
for _label_id in _IGNORE_IDS:
    _LOOKUP_TABLE[_label_id] = IGNORE_INDEX


def map_label_ids(label_ids: np.ndarray) -> np.ndarray:
    """Map a raw Cityscapes ``labelIds`` mask to the four-class scheme.

    Args:
        label_ids: Array of raw Cityscapes label ids (``-1`` for license
            plate, otherwise ``0``-``33``).

    Returns:
        An array with the same shape as ``label_ids`` containing only
        ``0``, ``1``, ``2``, ``3``, or ``255`` (``ignore_index``).

    Raises:
        ValueError: If ``label_ids`` contains a value outside the valid
            Cityscapes range (``-1`` to ``33``).
    """
    ids = np.asarray(label_ids)
    if np.any((ids < _LICENSE_PLATE_ID) | (ids > _MAX_LABEL_ID)):
        raise ValueError("label_ids contains values outside the Cityscapes -1 to 33 range")

    lookup_index = np.where(ids == _LICENSE_PLATE_ID, 0, ids).astype(np.intp)
    mapped = _LOOKUP_TABLE[lookup_index]
    return np.where(ids == _LICENSE_PLATE_ID, IGNORE_INDEX, mapped).astype(np.uint8)
