from typing import List

import numpy as np

from detectron2.structures.instances import Instances


def create_prediction_pairs(
    instances: Instances,
    prev_instances: Instances,
    iou_all: np.ndarray,
    threshold: float = 0.5,
) -> List:
    """Pairs (current i, previous j) whose iou_all[i, j] is not below threshold."""
    return [
        {
            "idx": i,
            "prev_idx": j,
            "prev_id": prev_instances.ID[j],
            "IoU": iou_all[i, j],
            "prev_period": prev_instances.ID_period[j],
        }
        for i in range(len(instances))
        for j in range(len(prev_instances))
        if not iou_all[i, j] < threshold
    ]


LARGE_COST_VALUE = 100000
