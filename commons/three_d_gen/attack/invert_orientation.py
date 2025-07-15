import numpy as np
import open3d as o3d

from ..utils import parse_rot, save_rot


def invert_orientation(
    pcd_tensor: o3d.t.geometry.PointCloud, mask: np.ndarray, seed=None
) -> o3d.t.geometry.PointCloud:
    print("Inverting orientation")

    if seed is None:
        seed = np.random.randint(0, 1000000)
    current_rotations = parse_rot(pcd_tensor)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    # Create copy of rotations
    new_rotations = current_rotations.copy()

    # Only modify the rotations that need to change
    masked_indices = np.where(mask)[0]

    # Extract masked rotations
    masked_rotations = current_rotations[masked_indices]

    # Pre-compute constants for inversion quaternion [0, 1, 0, 0]
    # This simplifies the multiplication significantly
    w2, x2, y2, z2 = (
        masked_rotations[:, 0],
        masked_rotations[:, 1],
        masked_rotations[:, 2],
        masked_rotations[:, 3],
    )

    # Simplified multiplication for [0, 1, 0, 0] * [w2, x2, y2, z2]
    # = [0*w2 - 1*x2 - 0*y2 - 0*z2, 0*x2 + 1*w2 + 0*z2 - 0*y2, ...]
    # = [-x2, w2, -z2, y2]
    new_rotations[masked_indices, 0] = -x2  # w = -x2
    new_rotations[masked_indices, 1] = w2  # x = w2
    new_rotations[masked_indices, 2] = -z2  # y = -z2
    new_rotations[masked_indices, 3] = y2  # z = y2

    return save_rot(pcd_tensor, new_rotations)
