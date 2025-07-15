import numpy as np
import open3d as o3d

from ..utils import generate_random_quaternion, parse_rot, save_rot


def create_random_orientation(
    pcd_tensor: o3d.t.geometry.PointCloud, mask: np.ndarray, seed=None
) -> o3d.t.geometry.PointCloud:
    print("Creating random orientation")

    if seed is None:
        seed = np.random.randint(0, 1000000)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    current_rotations = parse_rot(pcd_tensor)
    new_rotations = current_rotations.copy()

    # Only modify the rotations that need to change
    masked_indices = np.where(mask)[0]

    for i in range(len(masked_indices)):
        new_rotations[masked_indices[i]] = generate_random_quaternion(seed)

    result_pcd_tensor = save_rot(pcd_tensor, new_rotations)

    return result_pcd_tensor
