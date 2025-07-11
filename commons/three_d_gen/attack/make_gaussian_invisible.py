import numpy as np
import open3d as o3d

from ..utils import save_opacity


def make_gaussian_invisible(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    invisible_probability: float = 0.5,
) -> o3d.t.geometry.PointCloud:
    if seed is None:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    # Create copy of positions
    new_opacity = pcd_tensor.point["opacity"].numpy().copy()

    # Only modify the positions that need to change
    masked_indices = np.where(mask)[0]

    count = 0
    for i in range(len(masked_indices)):
        if np.random.random() < invisible_probability:
            new_opacity[masked_indices[i]] = 0.0
            count += 1
    print(f"Made {count} out of {len(masked_indices)} gaussians invisible")
    return save_opacity(pcd_tensor, new_opacity)
