import numpy as np
import open3d as o3d

from ..utils import save_opacity


def make_gaussian_invisible(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    invisible_probability: float = 0.5,
) -> o3d.t.geometry.PointCloud:
    print("Making gaussians invisible")
    print(f"Invisible probability: {invisible_probability}")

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

    probability_mask = np.random.random(len(masked_indices)) < invisible_probability
    active_indices = masked_indices[probability_mask]

    if len(active_indices) == 0:
        return pcd_tensor

    new_opacity[active_indices] = 0.0
    print(
        f"Made {len(active_indices)} out of {len(masked_indices)} gaussians invisible"
    )
    return save_opacity(pcd_tensor, new_opacity)
