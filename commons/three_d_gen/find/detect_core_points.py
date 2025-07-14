import numpy as np
import open3d as o3d


def detect_core_points(
    pcd_tensor: o3d.t.geometry.PointCloud,
    wringing_axis: str = "z",
    core_radius_ratio: float = 0.3,
) -> np.ndarray:
    """
    Detect core/interior points that will experience maximum wringing deformation.

    Args:
        pcd_tensor: Open3D tensor point cloud
        wringing_axis: Axis along which to apply wringing
        core_radius_ratio: Ratio of bounding box to define core region
        smoothness_threshold: Threshold for normal consistency
        k_neighbors: Number of neighbors for smoothness calculation

    Returns:
        is_core: [N] boolean array indicating core points for wringing
    """
    positions = pcd_tensor.point["positions"].numpy()

    # Get bounding box
    min_bound = np.min(positions, axis=0)
    max_bound = np.max(positions, axis=0)
    center = (min_bound + max_bound) / 2
    dimensions = max_bound - min_bound

    # Define core region (exclude axis of wringing from core calculation)
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[wringing_axis]

    is_core = np.ones(len(positions), dtype=bool)

    # Check distance from center in non-wringing axes
    for i in range(3):
        if i != axis_idx:
            core_size = dimensions[i] * core_radius_ratio
            distance_from_center = np.abs(positions[:, i] - center[i])
            is_core &= distance_from_center <= core_size / 2

    return is_core
