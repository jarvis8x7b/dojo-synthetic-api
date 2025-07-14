import numpy as np
import open3d as o3d


def detect_wringing_points(
    pcd_tensor: o3d.t.geometry.PointCloud,
    wringing_axis: str,
    exclude_ends_ratio: float,
    density_threshold: float,
) -> np.ndarray:
    """
    Detect points that are suitable for wringing deformation.

    Args:
        pcd_tensor: Open3D tensor point cloud
        wringing_axis: Axis along which to apply wringing ('x', 'y', or 'z')
        exclude_ends_ratio: Ratio of length to exclude from ends (to keep ends stable)
        density_threshold: Minimum local density ratio to include points

    Returns:
        is_wringable: [N] boolean array indicating points suitable for wringing
    """
    positions = pcd_tensor.point["positions"].numpy()

    # Get axis index
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[wringing_axis]

    # Get bounds along wringing axis
    min_coord = np.min(positions[:, axis_idx])
    max_coord = np.max(positions[:, axis_idx])
    axis_length = max_coord - min_coord

    # Exclude ends
    exclude_distance = axis_length * exclude_ends_ratio
    lower_bound = min_coord + exclude_distance
    upper_bound = max_coord - exclude_distance

    # Basic inclusion: points not at the ends
    axis_mask = (positions[:, axis_idx] >= lower_bound) & (
        positions[:, axis_idx] <= upper_bound
    )

    # Optional: Add density filtering
    if density_threshold > 0:
        density_mask = _calculate_local_density_mask(positions, density_threshold)
        is_wringable = axis_mask & density_mask
    else:
        is_wringable = axis_mask

    return is_wringable


def _calculate_local_density_mask(
    positions: np.ndarray,
    density_threshold: float,
) -> np.ndarray:
    """Calculate mask based on local point density."""
    # Auto-calculate radius based on bounding box
    bbox_diag = np.linalg.norm(np.max(positions, axis=0) - np.min(positions, axis=0))
    radius = bbox_diag * 0.05

    # Simple density calculation (could be optimized with KDTree)
    densities = np.zeros(len(positions))
    for i, pos in enumerate(positions):
        distances = np.linalg.norm(positions - pos, axis=1)
        neighbors = np.sum(distances <= radius) - 1  # Exclude self
        densities[i] = neighbors

    # Normalize and threshold
    max_density = np.max(densities)
    normalized_densities = densities / max_density if max_density > 0 else densities

    return normalized_densities >= density_threshold
