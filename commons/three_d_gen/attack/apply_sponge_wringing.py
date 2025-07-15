import numpy as np
import open3d as o3d


def apply_sponge_wringing(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    wringing_intensity: float = 1.0,
    wringing_axis: str = "z",
    twist_turns: float = 2.0,
    seed: int | None = None,
) -> o3d.t.geometry.PointCloud:
    """
    Apply sponge-like wringing deformation to masked points.

    Args:
        pcd_tensor: Open3D tensor point cloud
        mask: Boolean mask indicating which points to deform
        wringing_intensity: Overall intensity of the wringing effect (0.0 to 2.0)
        wringing_axis: Primary axis along which wringing occurs ('x', 'y', 'z')
        twist_turns: Number of full rotations along the axis
        compression_factor: How much to compress perpendicular to wringing axis
        wave_frequency: Frequency of wave-like deformations
        seed: Random seed for reproducibility

    Returns:
        result_pcd_tensor: Point cloud with wringing deformation applied
    """
    print("Applying sponge-like wringing deformation")
    print(f"Wringing intensity: {wringing_intensity}")
    print(f"Wringing axis: {wringing_axis}")
    print(f"Twist turns: {twist_turns}")

    if seed is not None:
        np.random.seed(seed)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    positions = pcd_tensor.point["positions"].numpy().copy()

    # Get axis info
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[wringing_axis]
    other_axes = [i for i in range(3) if i != axis_idx]

    # Get bounds and center
    min_bound = np.min(positions, axis=0)
    max_bound = np.max(positions, axis=0)
    center = (min_bound + max_bound) / 2
    axis_length = max_bound[axis_idx] - min_bound[axis_idx]

    # Apply deformation to masked points
    masked_indices = np.where(mask)[0]

    for idx in masked_indices:
        point = positions[idx].copy()

        # Normalize position along wringing axis (0 to 1)
        axis_pos = (point[axis_idx] - min_bound[axis_idx]) / axis_length

        # Calculate distance from center line in other axes
        radial_pos = np.sqrt(sum((point[i] - center[i]) ** 2 for i in other_axes))
        max_radius = np.sqrt(sum((max_bound[i] - center[i]) ** 2 for i in other_axes))
        normalized_radius = radial_pos / max_radius if max_radius > 0 else 0

        # Apply multiple deformation components
        new_point = _apply_twist_deformation(
            point,
            center,
            other_axes,
            axis_pos,
            twist_turns,
            wringing_intensity,
            normalized_radius,
        )

        positions[idx] = new_point

    # Create new point cloud with deformed positions
    result_pcd_tensor = pcd_tensor.clone()
    result_pcd_tensor.point["positions"] = o3d.core.Tensor(
        positions, dtype=o3d.core.Dtype.Float32
    )

    return result_pcd_tensor


def _apply_twist_deformation(
    point: np.ndarray,
    center: np.ndarray,
    other_axes: list,
    axis_pos: float,
    twist_turns: float,
    intensity: float,
    normalized_radius: float,
) -> np.ndarray:
    """Apply twisting deformation like wringing a sponge."""
    new_point = point.copy()

    # Calculate twist angle based on position along axis
    twist_angle = axis_pos * twist_turns * 2 * np.pi * intensity

    # Reduce twist effect for points closer to center (realistic wringing)
    twist_angle *= normalized_radius**0.5

    if len(other_axes) >= 2:
        # Get relative position in the plane perpendicular to wringing axis
        rel_x = point[other_axes[0]] - center[other_axes[0]]
        rel_y = point[other_axes[1]] - center[other_axes[1]]

        # Apply rotation
        cos_a, sin_a = np.cos(twist_angle), np.sin(twist_angle)
        new_rel_x = rel_x * cos_a - rel_y * sin_a
        new_rel_y = rel_x * sin_a + rel_y * cos_a

        new_point[other_axes[0]] = center[other_axes[0]] + new_rel_x
        new_point[other_axes[1]] = center[other_axes[1]] + new_rel_y

    return new_point
