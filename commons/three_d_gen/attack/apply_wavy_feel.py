import numpy as np
import open3d as o3d


def apply_wavy_feel(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    intensity: float = 1.0,
    wave_axis: str = "z",
    wave_frequency: float = 3.0,
    seed: int | None = None,
) -> o3d.t.geometry.PointCloud:
    """
    Apply sponge-like wringing deformation to masked points.

    Args:
        pcd_tensor: Open3D tensor point cloud
        mask: Boolean mask indicating which points to deform
        intensity: Overall intensity of the wringing effect (0.0 to 2.0)
        wringing_axis: Primary axis along which wringing occurs ('x', 'y', 'z')
        wave_frequency: Frequency of wave-like deformations
        seed: Random seed for reproducibility

    Returns:
        result_pcd_tensor: Point cloud with wringing deformation applied
    """
    print("Applying wavy feel")
    print(f"Intensity: {intensity}")
    print(f"Wave axis: {wave_axis}")
    print(f"Wave frequency: {wave_frequency}")

    if seed is not None:
        np.random.seed(seed)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    positions = pcd_tensor.point["positions"].numpy().copy()

    # Get axis info
    axis_map = {"x": 0, "y": 1, "z": 2}
    axis_idx = axis_map[wave_axis]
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

        new_point = _apply_wave_deformation(
            point, axis_idx, axis_pos, wave_frequency, intensity, normalized_radius
        )

        positions[idx] = new_point

    # Create new point cloud with deformed positions
    result_pcd_tensor = pcd_tensor.clone()
    result_pcd_tensor.point["positions"] = o3d.core.Tensor(
        positions, dtype=o3d.core.Dtype.Float32
    )

    return result_pcd_tensor


def _apply_wave_deformation(
    point: np.ndarray,
    axis_idx: int,
    axis_pos: float,
    wave_frequency: float,
    intensity: float,
    normalized_radius: float,
) -> np.ndarray:
    """Apply wave-like deformations for sponge texture."""
    new_point = point.copy()

    # Create wave displacement along the wringing axis
    wave_amplitude = 0.05 * intensity * normalized_radius
    wave_offset = wave_amplitude * np.sin(axis_pos * wave_frequency * 2 * np.pi)

    new_point[axis_idx] += wave_offset

    return new_point
