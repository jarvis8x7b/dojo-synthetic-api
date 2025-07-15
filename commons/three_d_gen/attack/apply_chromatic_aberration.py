import numpy as np
import open3d as o3d

from ..utils import save_colors


def apply_chromatic_aberration(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    aberration_intensity: float = 0.2,
    aberration_probability: float = 0.5,
    k_neighbors: int = 10,
) -> o3d.t.geometry.PointCloud:
    """Apply chromatic aberration effect - separates RGB channels slightly."""
    print("Applying chromatic aberration")
    print(f"Aberration intensity: {aberration_intensity}")
    print(f"Aberration probability: {aberration_probability}")
    print(f"K neighbors: {k_neighbors}")

    if seed is None:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)

    if not np.any(mask):
        return pcd_tensor

    colors = pcd_tensor.point["colors"].numpy().copy()
    positions = pcd_tensor.point["positions"].numpy()

    # Build KD-tree
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    masked_indices = np.where(mask)[0]
    probability_mask = np.random.random(len(masked_indices)) < aberration_probability
    active_indices = masked_indices[probability_mask]

    if len(active_indices) == 0:
        return pcd_tensor

    all_neighbors = []
    valid_indices = []

    for idx in active_indices:
        [_, neighbor_indices, _] = kdtree.search_knn_vector_3d(
            positions[idx], k_neighbors
        )
        if len(neighbor_indices) > 3:
            all_neighbors.append(neighbor_indices[1:4])
            valid_indices.append(idx)

    if len(valid_indices) == 0:
        return pcd_tensor

    valid_indices = np.array(valid_indices)
    neighbor_indices_array = np.array(all_neighbors)

    current_colors = colors[valid_indices]

    red_neighbors = colors[neighbor_indices_array[:, 0]]
    green_neighbors = colors[neighbor_indices_array[:, 1]]
    blue_neighbors = colors[neighbor_indices_array[:, 2]]

    new_colors = current_colors.copy()

    new_colors[:, 0] = (
        current_colors[:, 0] * (1.0 - aberration_intensity)
        + red_neighbors[:, 0] * aberration_intensity
    )
    new_colors[:, 1] = (
        current_colors[:, 1] * (1.0 - aberration_intensity)
        + green_neighbors[:, 1] * aberration_intensity
    )
    new_colors[:, 2] = (
        current_colors[:, 2] * (1.0 - aberration_intensity)
        + blue_neighbors[:, 2] * aberration_intensity
    )

    new_colors = np.clip(new_colors, 0.0, 255.0)

    colors[valid_indices] = new_colors

    print(
        f"Applied chromatic aberration to {len(valid_indices)} out of {len(masked_indices)} gaussians"
    )

    return save_colors(pcd_tensor, colors)
