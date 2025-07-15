import numpy as np
import open3d as o3d

from ..utils import save_colors  # Assuming you have this utility function


def apply_chromatic_aberration(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    aberration_intensity: float = 0.2,
    aberration_probability: float = 0.5,
    k_neighbors: int = 10,
) -> o3d.t.geometry.PointCloud:
    """
    Apply chromatic aberration effect - separates RGB channels slightly.

    Args:
        pcd_tensor: Open3D tensor point cloud
        mask: Boolean mask indicating which points to apply aberration to
        seed: Random seed for reproducibility
        aberration_intensity: Strength of the chromatic aberration effect
        aberration_probability: Probability that a masked point gets aberration
        k_neighbors: Number of neighbors to consider for effect

    Returns:
        result_pcd_tensor: Point cloud with chromatic aberration applied
    """
    print("Applying chromatic aberration")
    print(f"Aberration intensity: {aberration_intensity}")
    print(f"Aberration probability: {aberration_probability}")
    print(f"K neighbors: {k_neighbors}")

    if seed is None:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)

    # Early exit if no points are masked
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

    aberration_count = 0
    for i in range(len(active_indices)):
        idx = active_indices[i]
        current_pos = positions[idx]
        current_color = colors[idx].copy()

        # Find nearest neighbors
        [_, neighbor_indices, _] = kdtree.search_knn_vector_3d(current_pos, k_neighbors)

        if len(neighbor_indices) > 1:
            neighbor_colors = colors[neighbor_indices[1:]]  # Exclude self

            # Create chromatic aberration by shifting different color channels
            # from different neighbors
            new_color = current_color.copy()

            if len(neighbor_colors) >= 3:
                # Red channel from one neighbor
                red_neighbor = neighbor_colors[0]
                new_color[0] = (
                    current_color[0] * (1.0 - aberration_intensity)
                    + red_neighbor[0] * aberration_intensity
                )

                # Green channel from another neighbor
                green_neighbor = neighbor_colors[1]
                new_color[1] = (
                    current_color[1] * (1.0 - aberration_intensity)
                    + green_neighbor[1] * aberration_intensity
                )

                # Blue channel from third neighbor
                blue_neighbor = neighbor_colors[2]
                new_color[2] = (
                    current_color[2] * (1.0 - aberration_intensity)
                    + blue_neighbor[2] * aberration_intensity
                )

            colors[idx] = np.clip(new_color, 0.0, 255.0)
            aberration_count += 1

    print(
        f"Applied chromatic aberration to {aberration_count} out of {len(masked_indices)} gaussians"
    )

    return save_colors(pcd_tensor, colors)
