import numpy as np
import open3d as o3d

from ..utils import save_colors  # Assuming you have this utility function


def apply_color_contamination(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    contamination_intensity: float = 0.4,
    contamination_probability: float = 0.6,
    k_neighbors: int = 20,
    spread_factor: float = 0.3,
) -> o3d.t.geometry.PointCloud:
    """
    Apply color contamination - introduces a foreign color that spreads through neighbors.

    Args:
        pcd_tensor: Open3D tensor point cloud
        mask: Boolean mask indicating which points to contaminate
        seed: Random seed for reproducibility
        contamination_intensity: How much contamination color to mix in
        contamination_probability: Probability that a masked point gets contaminated
        k_neighbors: Number of neighbors to consider for spreading
        spread_factor: How much contamination spreads to neighbors

    Returns:
        result_pcd_tensor: Point cloud with color contamination applied
    """
    print("Applying color contamination")
    print(f"Contamination intensity: {contamination_intensity}")
    print(f"Contamination probability: {contamination_probability}")
    print(f"K neighbors: {k_neighbors}")
    print(f"Spread factor: {spread_factor}")

    if seed is None:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)

    # Early exit if no points are masked
    if not np.any(mask):
        return pcd_tensor

    colors = pcd_tensor.point["colors"].numpy().copy()
    positions = pcd_tensor.point["positions"].numpy()

    contamination_color = np.random.uniform(0.0, 255.0, 3)

    # Build KD-tree
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    masked_indices = np.where(mask)[0]
    probability_mask = np.random.random(len(masked_indices)) < contamination_probability
    active_indices = masked_indices[probability_mask]

    if len(active_indices) == 0:
        return pcd_tensor

    contamination_count = 0

    # Track which points have been contaminated for spreading effect
    contaminated_points = set()

    for i in range(len(active_indices)):
        idx = active_indices[i]
        current_color = colors[idx].copy()

        # Apply contamination
        contaminated_color = (
            current_color * (1.0 - contamination_intensity)
            + contamination_color * contamination_intensity
        )

        colors[idx] = np.clip(contaminated_color, 0.0, 255.0)
        contaminated_points.add(idx)
        contamination_count += 1

        # Spread contamination to neighbors
        current_pos = positions[idx]
        [_, neighbor_indices, _] = kdtree.search_knn_vector_3d(current_pos, k_neighbors)

        for neighbor_idx in neighbor_indices[1:]:  # Exclude self
            if (
                neighbor_idx not in contaminated_points
                and np.random.random() < spread_factor
            ):
                neighbor_color = colors[neighbor_idx].copy()
                spread_intensity = contamination_intensity * spread_factor

                spread_color = (
                    neighbor_color * (1.0 - spread_intensity)
                    + contamination_color * spread_intensity
                )

                colors[neighbor_idx] = np.clip(spread_color, 0.0, 255.0)
                contaminated_points.add(neighbor_idx)

    print(
        f"Applied color contamination to {contamination_count} gaussians, "
        f"spread to {len(contaminated_points)} total gaussians"
    )

    return save_colors(pcd_tensor, colors)
