import numpy as np
import open3d as o3d

from ..utils import save_colors  # Assuming you have this utility function


def apply_color_bleed(
    pcd_tensor: o3d.t.geometry.PointCloud,
    mask: np.ndarray,
    seed=None,
    bleed_intensity: float = 0.3,
    bleed_probability: float = 0.7,
    k_neighbors: int = 15,
    color_shift_range: float = 0.4,
) -> o3d.t.geometry.PointCloud:
    """
    Apply color bleeding effect to masked Gaussians based on neighbor colors.

    Args:
        pcd_tensor: Open3D tensor point cloud
        mask: Boolean mask indicating which points to apply bleeding to
        seed: Random seed for reproducibility
        bleed_intensity: How much neighbor colors influence the point (0.0 to 1.0)
        bleed_probability: Probability that a masked point gets color bleeding
        k_neighbors: Number of neighbors to consider for color bleeding
        color_shift_range: Maximum random color shift amount (0.0 to 1.0)

    Returns:
        result_pcd_tensor: Point cloud with color bleeding applied
    """
    print("Applying color bleeding")
    print(f"Bleed intensity: {bleed_intensity}")
    print(f"Bleed probability: {bleed_probability}")
    print(f"K neighbors: {k_neighbors}")
    print(f"Color shift range: {color_shift_range}")

    if seed is None:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)

    # Get current colors and positions
    colors = pcd_tensor.point["colors"].numpy().copy()
    positions = pcd_tensor.point["positions"].numpy()

    # Build KD-tree for neighbor search
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    # Only modify the colors that need to change
    masked_indices = np.where(mask)[0]
    probability_mask = np.random.random(len(masked_indices)) < bleed_probability
    active_indices = masked_indices[probability_mask]

    if len(active_indices) == 0:
        return pcd_tensor

    neighbor_avg_colors = _compute_neighbor_averages(
        positions, colors, active_indices, kdtree, k_neighbors
    )
    current_colors = colors[active_indices]
    new_colors = _blend_colors(
        current_colors, neighbor_avg_colors, bleed_intensity, color_shift_range, seed
    )
    colors[active_indices] = new_colors

    print(
        f"Applied color bleeding to {len(active_indices)} out of {len(masked_indices)} gaussians"
    )

    return save_colors(pcd_tensor, colors)


def _blend_colors(
    original_colors: np.ndarray,
    neighbor_colors: np.ndarray,
    bleed_intensity: float,
    color_shift_range: float,
    seed: int,
) -> np.ndarray:
    """
    Blend original color with neighbor color and add random variations.
    """
    np.random.seed(seed)

    # Basic color bleeding (linear interpolation)
    base_blended = (
        original_colors * (1.0 - bleed_intensity) + neighbor_colors * bleed_intensity
    )

    # Add random color shift for more organic bleeding effect
    color_shift = np.random.uniform(-color_shift_range, color_shift_range, 3)
    shifted_color = base_blended + color_shift

    # Clamp to valid color range [0, 255]
    final_color = np.clip(shifted_color, 0.0, 255.0)

    return final_color


def _compute_neighbor_averages(
    positions: np.ndarray,
    colors: np.ndarray,
    active_indices: np.ndarray,
    kdtree: o3d.geometry.KDTreeFlann,
    k_neighbors: int,
) -> np.ndarray:
    """
    Compute neighbor average colors using Open3D KDTree.

    Args:
        positions: All positions in the point cloud
        colors: All colors in the point cloud
        active_indices: Indices of points to compute averages for
        kdtree: Open3D KDTree built from positions
        bleed_radius: Radius for neighbor search
        k_neighbors: Number of neighbors for fallback k-NN search

    Returns:
        neighbor_avg_colors: [len(active_indices), 3] array of neighbor average colors
    """
    neighbor_avg_colors = np.zeros((len(active_indices), 3))

    for i, idx in enumerate(active_indices):
        current_pos = positions[idx]

        # Find k nearest neighbors
        [k, neighbor_indices, distances] = kdtree.search_knn_vector_3d(
            current_pos,
            k_neighbors + 1,  # +1 because first result is the point itself
        )

        if k > 1:  # We found at least one neighbor besides the point itself
            # Get neighbor colors (exclude self which is first with distance 0)
            neighbor_colors = colors[neighbor_indices[1:k]]  # Skip first (self)
            neighbor_distances = np.array(distances[1:k])  # Skip first (self)

            # Calculate weighted average based on inverse distance
            if len(neighbor_distances) > 0:
                # Inverse distance weighting (closer neighbors have more influence)
                # Add small epsilon to avoid division by zero
                weights = 1.0 / (neighbor_distances + 1e-8)
                weights = weights / np.sum(weights)

                # Calculate weighted average color
                neighbor_avg_colors[i] = np.average(
                    neighbor_colors, axis=0, weights=weights
                )
            else:
                # Fallback to current color if no valid neighbors
                neighbor_avg_colors[i] = colors[idx]
        else:
            # Fallback to current color if no neighbors found
            neighbor_avg_colors[i] = colors[idx]

    return neighbor_avg_colors
