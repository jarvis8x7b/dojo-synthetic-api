import numpy as np
import open3d as o3d


def detect_edges(
    pcd_tensor: o3d.t.geometry.PointCloud,
    edge_threshold: float = 0.5,
    k_neighbors: int = 30,
) -> np.ndarray:
    """
    Detect points that lie on smooth surfaces based on normal consistency.

    Args:
        positions: [N, 3] array of 3D positions
        normals: [N, 3] array of surface normals
        edge_threshold: Threshold for normal variation (higher = more edge-like)
        k_neighbors: Number of neighbors to check for smoothness

    Returns:
        is_edge: [N] boolean array indicating edge points
    """
    # Build KD-tree for neighbor search
    pcd_tensor.estimate_normals(max_nn=k_neighbors)
    normals = pcd_tensor.point["normals"].numpy()
    positions = pcd_tensor.point["positions"].numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(positions)

    kdtree = o3d.geometry.KDTreeFlann(pcd)

    is_edge = np.zeros(len(positions), dtype=bool)

    for i in range(len(positions)):
        # Find k nearest neighbors
        [_, neighbor_indices, _] = kdtree.search_knn_vector_3d(
            positions[i], k_neighbors
        )

        if len(neighbor_indices) < k_neighbors:
            continue

        # Get normals of neighbors
        neighbor_normals = normals[neighbor_indices[1:]]  # Exclude self
        current_normal = normals[i]

        # Calculate normal variation (standard deviation of dot products)
        dot_products = np.dot(neighbor_normals, current_normal)
        normal_variation = np.std(dot_products)

        # Mark as smooth if variation is below threshold
        is_edge[i] = normal_variation > edge_threshold

    return is_edge
