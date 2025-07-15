import random

import numpy as np
import open3d as o3d


def find_random_spherical_region(
    pcd_tensor: o3d.t.geometry.PointCloud, radius_range=(0.000001, 0.00001)
):
    """
    Find a random spherical region in the point cloud using KDTree

    Args:
        pcd: Open3D point cloud
        radius_range: (min_radius, max_radius) for the spherical region

    Returns:
        List of point indices in the spherical region
    """

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_tensor.point["positions"].numpy())

    # Build KDTree for fast neighbor search
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)

    # Pick random center point
    center_idx = random.randint(0, len(pcd.points) - 1)
    center_point = pcd.points[center_idx]

    # Pick random radius
    radius = random.uniform(radius_range[0], radius_range[1])
    print(
        f"Selected radius: {radius:.3f} (range: {radius_range[0]:.3f} - {radius_range[1]:.3f})"
    )

    # Find all points within radius using KDTree
    [_, neighbor_indices, _] = pcd_tree.search_radius_vector_3d(center_point, radius)

    is_in_region = np.zeros(len(pcd.points), dtype=bool)
    is_in_region[neighbor_indices] = True

    return is_in_region
