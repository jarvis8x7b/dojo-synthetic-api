import numpy as np
import open3d as o3d


def parse_rot(pcd_tensor: o3d.t.geometry.PointCloud) -> np.ndarray:
    """
    Parse the rotation of a point cloud and return as a numpy array.
    """
    if "rotations" in pcd_tensor.point:
        return pcd_tensor.point["rotations"].numpy()
    elif all(f"rot_{i}" in pcd_tensor.point for i in range(4)):
        rot_components = [
            pcd_tensor.point[f"rot_{i}"].numpy().flatten() for i in range(4)
        ]  # Flatten each component
        return np.stack(rot_components, axis=-1)  # Stack to get [N, 4]
    else:
        print("No rotations found, creating identity rotations")
        return np.tile([1.0, 0.0, 0.0, 0.0], (len(pcd_tensor.point["positions"]), 1))


def save_rot(
    pcd_tensor: o3d.t.geometry.PointCloud, rot: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the rotation of a point cloud.
    """
    result_pcd_tensor = pcd_tensor.clone()
    for i in range(4):
        rotation_component = rot[:, i : i + 1]  # Ensure shape is [N, 1]
        result_pcd_tensor.point[f"rot_{i}"] = o3d.core.Tensor(
            rotation_component, dtype=o3d.core.float32
        )
    return result_pcd_tensor


def save_positions(
    pcd_tensor: o3d.t.geometry.PointCloud, positions: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the positions of a point cloud.
    """
    result_pcd_tensor = pcd_tensor.clone()

    result_pcd_tensor.point["positions"] = o3d.core.Tensor(
        positions, dtype=o3d.core.float32
    )
    return result_pcd_tensor


def save_opacity(
    pcd_tensor: o3d.t.geometry.PointCloud, opacity: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the opacity of a point cloud.
    """
    result_pcd_tensor = pcd_tensor.clone()

    result_pcd_tensor.point["opacity"] = o3d.core.Tensor(
        opacity, dtype=o3d.core.float32
    )
    return result_pcd_tensor


def parse_ply_properties(filepath: str):
    """Parse PLY header to extract all property names"""
    properties = []

    with open(filepath, "rb") as f:
        while True:
            line = f.readline()
            try:
                line_str = line.decode("ascii").strip()

                if line_str == "end_header":
                    break

                if line_str.startswith("property"):
                    prop_name = line_str.split(" ")[-1].strip()
                    properties.append(prop_name)

            except UnicodeDecodeError:
                break

    return properties


def remove_open3d_comment(file_path: str):
    """
    Safely remove the 'Created by Open3D' comment from PLY file
    Modifies inplace
    """
    try:
        with open(file_path, "rb") as f:
            content = f.read()

        # Try to replace the comment line - if not found, content stays unchanged
        original_content = content
        content = content.replace(b"comment Created by Open3D\n", b"")

        # Only write back if something actually changed
        if content != original_content:
            with open(file_path, "wb") as f:
                f.write(content)
            print("Removed Open3D comment")
        else:
            print("No Open3D comment found - file unchanged")

    except Exception as e:
        print(f"Warning: Could not process comment removal: {e}")
