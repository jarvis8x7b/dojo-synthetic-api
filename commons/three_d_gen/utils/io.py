import math
import time
from pathlib import Path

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
    print("saving rotations...")
    start_time = time.perf_counter()
    result_pcd_tensor = pcd_tensor.clone()
    for i in range(4):
        rotation_component = rot[:, i : i + 1]  # Ensure shape is [N, 1]
        result_pcd_tensor.point[f"rot_{i}"] = o3d.core.Tensor(
            rotation_component, dtype=o3d.core.float32
        )
    end_time = time.perf_counter()
    print(f"Saved rotations in {end_time - start_time:.2f} seconds")
    return result_pcd_tensor


def save_positions(
    pcd_tensor: o3d.t.geometry.PointCloud, positions: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the positions of a point cloud.
    """
    print("saving positions...")
    start_time = time.perf_counter()
    result_pcd_tensor = pcd_tensor.clone()

    result_pcd_tensor.point["positions"] = o3d.core.Tensor(
        positions, dtype=o3d.core.float32
    )
    end_time = time.perf_counter()
    print(f"Saved positions in {end_time - start_time:.2f} seconds")
    return result_pcd_tensor


def save_opacity(
    pcd_tensor: o3d.t.geometry.PointCloud, opacity: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the opacity of a point cloud.
    """
    print("saving opacity...")
    start_time = time.perf_counter()
    result_pcd_tensor = pcd_tensor.clone()

    result_pcd_tensor.point["opacity"] = o3d.core.Tensor(
        opacity, dtype=o3d.core.float32
    )
    end_time = time.perf_counter()
    print(f"Saved opacity in {end_time - start_time:.2f} seconds")
    return result_pcd_tensor


def save_colors(
    pcd_tensor: o3d.t.geometry.PointCloud, colors: np.ndarray
) -> o3d.t.geometry.PointCloud:
    """
    Save the colors of a point cloud.
    """
    print("saving colors...")

    start_time = time.perf_counter()
    result_pcd_tensor = pcd_tensor.clone()
    normalized_colors = colors / 255.0
    result_pcd_tensor.point["colors"] = o3d.core.Tensor(
        normalized_colors, dtype=o3d.core.float32
    )

    # recalculate f_dc_0, f_dc_1, f_dc_2 with the new colors
    SH_C0 = 1.0 / (2.0 * math.sqrt(math.pi))

    new_colors_in_SH = (normalized_colors - 0.5) / SH_C0

    result_pcd_tensor.point["f_dc_0"] = o3d.core.Tensor(
        new_colors_in_SH[:, 0].reshape(-1, 1), dtype=o3d.core.float32
    )
    result_pcd_tensor.point["f_dc_1"] = o3d.core.Tensor(
        new_colors_in_SH[:, 1].reshape(-1, 1), dtype=o3d.core.float32
    )
    result_pcd_tensor.point["f_dc_2"] = o3d.core.Tensor(
        new_colors_in_SH[:, 2].reshape(-1, 1), dtype=o3d.core.float32
    )
    end_time = time.perf_counter()
    print(f"Saved colors in {end_time - start_time:.2f} seconds")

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


def parse_headers(filepath: str):
    """Parse PLY header to extract all headers"""
    headers = []
    print(filepath)
    with open(filepath, "rb") as f:
        while True:
            line = f.readline()
            try:
                line_str = line.decode("ascii").strip()

                if line_str == "end_header":
                    break

                headers.append(line_str)
            except UnicodeDecodeError:
                break

    return headers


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


def preprocess_ply(input_path: str, output_path: str):
    pcd_tensor = o3d.t.io.read_point_cloud(input_path)

    # Convert using spherical harmonics formula
    # TODO: account for f_rest for higher spherical harmonics (currently only handles 0th order)
    SH_C0 = 1.0 / (2.0 * math.sqrt(math.pi))

    colors = o3d.core.concatenate(
        (
            pcd_tensor.point["f_dc_0"],
            pcd_tensor.point["f_dc_1"],
            pcd_tensor.point["f_dc_2"],
        ),
        1,
    )
    colors_converted = ((0.5 + colors * SH_C0) * 255.0).clip(0, 255)
    # colors_converted_clipped = colors_converted.clip(0, 255)

    # create new point cloud
    new_pcd_tensor = o3d.t.geometry.PointCloud()
    new_pcd_tensor.point["positions"] = pcd_tensor.point["positions"]
    new_pcd_tensor.point["colors"] = colors_converted

    existing_properties = parse_ply_properties(input_path)
    print(
        [
            prop
            for prop in existing_properties
            if prop not in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
        ]
    )

    for prop in existing_properties:
        if prop not in ["x", "y", "z"]:
            attr_np = pcd_tensor.point[prop].numpy()
            attr_np[np.isposinf(attr_np)] = 99.0
            attr_np[np.isneginf(attr_np)] = -99.0
            new_pcd_tensor.point[prop] = o3d.core.Tensor.from_numpy(attr_np)

    o3d.t.io.write_point_cloud(output_path, new_pcd_tensor)
    remove_open3d_comment(output_path)


if __name__ == "__main__":
    current_dir = Path(__file__).parent.parent
    test_assets_dir = current_dir / "test_assets"
    temp_dir = current_dir / "temp"
    print(parse_ply_properties(str(temp_dir / "augmented_pcd_tensor.ply")))
