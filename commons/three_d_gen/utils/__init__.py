import numpy as np

from .generate_random_quaternion import generate_random_quaternion
from .io import (
    parse_headers,
    parse_ply_properties,
    parse_rot,
    preprocess_ply,
    remove_open3d_comment,
    save_colors,
    save_opacity,
    save_positions,
    save_rot,
)
from .pyspz_compression import compress_ply_to_spz, decompress_spz_to_ply
from .quaternion_from_normal import quaternion_from_normal

__all__ = [
    "quaternion_from_normal",
    "generate_random_quaternion",
    "parse_rot",
    "save_rot",
    "save_positions",
    "parse_ply_properties",
    "save_opacity",
    "decompress_spz_to_ply",
    "compress_ply_to_spz",
    "remove_open3d_comment",
    "X_AXIS",
    "Y_AXIS",
    "Z_AXIS",
    "parse_headers",
    "preprocess_ply",
    "save_colors",
]

# Standard axis constants for convenience
X_AXIS = np.array([1.0, 0.0, 0.0])
Y_AXIS = np.array([0.0, 1.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])
