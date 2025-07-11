import numpy as np


def quaternion_from_normal(normal: np.ndarray) -> np.ndarray:
    """
    Create a quaternion that aligns the z-axis with the given normal vector.

    Args:
        normal: [3] normalized normal vector

    Returns:
        quaternion: [4] quaternion in (w, x, y, z) format
    """
    # Normalize the normal vector
    normal = normal / np.linalg.norm(normal)

    # Default z-axis
    z_axis = np.array([0.0, 0.0, 1.0])

    # If normal is already aligned with z-axis, return identity quaternion
    if np.allclose(normal, z_axis):
        return np.array([1.0, 0.0, 0.0, 0.0])

    # If normal is opposite to z-axis, rotate 180 degrees around x-axis
    if np.allclose(normal, -z_axis):
        return np.array([0.0, 1.0, 0.0, 0.0])

    # General case: find rotation from z-axis to normal
    axis = np.cross(z_axis, normal)
    axis = axis / np.linalg.norm(axis)

    # Calculate rotation angle
    cos_angle = np.dot(z_axis, normal)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))

    # Convert to quaternion
    sin_half_angle = np.sin(angle / 2)
    cos_half_angle = np.cos(angle / 2)

    quat = np.array(
        [
            cos_half_angle,
            axis[0] * sin_half_angle,
            axis[1] * sin_half_angle,
            axis[2] * sin_half_angle,
        ]
    )

    return quat
