import numpy as np


def generate_random_quaternion(seed: int) -> np.ndarray:
    """
    Generate a uniformly random quaternion.

    Returns:
        quaternion: [4] random quaternion in (w, x, y, z) format
    """

    np.random.seed(seed)

    # Method from "Uniform Random Rotations" by Ken Shoemake
    u1, u2, u3 = np.random.uniform(0, 1, 3)

    quat = np.array(
        [
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3),
            np.sqrt(u1) * np.cos(2 * np.pi * u3),
        ]
    )

    return quat
