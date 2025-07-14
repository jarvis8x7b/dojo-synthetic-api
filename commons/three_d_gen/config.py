import numpy as np

from .attack import (
    apply_sponge_wringing,
    apply_wavy_feel,
    create_random_orientation,
    invert_orientation,
    make_gaussian_invisible,
)
from .find import (
    detect_core_points,
    detect_edges,
    detect_smooth_surfaces,
    detect_wringing_points,
)

ATTACK_METHODS = {
    "create_random_orientation": {
        "func": create_random_orientation,
        "params": {},
        "seed_needed": True,
    },
    "apply_sponge_wringing": {
        "func": apply_sponge_wringing,
        "params": {
            "wringing_intensity": 1.0,
            "wringing_axis": np.random.choice(["x", "y", "z"]),
            "twist_turns": 0.05,
        },
        "seed_needed": False,
    },
    "apply_wavy_feel": {
        "func": apply_wavy_feel,
        "params": {
            "intensity": 1.0,
            "wave_axis": "z",
            "wave_frequency": 0.5,
        },
        "seed_needed": False,
    },
    "invert_orientation": {
        "func": invert_orientation,
        "params": {},
        "seed_needed": False,
    },
    "make_gaussian_invisible": {
        "func": make_gaussian_invisible,
        "params": {
            "invisible_probability": 0.9,
        },
        "seed_needed": True,
    },
}

FIND_METHODS = {
    "detect_smooth_surfaces": {
        "func": detect_smooth_surfaces,
        "params": {
            "smoothness_threshold": 0.1,
            "k_neighbors": 30,
        },
    },
    "detect_edges": {
        "func": detect_edges,
        "params": {
            "edge_threshold": 0.5,
            "k_neighbors": 30,
        },
    },
    "detect_wringing_points": {
        "func": detect_wringing_points,
        "params": {
            "wringing_axis": "z",
            "exclude_ends_ratio": 0.1,
            "density_threshold": -1,
        },
    },
    "detect_core_points": {
        "func": detect_core_points,
        "params": {
            "wringing_axis": "z",
            "core_radius_ratio": 0.3,
        },
    },
}


COMPATIBLE_FIND_AND_ATTACK_TECHNIQUES = {
    "detect_wringing_points": ["apply_sponge_wringing", "apply_wavy_feel"],
    "detect_core_points": ["apply_sponge_wringing", "apply_wavy_feel"],
}
