import numpy as np

from .attack import (
    apply_chromatic_aberration,
    apply_color_bleed,
    apply_color_contamination,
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
    find_random_spherical_region,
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
    "apply_color_bleed": {
        "func": apply_color_bleed,
        "params": {
            "bleed_intensity": 4,
            "bleed_probability": 0.7,
            "k_neighbors": 15,
            "color_blur_sigma": 25.0,
        },
        "seed_needed": True,
    },
    "apply_chromatic_aberration": {
        "func": apply_chromatic_aberration,
        "params": {
            "aberration_intensity": 0.8,
            "aberration_probability": 0.8,
            "k_neighbors": 30,
        },
        "seed_needed": True,
    },
    "apply_color_contamination": {
        "func": apply_color_contamination,
        "params": {
            "contamination_intensity": 0.4,
            "contamination_probability": 0.6,
            "k_neighbors": 20,
            "spread_factor": 0.3,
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
    "find_random_spherical_region": {
        "func": find_random_spherical_region,
        "params": {
            "radius_range": (0.3, 0.5),
        },
    },
}

# @to-do this is all hard-coded. In the future should replace everything w variables.
# key: <find attack>
# value: <a list of attack techniques that we exclude for that find technique.>
INVALID_ATTACKS = {
    "detect_smooth_surfaces": ["invert_orientation"],
    "detect_edges": [],
    "detect_wringing_points": [],
    "detect_core_points": [],
    "find_random_spherical_region": [],
}
