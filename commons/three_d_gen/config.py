from .attack import (
    create_random_orientation,
    invert_orientation,
    make_gaussian_invisible,
)
from .find import detect_edges, detect_smooth_surfaces

ATTACK_METHODS = {
    "create_random_orientation": {
        "func": create_random_orientation,
        "params": {},
        "seed_needed": True,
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
}
