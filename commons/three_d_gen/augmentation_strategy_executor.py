import random

import open3d as o3d

from .augmentation_strategy_generator import AugmentationStrategy
from .config import ATTACK_METHODS, FIND_METHODS


def execute_augmentation_strategy(
    pcd_tensor: o3d.t.geometry.PointCloud, strategy: AugmentationStrategy
) -> o3d.t.geometry.PointCloud:
    """
    Execute an augmentation strategy on a PLY file.

    Args:
        ply_path: Path to the input PLY file
        strategy: AugmentationStrategy object

    Returns:
        Modified point cloud after all augmentations
    """

    # Set random seed for reproducibility
    random.seed(strategy.rng_seed)

    result_pcd_tensor = pcd_tensor.clone()

    # Execute each augmentation technique
    for find_method_name, attack_method_name in strategy.augmentation_technique_list:
        print(f"Executing: {find_method_name} -> {attack_method_name}")

        # Validate method existence
        if find_method_name not in FIND_METHODS:
            raise ValueError(f"Unknown find method: {find_method_name}")
        if attack_method_name not in ATTACK_METHODS:
            raise ValueError(f"Unknown attack method: {attack_method_name}")

        # Get the find method and create mask
        find_method_info = FIND_METHODS[find_method_name]
        mask = find_method_info["func"](pcd_tensor, **find_method_info["params"])

        # Get the attack method and apply augmentation
        attack_method_info = ATTACK_METHODS[attack_method_name]
        params = attack_method_info["params"].copy()  # Create a copy!

        if attack_method_info.get("seed_needed", False):
            params["seed"] = strategy.rng_seed

        result_pcd_tensor = attack_method_info["func"](
            result_pcd_tensor, mask, **params
        )

    return result_pcd_tensor
