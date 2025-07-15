import random

import open3d as o3d

from .augmentation_strategy_generator import AugmentationStrategy
from .config import ATTACK_METHODS, FIND_METHODS


def execute_augmentation_strategy(
    pcd_tensor: o3d.t.geometry.PointCloud, strategy: AugmentationStrategy
) -> o3d.t.geometry.PointCloud:
    """
    Execute an augmentation strategy on a point cloud.

    Args:
        pcd_tensor: Open3D tensor point cloud
        strategy: AugmentationStrategy object

    Returns:
        Modified point cloud after all augmentations
    """

    random.seed(strategy.rng_seed)

    result_pcd_tensor = pcd_tensor.clone()

    for find_method_name, attack_method_name in strategy.augmentation_technique_list:
        print(f"Executing: {find_method_name} -> {attack_method_name}")

        if find_method_name not in FIND_METHODS:
            raise ValueError(f"Unknown find method: {find_method_name}")
        if attack_method_name not in ATTACK_METHODS:
            raise ValueError(f"Unknown attack method: {attack_method_name}")

        find_method_info = FIND_METHODS[find_method_name]
        mask = find_method_info["func"](pcd_tensor, **find_method_info["params"])

        attack_method_info = ATTACK_METHODS[attack_method_name]
        attack_params = attack_method_info["params"].copy()

        if attack_method_info.get("seed_needed", False):
            attack_params["seed"] = strategy.rng_seed

        result_pcd_tensor = attack_method_info["func"](
            result_pcd_tensor, mask, **attack_params
        )

    return result_pcd_tensor
