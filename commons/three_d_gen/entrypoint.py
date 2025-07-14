import random
from pathlib import Path

import open3d as o3d
import pybase64
import pyspz

from .augmentation_strategy_executor import execute_augmentation_strategy
from .augmentation_strategy_generator import generate_augmentation_strategy
from .config import ATTACK_METHODS, FIND_METHODS
from .types import ThreeDGenTask
from .utils import (
    compress_ply_to_spz,
    decompress_spz_to_ply,
    parse_ply_properties,
    preprocess_ply,
    remove_open3d_comment,
)


def generate_three_d_gen_augmentation(
    spz_file: str | None = None, num_augmentations: int = 1
) -> ThreeDGenTask:
    current_dir = Path(__file__).parent
    temp_dir = current_dir / "temp"
    test_assets_dir = current_dir / "test_assets"
    if spz_file is not None:
        # TODO: add support for spz file input
        spz_file_decoded = pybase64.b64decode(spz_file)
        ply_file = pyspz.decompress(input=spz_file_decoded, include_normals=False)
        with open(temp_dir / "decompressed_ply_from_spz.ply", "wb") as f:
            f.write(ply_file)
        preprocess_ply(
            str(temp_dir / "decompressed_ply_from_spz.ply"),
            str(temp_dir / "decompressed_ply_from_spz_ready.ply"),
        )
        pcd_tensor = o3d.t.io.read_point_cloud(
            temp_dir / "decompressed_ply_from_spz_ready.ply"
        )
    else:
        # Load testing files if no input is provided
        spz_input_path = test_assets_dir / "modern_office_building_with_windows.spz"
        if spz_input_path.exists():
            # TODO: move this to below once i know how to handle spz file coming in as bytes, as well as the temp directories
            decompress_spz_to_ply(
                str(spz_input_path),
                str(temp_dir / "modern_office_building_with_windows_preprocessed.ply"),
            )
        preprocess_ply(
            str(temp_dir / "modern_office_building_with_windows_preprocessed.ply"),
            str(temp_dir / "modern_office_building_with_windows_ready.ply"),
        )
        # input_ply_path = temp_dir / "modern_office_building_with_windows_ready.ply"
        input_ply_path = test_assets_dir / "black_and_yellow_curved_gaming_chair_v4.ply"
        pcd_tensor = o3d.t.io.read_point_cloud(str(input_ply_path))

    print("Loaded ply file")
    print(pcd_tensor)

    seed = random.randint(0, 1000000)
    augmentation_strategy = generate_augmentation_strategy(
        rng_seed=seed,
        num_augmentations=num_augmentations,
        find_technique_list=list(FIND_METHODS.keys()),
        attack_technique_list=list(ATTACK_METHODS.keys()),
    )

    print("Generated augmentation strategy")
    print(augmentation_strategy)

    augmented_pcd_tensor = execute_augmentation_strategy(
        pcd_tensor, augmentation_strategy
    )

    output_ply_path = temp_dir / "augmented_pcd_tensor.ply"
    del augmented_pcd_tensor.point["normals"]

    o3d.t.io.write_point_cloud(str(output_ply_path), augmented_pcd_tensor)
    remove_open3d_comment(str(output_ply_path))
    print("Saved with properties:")
    print(parse_ply_properties(str(output_ply_path)))

    # TODO: need to think about how to handle the temp directories
    output_spz_path = temp_dir / "augmented_pcd_tensor.spz"
    compress_ply_to_spz(str(output_ply_path), str(output_spz_path), 3, 3)
    print(augmented_pcd_tensor)

    with open(output_spz_path, "rb") as f:
        spz_file = f.read()

    return ThreeDGenTask(
        spz_file=pybase64.b64encode(spz_file).decode("utf-8"),
        augment=num_augmentations,
    )


if __name__ == "__main__":
    generate_three_d_gen_augmentation()
