import random
import uuid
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
    parse_ply_properties,
    preprocess_ply,
    remove_open3d_comment,
)


def generate_three_d_gen_augmentation(
    spz_file: str, num_augmentations: int = 1
) -> ThreeDGenTask:
    """
    @param input:str - base64 encoded spz file
    @param num_augmentations:int - number of augmentations to generate, default is 1.
    @returns output:ThreeDGenTask - ThreeDGenTask object
    """
    uid = str(uuid.uuid4())
    current_dir = Path(__file__).parent
    temp_dir = current_dir / "temp"
    spz_filename = spz_file[0:3]
    spz_file_decoded = pybase64.b64decode(spz_file)
    ply_file = pyspz.decompress(input=spz_file_decoded, include_normals=False)
    decompressed_ply_path = temp_dir / f"decompressed_{spz_filename}_{uid}.ply"
    with open(decompressed_ply_path, "wb") as f:
        f.write(ply_file)
    ready_ply_path = temp_dir / f"ready_{spz_filename}_{uid}.ply"
    preprocess_ply(
        str(decompressed_ply_path),
        str(ready_ply_path),
    )
    pcd_tensor = o3d.t.io.read_point_cloud(str(ready_ply_path))
    if pcd_tensor.is_empty():
        raise ValueError(f"Failed to load point cloud from {ready_ply_path}")
    print("Loaded ply file")
    print(pcd_tensor)

    seed = random.randint(0, 1000000)
    augmentation_strategy = generate_augmentation_strategy(
        rng_seed=seed,
        num_augmentations=num_augmentations,
        find_technique_list=list(FIND_METHODS.keys()),
        attack_technique_list=list(ATTACK_METHODS.keys()),
    )

    print(f"Augmentation strategy: {augmentation_strategy}")

    augmented_pcd_tensor = execute_augmentation_strategy(
        pcd_tensor, augmentation_strategy
    )

    output_ply_path = temp_dir / f"{spz_filename}_{uid}_augmented_pcd_tensor.ply"

    del augmented_pcd_tensor.point["normals"]

    o3d.t.io.write_point_cloud(str(output_ply_path), augmented_pcd_tensor)
    remove_open3d_comment(str(output_ply_path))
    print(
        f"Saved ply file with properties: {parse_ply_properties(str(output_ply_path))}"
    )

    output_spz_path = temp_dir / f"{spz_filename}_{uid}_augmented_pcd_tensor.spz"
    compress_ply_to_spz(str(output_ply_path), str(output_spz_path), 3, 3)

    with open(output_spz_path, "rb") as f:
        spz_file_output = f.read()

    return ThreeDGenTask(
        spz_file=pybase64.b64encode(spz_file_output).decode("utf-8"),
        augment=num_augmentations,
    )


if __name__ == "__main__":
    # for testing, delete in prod
    uid = str(uuid.uuid4())
    current_dir = Path(__file__).parent
    temp_dir = current_dir / "temp"
    test_assets_dir = current_dir / "test_assets"

    spz_path = test_assets_dir / "black_yellow_gaming_chair.spz"

    with open(spz_path, "rb") as f:
        compressed_data = f.read()
    base64_encoded_data = pybase64.b64encode(compressed_data).decode("utf-8")

    generate_three_d_gen_augmentation(base64_encoded_data)
