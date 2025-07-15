import time

import pyspz

from .io import parse_headers


def decompress_spz_to_ply(spz_path: str, ply_path: str, include_normals: bool = False):
    """
    Decompresses a file and saves the output as a PLY file.
    """
    with open(spz_path, "rb") as f:
        compressed_data = f.read()

    start_time = time.perf_counter()
    decompressed_data = pyspz.decompress(compressed_data, include_normals)
    end_time = time.perf_counter()

    with open(ply_path, "wb") as f:
        f.write(decompressed_data)

    print(
        f"Decompressed {len(compressed_data)} bytes to {len(decompressed_data)} bytes "
        f"in {end_time - start_time:.2f} ms."
    )

    return decompressed_data


def compress_ply_to_spz(
    input_ply_path: str, spz_path: str, compression_level: int = 3, workers: int = 3
):
    """
    Compresses a PLY file and saves the compressed data.
    """
    with open(input_ply_path, "rb") as f:
        raw_data = f.read()
    parsed_ply_data = parse_headers(input_ply_path)
    print(f"Parsed ply data: {parsed_ply_data}")
    try:
        start_time = time.perf_counter()
        compressed_data = pyspz.compress(
            raw_data, compression_level=compression_level, workers=workers
        )

        end_time = time.perf_counter()

        with open(spz_path, "wb") as f:
            f.write(compressed_data)

    except Exception as e:
        print(f"Error compressing {input_ply_path}: {e}")
        return None
    print(
        f"Compressed {len(raw_data)} bytes to {len(compressed_data)} bytes "
        f"in {end_time - start_time:.2f} ms."
    )
    return compressed_data


def main():
    # input_ply_path = "../test_assets/modern_office_building_with_windows.ply"
    input_ply_path = "../test_assets/augmented_pcd_tensor.ply"

    # Parsed ply data: ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    input_ply_path_2 = (
        "../test_assets/modern_office_building_with_windows_regression.ply"
    )
    spz_path = "../test_assets/modern_office_building_with_windows_compressed.spz"
    compress_ply_to_spz(input_ply_path, spz_path)
    decompress_spz_to_ply(spz_path, input_ply_path_2)


if __name__ == "__main__":
    main()
