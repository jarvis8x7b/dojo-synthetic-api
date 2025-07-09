import hashlib
import random
import uuid
from datetime import datetime, timezone

from loguru import logger

from commons.synthetic import AugmentStrategy


def gt_sorter(synthetic_data: dict) -> dict:
    gt = synthetic_data["ground_truth"]
    augment_type = synthetic_data["metadata"]["augment_type"]
    responses = synthetic_data["responses"]

    uuid_sum = 0
    for response in responses:
        uuid_sum += uuid.UUID(response["cid"]).int

    seed_prefix = f"{augment_type}-{uuid_sum}"
    
    # logger.info(f"Before Sort: {gt}")
    synthetic_data["ground_truth"] = sort(
        gt, seed_prefix=seed_prefix, shuffle_keys_count=3
    )
    # logger.info(f"After Sort: {synthetic_data['ground_truth']}")
    return synthetic_data


def sort(
    d: dict,
    seed_prefix: str = None,
    interval_minutes: int = 15,
    shuffle_keys_count: int = 2,
) -> dict:
    # if not isinstance(d, dict):
    #     logger.error("Expecting a dictionary. Not sorting")
    keys = list(d.keys())

    # Always fix the first key
    fixed = [keys[0]]
    rest = keys[1:]

    # Determine how many keys to shuffle
    # if shuffle_keys_count is None:
    #     shuffle_keys_count = len(rest)
    if shuffle_keys_count < 0 or shuffle_keys_count > len(rest):
        logger.error(
            "key count must be between 0 and the number of non-fixed keys. Not sorting"
        )
        return d

    to_shuffle = rest[:shuffle_keys_count]
    to_keep = rest[shuffle_keys_count:]

    # Use provided time or current UTC
    now = datetime.now(timezone.utc)
    minutes_since_midnight = now.hour * 60 + now.minute
    interval_index = minutes_since_midnight // interval_minutes
    date_str = now.strftime("%Y-%m-%d")

    seed_str = "-".join(
        [seed_prefix or "", date_str, str(interval_index), str(interval_minutes)]
    )
    
    hex_seed = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    # logger.info(f"sha256_seed: {hex_seed}")

    rng = random.Random(hex_seed)
    rng.shuffle(to_shuffle)

    ordered_keys = fixed + to_shuffle + to_keep
    return {k: i for i, k in enumerate(ordered_keys)}
