import random
from dataclasses import dataclass

from .config import ATTACK_METHODS, COMPATIBLE_FIND_AND_ATTACK_TECHNIQUES, FIND_METHODS


@dataclass
class AugmentationStrategy:
    rng_seed: int
    num_augmentations: int
    augmentation_technique_list: list[tuple[str, str]]


def generate_rng_seed() -> int:
    return random.randint(0, 1000000)


def get_valid_attacks_for_find(
    find_technique: str, attack_technique_list: list[str]
) -> list[str]:
    """Get valid attack techniques for a given find technique"""
    # If no specific rules, allow all attacks
    if find_technique not in COMPATIBLE_FIND_AND_ATTACK_TECHNIQUES:
        return attack_technique_list

    # Return only valid attacks that are also in the available list
    valid_attacks = COMPATIBLE_FIND_AND_ATTACK_TECHNIQUES[find_technique]
    return [attack for attack in valid_attacks if attack in attack_technique_list]


def generate_augmentation_strategy(
    rng_seed: int,
    num_augmentations: int,
    find_technique_list: list[str],
    attack_technique_list: list[str],
) -> AugmentationStrategy:
    find_techniques = find_technique_list.copy()
    used_attacks = set()

    augmentation_technique_list = []

    for _ in range(num_augmentations):
        if not find_techniques:
            raise ValueError("Not enough find techniques available")

        # Pick a random find technique
        find_idx = random.randint(0, len(find_techniques) - 1)
        find_technique = find_techniques.pop(find_idx)

        # Get valid attacks for this find technique
        valid_attacks = get_valid_attacks_for_find(
            find_technique, attack_technique_list
        )

        # Remove already used attacks
        available_attacks = [
            attack for attack in valid_attacks if attack not in used_attacks
        ]

        if not available_attacks:
            raise ValueError(f"No valid attacks available for {find_technique}")

        # Pick a random valid attack
        attack_technique = random.choice(available_attacks)
        used_attacks.add(attack_technique)

        augmentation_technique_list.append((find_technique, attack_technique))

    return AugmentationStrategy(
        rng_seed=rng_seed,
        num_augmentations=num_augmentations,
        augmentation_technique_list=augmentation_technique_list,
    )


def main():
    find_technique_list = list(FIND_METHODS.keys())
    attack_technique_list = list(ATTACK_METHODS.keys())

    num_request = 1
    augmentation_strategy_list = []
    for i in range(num_request):
        rng_seed = generate_rng_seed()
        number_of_individual_augmentation = i + 2
        augmentation_strategy = generate_augmentation_strategy(
            rng_seed,
            number_of_individual_augmentation,
            find_technique_list,
            attack_technique_list,
        )
        augmentation_strategy_list.append(augmentation_strategy)

    print(augmentation_strategy_list)


if __name__ == "__main__":
    main()
