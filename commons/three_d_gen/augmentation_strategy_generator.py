import random
from dataclasses import dataclass

from .config import ATTACK_METHODS, FIND_METHODS


@dataclass
class AugmentationStrategy:
    rng_seed: int
    num_augmentations: int
    augmentation_technique_list: list[tuple[str, str]]


def generate_rng_seed() -> int:
    return random.randint(0, 1000000)


def generate_augmentation_strategy(
    rng_seed: int,
    num_augmentations: int,
    find_technique_list: list[str],
    attack_technique_list: list[str],
) -> AugmentationStrategy:
    augmentation_technique_list = []
    for _ in range(num_augmentations):
        find_technique = random.choice(find_technique_list)
        attack_technique = random.choice(attack_technique_list)
        # TODO: perform validation on find_technique and attack_technique synergy
        augmentation_technique_list.append((find_technique, attack_technique))

    assert len(augmentation_technique_list) == num_augmentations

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
