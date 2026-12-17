import argparse

from dmech.examples import (
    gear_pair,
    gear_train,
    hand,
    n_body_pendulum,
    pendulum,
    rack_pinion,
    spring_pendulum,
    triple_pendulum,
)
from dmech.examples.registry import Example, ExampleRegistry

REGISTRY = ExampleRegistry([
    Example("spring", spring_pendulum.run, aliases=("spring_double",), default=True),
    Example("pendulum", pendulum.run),
    Example("triple", triple_pendulum.run, aliases=("triple_pendulum",)),
    Example("nbody", n_body_pendulum.run, aliases=("n_body",)),
    Example("gear", gear_pair.run),
    Example("gear_train", gear_train.run),
    Example("rack", rack_pinion.run, aliases=("rack_pinion",)),
    Example("hand", hand.run, aliases=("gripper", "manipulator")),
])


def main():
    parser = argparse.ArgumentParser(description="dmech example runner")
    parser.add_argument(
        "example",
        nargs="?",
        default=REGISTRY.default_name,
        choices=REGISTRY.names(),
        help=f"which example to run (default: {REGISTRY.default_name})",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5,
        help="number of bobs for n-body pendulum (default: 5)",
    )
    args = parser.parse_args()

    example = REGISTRY.get(args.example)
    print(f"Pre-calculating {example.name} trajectory with Scipy (RK45)...")
    example.run(args)


if __name__ == "__main__":
    main()