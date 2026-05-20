"""Constants and helpers for random-router prediction variants."""

RANDOM_ROUTER_NAME = "random"
DEFAULT_BASELINE_VARIANT = "none"
RANDOM_MULTI_SEED_VARIANT = "multi_seed_mean"


def random_seed_variant(seed: int) -> str:
    """Return a stable training-variant string for one random seed."""
    return f"seed_{seed:06d}"


def is_random_seed_variant(training_variant: str) -> bool:
    """Return whether a training variant represents one random seed."""
    return training_variant.startswith("seed_")
