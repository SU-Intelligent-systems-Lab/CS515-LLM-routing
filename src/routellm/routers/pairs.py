"""Weak/strong model pairs used for routed evaluation."""

PRIMARY_MODEL_PAIR: tuple[str, str] = ("ministral-3b", "gpt-5.4")
SECONDARY_MODEL_PAIRS: tuple[tuple[str, str], ...] = (
    ("gpt-5.4-nano", "gpt-5.4-mini"),
    ("gpt-5.4-nano", "gpt-5.4"),
    ("gpt-5.4-mini", "gpt-5.4"),
)
DEFAULT_MODEL_PAIRS: tuple[tuple[str, str], ...] = (
    PRIMARY_MODEL_PAIR,
    *SECONDARY_MODEL_PAIRS,
)


def active_model_pairs(
    model_names: list[str],
    requested_pairs: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Return configured weak/strong pairs whose models are available."""
    candidate_pairs = DEFAULT_MODEL_PAIRS if requested_pairs is None else tuple(requested_pairs)
    return [
        pair
        for pair in candidate_pairs
        if pair[0] in model_names and pair[1] in model_names
    ]


def parse_model_pair_values(values: list[str] | None) -> list[tuple[str, str]] | None:
    """Parse CLI weak:strong model-pair filters."""
    if values is None:
        return None
    pairs: list[tuple[str, str]] = []
    for value in values:
        if ":" not in value:
            raise ValueError(f"Model pair must use weak:strong format: {value}")
        weak_model, strong_model = value.split(":", maxsplit=1)
        if not weak_model or not strong_model:
            raise ValueError(f"Model pair must include both weak and strong model: {value}")
        pairs.append((weak_model, strong_model))
    return pairs
