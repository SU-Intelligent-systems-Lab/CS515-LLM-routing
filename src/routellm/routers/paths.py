"""Router artifact path helpers."""

from pathlib import Path

from routellm.plotting_config import pair_slug


def router_prediction_path(
    data_dir: Path,
    dataset: str,
    router_name: str,
    training_variant: str,
    weak_model: str,
    strong_model: str,
) -> Path:
    """Return the JSONL path for router predictions on one dataset and pair."""
    return (
        data_dir
        / "eval"
        / "router_predictions"
        / dataset
        / router_name
        / training_variant
        / f"{pair_slug(weak_model, strong_model)}.jsonl"
    )
