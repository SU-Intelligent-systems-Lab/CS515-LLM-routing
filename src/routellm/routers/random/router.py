"""Fixed-seed random router baseline."""

import hashlib

from routellm.routers.base import BaseRouter
from routellm.routers.random.index import DEFAULT_BASELINE_VARIANT, RANDOM_ROUTER_NAME


class RandomRouter(BaseRouter):
    """Score prompts with deterministic pseudo-random uniform values."""

    def __init__(
        self,
        seed: int,
        training_variant: str = DEFAULT_BASELINE_VARIANT,
    ) -> None:
        """Initialize a fixed-seed random router."""
        super().__init__(RANDOM_ROUTER_NAME, training_variant)
        self.seed = seed

    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Return a deterministic Uniform(0, 1) score for the prompt."""
        del prompt_embedding
        digest = hashlib.sha256(f"{self.seed}\n{prompt}".encode("utf-8")).digest()
        integer_value = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return integer_value / float(2**64 - 1)
