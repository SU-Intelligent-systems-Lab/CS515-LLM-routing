"""Paper-aligned Matrix Factorization router."""

MATRIX_FACTORIZATION_ROUTER_NAME = "matrix_factorization"
MATRIX_FACTORIZATION_IMPLEMENTATION = "paper_bilinear_mf"
STRONG_ANCHOR_MODEL = "gpt-4-1106-preview"
WEAK_ANCHOR_MODEL = "mixtral-8x7b-instruct-v0.1"
MODEL_FILENAME = "model.pt"
MODEL_VOCAB_FILENAME = "model_vocab.json"
METADATA_FILENAME = "metadata.json"

__all__ = [
    "MATRIX_FACTORIZATION_IMPLEMENTATION",
    "MATRIX_FACTORIZATION_ROUTER_NAME",
    "METADATA_FILENAME",
    "MODEL_FILENAME",
    "MODEL_VOCAB_FILENAME",
    "STRONG_ANCHOR_MODEL",
    "WEAK_ANCHOR_MODEL",
]
