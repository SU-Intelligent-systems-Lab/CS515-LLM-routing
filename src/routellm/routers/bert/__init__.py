"""Paper-aligned BERT classifier router."""

BERT_ROUTER_NAME = "bert"
BERT_IMPLEMENTATION = "paper_bert_base_binary_classifier"
BERT_BASE_MODEL_NAME = "bert-base-uncased"
MODEL_DIRNAME = "model"
TOKENIZER_DIRNAME = "tokenizer"
METADATA_FILENAME = "metadata.json"

__all__ = [
    "BERT_BASE_MODEL_NAME",
    "BERT_IMPLEMENTATION",
    "BERT_ROUTER_NAME",
    "METADATA_FILENAME",
    "MODEL_DIRNAME",
    "TOKENIZER_DIRNAME",
]
