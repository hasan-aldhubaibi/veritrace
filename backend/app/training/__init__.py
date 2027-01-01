"""VeriTrace v2.0 real PyTorch model training package (zero data leakage, 4GB VRAM safe)."""

from app.training.dataset_builder import build_training_datasets, is_leaked_against_eval
from app.training.train_embedder import train_embedder_model
from app.training.train_nli_auditor import train_nli_auditor_model

__all__ = [
    "build_training_datasets",
    "is_leaked_against_eval",
    "train_embedder_model",
    "train_nli_auditor_model",
]
