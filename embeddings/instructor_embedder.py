"""Optional Instructor embedding backend (HKUNLP/instructor-*).

Primary production embeddings use BAAI/bge-large-en-v1.5 via EmbeddingModel.
This module provides an Instructor-compatible alternative when
EMBEDDING_BACKEND=instructor is set.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from logging_utils import setup_logging

logger = setup_logging("embeddings.instructor")


class InstructorEmbeddingModel:
    """
    Instructor embeddings wrapper.

    Uses `sentence-transformers` Instructor models when available.
    Instruction-aware: documents and queries can use different prompts.
    """

    def __init__(
        self,
        model_name: str = "hkunlp/instructor-large",
        device: str = "cpu",
        batch_size: int = 16,
        document_instruction: str = "Represent the email document for retrieval:",
        query_instruction: str = "Represent the email query for retrieving supporting emails:",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.document_instruction = document_instruction
        self.query_instruction = query_instruction
        self._model = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading Instructor model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        model = self._load()
        paired = [[self.document_instruction, t] for t in texts]
        vectors = model.encode(
            paired,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str, normalize: bool = True) -> np.ndarray:
        model = self._load()
        paired = [[self.query_instruction, text]]
        vectors = model.encode(
            paired,
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)[0]

    @property
    def dimension(self) -> int:
        model = self._load()
        return int(model.get_sentence_embedding_dimension())
