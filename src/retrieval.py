from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from src.chunking import Chunk
from src.embeddings import gerar_embedding_consulta, gerar_embeddings, similaridade_cosseno


@dataclass
class Trecho:
    chunk: Chunk
    score: float


class Indice:
    def __init__(self, model: SentenceTransformer, chunks: list[Chunk]):
        self.model = model
        self.chunks = chunks
        self.matriz = gerar_embeddings(model, [c.texto for c in chunks])

    def buscar(self, consulta: str, top_k: int = 3) -> list[Trecho]:
        if not self.chunks or top_k <= 0:
            return []
        vetor = gerar_embedding_consulta(self.model, consulta)
        scores = similaridade_cosseno(self.matriz, vetor)
        ordem = _indices_top_k(scores, top_k)
        return [Trecho(chunk=self.chunks[i], score=float(scores[i])) for i in ordem]

    def mais_central(self, top_k: int | None = None) -> list[Trecho]:
        """Fallback sem tema: usa a média dos vetores como consulta."""
        if not self.chunks or top_k == 0 or (top_k is not None and top_k < 0):
            return []
        centro = self.matriz.mean(axis=0)
        norma = np.linalg.norm(centro)
        if norma > 0:
            centro = centro / norma
        scores = similaridade_cosseno(self.matriz, centro.astype(np.float32))
        ordem = _indices_top_k(scores, top_k)
        return [Trecho(chunk=self.chunks[i], score=float(scores[i])) for i in ordem]


def _indices_top_k(scores: np.ndarray, top_k: int | None) -> np.ndarray:
    total = len(scores)
    if total == 0 or top_k == 0 or (top_k is not None and top_k < 0):
        return np.empty(0, dtype=np.intp)
    if top_k is None or top_k >= total:
        return np.argsort(-scores)
    candidatos = np.argpartition(scores, total - top_k)[total - top_k :]
    return candidatos[np.argsort(-scores[candidatos])]
