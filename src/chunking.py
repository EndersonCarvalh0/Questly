from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODELO_PADRAO = "intfloat/multilingual-e5-small"
PREFIXO_PASSAGE = "passage: "
PREFIXO_QUERY = "query: "

_re_cache: dict[str, SentenceTransformer] = {}
_model_lock = Lock()


def get_model(nome: str = MODELO_PADRAO) -> SentenceTransformer:
    if nome not in _re_cache:
        with _model_lock:
            if nome not in _re_cache:
                # Só precisamos da pilha PyTorch quando o aluno consulta ou salva um PDF.
                from sentence_transformers import SentenceTransformer
                _re_cache[nome] = SentenceTransformer(nome)
    return _re_cache[nome]


@dataclass
class Chunk:
    texto: str
    paginas: list[int]
    n_tokens: int

    @property
    def faixa_paginas(self) -> str:
        p = self.paginas
        if not p:
            return "?"
        if len(p) == 1:
            return f"p. {p[0]}"
        return f"p. {p[0]}-{p[-1]}"


def contar_tokens(model: SentenceTransformer, texto: str, prefixo: str = "") -> int:
    # conta com o prefixo e os tokens especiais, como o modelo realmente recebe
    ids = model.tokenizer.encode(prefixo + texto, add_special_tokens=True, verbose=False)
    return len(ids)


def _dividir_frases(texto: str) -> list[str]:
    # As evidências das questões precisam conservar a pontuação do original.
    return [f.strip() for f in re.split(r"\n+|(?<=[.!?])\s+", texto) if f.strip()]


def _partes_longas(frase, limite, contar):
    """Divide pelo texto original, sem decodificar tokens nem perder o fim da frase."""
    inicio = 0
    while inicio < len(frase):
        # Limita a janela para não tokenizar repetidamente uma linha de milhares de palavras.
        fim = min(len(frase), inicio + limite * 12)
        if fim == len(frase) and contar(frase[inicio:]) <= limite:
            yield frase[inicio:]
            return
        baixo, alto = inicio, fim
        while baixo < alto:
            meio = (baixo + alto + 1) // 2
            if contar(frase[inicio:meio]) <= limite:
                baixo = meio
            else:
                alto = meio - 1
        if baixo == inicio:
            raise ValueError("O limite de tokens é insuficiente para representar o texto.")
        corte = baixo
        if corte < len(frase) and not frase[corte].isspace():
            espaco = frase.rfind(" ", inicio, corte)
            if espaco > inicio and contar(frase[inicio:espaco]) <= limite:
                corte = espaco
        yield frase[inicio:corte].rstrip()
        inicio = corte
        while inicio < len(frase) and frase[inicio].isspace():
            inicio += 1


def chunk_por_paginas(
    paginas: list[str],
    max_tokens: int,
    sobreposicao: int,
    nome_modelo: str = MODELO_PADRAO,
    prefixo: str = PREFIXO_PASSAGE,
) -> tuple[list[Chunk], list[str]]:
    """Mede cada trecho completo, incluindo o prefixo e os tokens especiais."""
    model = get_model(nome_modelo)
    limite = min(max_tokens, model.max_seq_length)

    def contar(texto):
        return contar_tokens(model, texto, prefixo)

    if limite <= contar("") or sobreposicao < 0:
        raise ValueError("Confira o limite de tokens e a sobreposição.")
    avisos, chunks = [], []
    for pagina, texto in enumerate(paginas, 1):
        atual = []
        for frase in _dividir_frases(texto):
            if contar(frase) > limite:
                avisos.append(f"p. {pagina}: frase longa dividida em trechos de até {limite} tokens.")
                partes = _partes_longas(frase, limite, contar)
            else:
                partes = (frase,)
            for parte in partes:
                if atual and contar(" ".join([*atual, parte])) > limite:
                    completo = " ".join(atual)
                    chunks.append(Chunk(completo, [pagina], contar(completo)))
                    # Só mede as frases finais que podem caber na sobreposição.
                    inicio = len(atual)
                    while inicio > 0 and sobreposicao:
                        sufixo = " ".join(atual[inicio - 1:])
                        if contar(sufixo) > sobreposicao or contar(sufixo + " " + parte) > limite:
                            break
                        inicio -= 1
                    atual = atual[inicio:]
                atual.append(parte)
        if atual:
            completo = " ".join(atual)
            chunks.append(Chunk(completo, [pagina], contar(completo)))
    return chunks, avisos
