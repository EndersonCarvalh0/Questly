import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

sys.path.insert(0, ".")

from src.chunking import Chunk
import src.chunking as chunking
from src.llm import _cliente_openai
from src.retrieval import Indice, _indices_top_k
import src.pipeline as pipeline


def testar_selecao_top_k():
    scores = np.array([0.12, 0.91, 0.55, 0.82, 0.31, 0.99])
    esperado = np.argsort(-scores)[:3]
    obtido = _indices_top_k(scores, 3)
    assert obtido.tolist() == esperado.tolist()
    assert _indices_top_k(scores, 0).size == 0
    assert _indices_top_k(scores, None).tolist() == np.argsort(-scores).tolist()


def testar_busca_semantica_respeita_top_k():
    indice = Indice.__new__(Indice)
    indice.model = object()
    indice.chunks = [Chunk(str(i), [i + 1], 1) for i in range(6)]
    indice.matriz = np.array(
        [[0.12, 0], [0.91, 0], [0.55, 0], [0.82, 0], [0.31, 0], [0.99, 0]],
        dtype=np.float32,
    )
    with patch("src.retrieval.gerar_embedding_consulta", return_value=np.array([1, 0])):
        resultado = indice.buscar("consulta", top_k=2)
        vazio = indice.buscar("consulta", top_k=0)
    assert [trecho.chunk.texto for trecho in resultado] == ["5", "1"]
    assert vazio == []


def testar_indice_central_limitado():
    indice = Indice.__new__(Indice)
    indice.chunks = [Chunk(str(i), [i + 1], 1) for i in range(4)]
    indice.matriz = np.array(
        [[1, 0], [0.8, 0.2], [0.2, 0.8], [0, 1]], dtype=np.float32
    )
    resultado = indice.mais_central(top_k=2)
    assert len(resultado) == 2
    assert resultado[0].score >= resultado[1].score
    assert len(indice.mais_central()) == 4


def testar_cliente_http_reutilizado():
    cliente_a = _cliente_openai(
        "https://example.invalid/v1", "performance-test-key", 1, 1
    )
    cliente_b = _cliente_openai(
        "https://example.invalid/v1", "performance-test-key", 1, 1
    )
    assert cliente_a is cliente_b


def testar_modelo_carregado_uma_vez_em_acesso_concorrente():
    nome = "modelo-concorrente-teste"
    fake_modelo = object()
    with patch("sentence_transformers.SentenceTransformer", return_value=fake_modelo) as criar:
        with ThreadPoolExecutor(max_workers=4) as pool:
            modelos = list(pool.map(lambda _: chunking.get_model(nome), range(8)))
    assert criar.call_count == 1
    assert all(modelo is fake_modelo for modelo in modelos)
    chunking._re_cache.pop(nome, None)


def testar_pipeline_reutiliza_indice_precalculado():
    indice = Indice.__new__(Indice)
    indice.chunks = [Chunk(f"trecho {i}", [i + 1], 8) for i in range(3)]
    indice.matriz = np.eye(3, dtype=np.float32)
    resultado_falso = type(
        "ResultadoFalso",
        (),
        {
            "questoes": [],
            "logs": [],
            "descartadas": 0,
            "cancelado": False,
            "checagens": [],
        },
    )()
    with (
        patch.object(pipeline, "extrair_paginas", return_value=["texto do pdf"]),
        patch.object(pipeline, "validar_texto"),
        patch.object(pipeline, "get_model", side_effect=AssertionError("modelo reaberto")),
        patch.object(
            pipeline,
            "chunk_por_paginas",
            side_effect=AssertionError("chunks refeitos"),
        ),
        patch.object(
            pipeline,
            "Indice",
            side_effect=AssertionError("embeddings refeitos"),
        ),
        patch.object(pipeline, "gerar_questoes", return_value=resultado_falso),
    ):
        simulado = pipeline.gerar_simulado(
            b"pdf",
            1,
            modelo="modelo-teste",
            indice_precalculado=indice,
        )
    assert simulado.indice is indice
    assert simulado.chunks is indice.chunks


def testar_consumo_isolado():
    from threading import Barrier
    from types import SimpleNamespace
    from src.llm import chat, ultimo_consumo

    barreira = Barrier(2, timeout=10)

    def responder(model, **kwargs):
        uso = SimpleNamespace(prompt_tokens=int(model), completion_tokens=1, total_tokens=int(model)+1)
        escolha = SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        return SimpleNamespace(usage=uso, choices=[escolha])

    def executar(modelo):
        chat([], modelo=modelo, provedor="nvidia")
        barreira.wait()
        return ultimo_consumo()["total_tokens"]

    with patch("src.llm.get_client") as cliente, ThreadPoolExecutor(max_workers=2) as pool:
        cliente.return_value.chat.completions.create.side_effect = responder
        assert list(pool.map(executar, ["10", "50"])) == [11, 51]
    print("[OK] consumo isolado entre duas chamadas simultâneas")


def main():
    testar_consumo_isolado()
    testar_selecao_top_k()
    testar_busca_semantica_respeita_top_k()
    testar_indice_central_limitado()
    testar_cliente_http_reutilizado()
    testar_modelo_carregado_uma_vez_em_acesso_concorrente()
    testar_pipeline_reutiliza_indice_precalculado()
    print("[OK] reutilização HTTP e recuperação top-k")


if __name__ == "__main__":
    main()
