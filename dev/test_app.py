import os
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, ".")

from streamlit.testing.v1 import AppTest

from src.chunking import Chunk
from src.geracao import Checagem
from src.pipeline import Simulado
from src.retrieval import Trecho
from src.schema import Questao

RAIZ = Path(__file__).resolve().parent.parent

CHUNK = Chunk(
    "A clorofila fica nos cloroplastos e absorve a luz solar.",
    [1],
    12,
)
QUESTAO = Questao(
    enunciado="Onde fica a clorofila que absorve a luz solar?",
    alternativas=["Mitocôndria", "Cloroplasto", "Ribossomo", "Lisossomo"],
    correta=1,
    justificativa="A clorofila está nos cloroplastos.",
    evidencia="A clorofila fica nos cloroplastos",
    pagina=1,
)


def _app() -> AppTest:
    return AppTest.from_file(RAIZ / "app.py")


def _job(id: int = 1, progresso: float = 0.0) -> dict:
    return {
        "id": id,
        "fila": queue.Queue(),
        "cancelar": threading.Event(),
        "parando": False,
        "etapa": "Gerando e validando questões...",
        "progresso": progresso,
    }


def testar_render_inicial() -> None:
    at = _app()
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert len(at.tabs) == 3
    assert at.title
    print("[OK] app inicial renderizado")


def testar_render_chat_com_autores_e_fontes() -> None:
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    at = _app()
    at.run(timeout=60)
    at.file_uploader[0].set_value(
        (pdf.name, pdf.read_bytes(), "application/pdf")
    )
    at.run(timeout=60)
    at.session_state["chat_messages"] = [
        {"role": "user", "content": "Do que trata o PDF?"},
        {
            "role": "assistant",
            "content": "O material apresenta conceitos de teste de software.",
            "acao": "visao_geral",
            "fontes": [
                {
                    "pagina": "p. 1",
                    "texto": "Teste de software",
                    "score": None,
                }
            ],
        },
    ]
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert any(
        "Provedor ativo nesta conversa" in item.value for item in at.caption
    )
    markdown = [item.value for item in at.markdown]
    assert any("Você" in texto for texto in markdown)
    assert any("QuestIA" in texto for texto in markdown)
    assert any(exp.label == "Fontes consultadas" for exp in at.expander)
    print("[OK] chat renderiza autores, balões e fontes")


def testar_chat_composto_e_historico() -> None:
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    at = _app().run(timeout=60)
    at.file_uploader[0].set_value((pdf.name, pdf.read_bytes(), "application/pdf")).run(timeout=60)
    at.session_state["chat_index"] = SimpleNamespace(
        chunks=[CHUNK], buscar=lambda consulta, top_k: [Trecho(CHUNK, 0.9)]
    )
    at.session_state["chat_index_pdf_id"] = at.session_state["pdf_id"]
    pedido = "Resuma o arquivo e crie 3 flashcards."
    respostas = [
        '{"acoes":[{"acao":"resumo"},{"acao":"flashcards","quantidade":3}]}',
        "Resumo de teste", "Cartões de teste",
        '{"acoes":[{"acao":"pergunta","consulta":"Onde fica a clorofila?"}]}',
        "Nos cloroplastos.",
    ]
    with patch("src.agent.chat", side_effect=respostas) as chat:
        at.chat_input[0].set_value(pedido).run(timeout=60)
        assert not at.exception, at.exception
        mensagens = at.session_state["chat_messages"]
        assert len(mensagens) == 2 and mensagens[1]["acao"] == "multiplas"
        assert "1. Resumo" in mensagens[1]["content"] and "2. Flashcards" in mensagens[1]["content"]
        assert any("Etapas 1, 2" in m.value for m in at.markdown)
        assert sum(m["content"] == pedido for m in chat.call_args_list[0].args[0]) == 1
        at.chat_input[0].set_value("Onde fica isso?").run(timeout=60)
        assert not at.exception, at.exception
        historico = chat.call_args_list[3].args[0]
        assert [m["role"] for m in historico] == ["system", "user", "assistant", "user"]
        assert historico[1]["content"] == pedido and "Cartões de teste" in historico[2]["content"]
        assert at.session_state["chat_messages"][-1]["content"] == "Nos cloroplastos."
    print("[OK] chat combina ações, identifica fontes e envia o pedido uma única vez")


def testar_finalizacao_via_fila() -> None:
    sim = Simulado(
        questoes=[QUESTAO],
        trechos=[Trecho(chunk=CHUNK, score=0.9)],
        chunks=[CHUNK],
        logs=["Q1 tentativa 1: ok"],
        n_paginas=1,
        provedor="nvidia",
        modelo="teste",
        cancelado=True,
        duracao=1.23,
        checagens=[
            Checagem(1, 1, "Chamada ao LLM", "ok"),
            Checagem(1, 1, "Formato JSON", "ok"),
            Checagem(1, 1, "Estrutura, alternativas e índice", "ok"),
            Checagem(1, 1, "Evidência no contexto", "ok"),
            Checagem(1, 1, "Página da evidência", "corrigida", "de 2 para 1"),
        ],
    )
    sim.indice = object()
    sim.erro_geracao = "Conexão temporariamente indisponível."
    job = _job()
    at = _app()
    at.run(timeout=60)
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    at.file_uploader[0].set_value(
        (pdf.name, pdf.read_bytes(), "application/pdf")
    )
    at.run(timeout=60)
    pdf_id = at.session_state["pdf_id"]
    job["pdf_id"] = pdf_id
    job["fila"].put(("ok", sim, pdf_id))
    at.session_state["geracao"] = job
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert len(at.session_state["questoes"]) == 1
    assert at.session_state["duracao"] == 1.23
    assert at.session_state["cancelado"] is True
    assert len(at.session_state["checagens"]) == 5
    assert at.session_state["erro_geracao"] == sim.erro_geracao
    assert at.session_state["chat_index"] is sim.indice
    assert at.session_state["chat_index_pdf_id"] == pdf_id
    assert "Testes executados" in [s.value for s in at.subheader]
    print("[OK] fila, fragmento e finalização")


def testar_botao_parar() -> None:
    job = _job(id=2, progresso=0.33)
    at = _app()
    at.session_state["geracao"] = job
    at.run(timeout=60)
    assert not at.exception, at.exception
    botao = next(b for b in at.button if b.key == "parar_geracao_2")
    botao.click().run(timeout=60)
    assert not at.exception, at.exception
    assert job["cancelar"].is_set()
    assert job["parando"] is True
    print("[OK] botão Parar aciona o evento")


def testar_toggle_catalogo() -> None:
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    at = _app()
    at.run(timeout=60)
    assert not at.exception, at.exception
    at.file_uploader[0].set_value(
        (pdf.name, pdf.read_bytes(), "application/pdf")
    )
    at.run(timeout=60)
    assert not at.exception, at.exception
    provedor = next(
        s.value for s in at.selectbox if s.label == "Provedor do assistente"
    )
    at.session_state["catalogo"] = [
        "modelo-completo-a",
        "modelo-completo-b",
    ]
    at.session_state["catalogo_provedor"] = provedor
    at.run(timeout=60)
    assert not at.exception, at.exception
    assert any(b.label == "Usar modelos conhecidos" for b in at.button)
    assert not any(
        b.label == "Carregar catálogo completo" for b in at.button
    )
    botao = next(b for b in at.button if b.label == "Usar modelos conhecidos")
    botao.click().run(timeout=60)
    assert not at.exception, at.exception
    assert at.session_state["catalogo"] is None
    assert at.session_state["catalogo_provedor"] is None
    assert any(b.label == "Carregar catálogo completo" for b in at.button)
    print("[OK] catálogo alterna entre completo e modelos conhecidos")


def testar_filtro_de_paginas_na_ui() -> None:
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    at = _app()
    at.run(timeout=60)
    assert not at.exception, at.exception
    at.file_uploader[0].set_value(
        (pdf.name, pdf.read_bytes(), "application/pdf")
    )
    at.run(timeout=60)
    assert not at.exception, at.exception
    filtro = next(
        c
        for c in at.checkbox
        if c.label == "Restringir a um intervalo de páginas"
    )
    assert filtro.value is False
    filtro.set_value(True).run(timeout=60)
    assert not at.exception, at.exception
    inicio = next(n for n in at.number_input if n.label == "Página inicial")
    fim = next(n for n in at.number_input if n.label == "Página final")
    inicio.set_value(3).run(timeout=60)
    fim.set_value(5).run(timeout=60)
    assert not at.exception, at.exception
    assert any("páginas 3–5" in c.value for c in at.caption)
    inicio.set_value(8).run(timeout=60)
    fim.set_value(4).run(timeout=60)
    assert any("maior ou igual" in e.value for e in at.error)
    print("[OK] filtro opcional de páginas na interface")


@patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "false"})
def main() -> None:
    testar_render_inicial()
    testar_render_chat_com_autores_e_fontes()
    testar_chat_composto_e_historico()
    testar_finalizacao_via_fila()
    testar_botao_parar()
    testar_toggle_catalogo()
    testar_filtro_de_paginas_na_ui()


if __name__ == "__main__":
    main()
