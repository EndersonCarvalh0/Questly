"""Teste de integração com MariaDB real, perfis de teste exclusivos e IA simulada."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import delete
from sqlalchemy.exc import SQLAlchemyError, StatementError

from dev.test_app import CHUNK, RAIZ, _app
from src.database import Usuario, obter_engine
from src.memory import MAX_MESSAGES, Memoria


def abrir_pdf(nome: str, dados: bytes):
    at = _app().run(timeout=60)
    at.file_uploader[0].set_value((nome, dados, "application/pdf")).run(timeout=60)
    assert not at.exception, at.exception
    return at


def testar_memoria(perfil, outro_perfil):
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    dados = pdf.read_bytes()
    chave = hashlib.sha256(dados).hexdigest()
    memoria = Memoria(perfil, chave)
    outro = Memoria(outro_perfil, chave)
    diferente = Memoria(perfil, hashlib.sha256(dados + b"\n").hexdigest())
    assert memoria.carregar() == ("simples", [])
    at = abrir_pdf(pdf.name, dados)
    assert not at.session_state["chat_banco_erro"]
    at.selectbox(key="chat_estilo_seletor").select("analogia").run(timeout=60)
    assert memoria.carregar()[0] == "analogia"
    at.session_state["chat_index"] = SimpleNamespace(chunks=[CHUNK])
    at.session_state["chat_index_pdf_id"] = at.session_state["pdf_id"]
    with patch("src.agent.chat", return_value="Explicação com acentos e emoji 🎓"):
        at.chat_input[0].set_value("Do que trata o PDF?").run(timeout=60)
    assert not at.exception, at.exception
    mensagens = at.session_state["chat_messages"]
    assert len(mensagens) == 2 and mensagens[1]["fontes"]
    assert mensagens == memoria.carregar()[1]
    assert outro.carregar() == ("simples", [])
    assert diferente.carregar() == ("analogia", [])

    obter_engine().dispose()
    nova = abrir_pdf("renomeado.pdf", dados)
    assert nova.session_state["chat_messages"] == mensagens
    assert nova.selectbox(key="chat_estilo_seletor").value == "analogia"
    nova.session_state["chat_index"] = SimpleNamespace(chunks=[CHUNK])
    nova.session_state["chat_index_pdf_id"] = nova.session_state["pdf_id"]
    with (
        patch("src.agent.chat", side_effect=['{"acoes":[{"acao":"resumo"}]}', "Resposta local"]) as chat,
        patch.object(Memoria, "salvar_turno", side_effect=SQLAlchemyError("offline")),
    ):
        nova.chat_input[0].set_value("Resuma isso.").run(timeout=60)
        assert not nova.exception, nova.exception
        assert chat.call_args_list[0].args[0][-2]["content"] == mensagens[1]["content"]
        assert nova.session_state["chat_banco_erro"]
        assert nova.session_state["chat_messages"][-1]["content"] == "Resposta local"
        assert memoria.carregar()[1] == mensagens
    assert not abrir_pdf(pdf.name, dados + b"\n").session_state["chat_messages"]
    print("[OK] nova sessão, preferência, fontes e isolamento por perfil e conteúdo")

    try:
        memoria.salvar_turno(pdf.name, "incompleta", "erro", "pergunta", [{"erro": object()}])
    except StatementError:
        pass
    else:
        raise AssertionError("Esperava falha ao serializar uma fonte inválida")
    assert memoria.carregar()[1] == mensagens
    for n in range(MAX_MESSAGES // 2):
        memoria.salvar_turno(pdf.name, str(n), "resposta", "pergunta", [])
    nova = abrir_pdf(pdf.name, dados)
    assert len(nova.session_state["chat_messages"]) == MAX_MESSAGES
    next(b for b in nova.button if b.label == "Mostrar mensagens anteriores").click().run(timeout=60)
    assert nova.session_state["chat_messages"][:2] == mensagens
    diferente.salvar_turno(pdf.name, "outro PDF", "texto", "resumo", [])
    outro.salvar_turno(pdf.name, "outro perfil", "texto", "resumo", [])
    nova.button(key="chat_limpar").click().run(timeout=60)
    assert not nova.exception and not nova.session_state["chat_messages"]
    assert memoria.carregar() == ("analogia", [])
    assert diferente.carregar()[1][0]["content"] == "outro PDF"
    assert outro.carregar()[1][0]["content"] == "outro perfil"
    print("[OK] gravação atômica, paginação e exclusão restrita à conversa")

    with patch.object(Memoria, "carregar", side_effect=SQLAlchemyError("offline")):
        temporaria = abrir_pdf(pdf.name, dados)
        assert temporaria.session_state["chat_banco_erro"]
    temporaria.button(key="chat_reconectar").click().run(timeout=60)
    assert not temporaria.exception and not temporaria.session_state["chat_banco_erro"]
    print("[OK] modo temporário e reconexão")


def main():
    perfis = [f"teste-{uuid4().hex}" for _ in range(2)]
    with (
        patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "true", "QUESTLY_PERFIL": perfis[0]}),
        patch("urllib.request.urlopen", side_effect=OSError("offline")),
    ):
        try:
            testar_memoria(*perfis)
        finally:
            with obter_engine().begin() as conexao:
                conexao.execute(delete(Usuario).where(Usuario.perfil.in_(perfis)))


if __name__ == "__main__":
    main()
