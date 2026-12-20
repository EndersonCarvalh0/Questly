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

from dev.test_app import CHUNK, RAIZ, _app, sessao_teste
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
    with patch("src.agent.chat", side_effect=AssertionError("Faltou perguntar o tema")):
        temporaria.chat_input[0].set_value("Faça 2 questões sobre").run(timeout=60)
        retomada = abrir_pdf(pdf.name, dados)
        assert retomada.session_state["chat_messages"][-1]["recursos"]["aguardando_tema"] == {
            "acao": "questoes", "quantidade": 2,
        }
        retomada.session_state["chat_index"] = SimpleNamespace(chunks=[CHUNK])
        retomada.session_state["chat_index_pdf_id"] = retomada.session_state["pdf_id"]
        with patch("src.agent.executar_acao", return_value=("Atividade pronta", [])) as executar:
            next(b for b in retomada.button if b.label == "Usar o PDF inteiro").click().run(timeout=60)
            assert not retomada.exception and executar.call_args.args[0].quantidade == 2
            assert executar.call_args.args[1][0].chunk is CHUNK
    print("[OK] esclarecimento retomado pelo MariaDB e uso do PDF inteiro")


def testar_questoes_no_historico(perfil):
    from dev.test_app import QUESTAO
    from src.estudo import atividade, texto_das_questoes
    from src.memory import GERAL

    chave = hashlib.sha256(uuid4().bytes).hexdigest()
    memoria = Memoria(perfil, chave)
    quiz = atividade([QUESTAO], "Fotossíntese", "chat")
    texto = ("**Questões**\n\n" + texto_das_questoes(quiz)
             + "\n\nEnvie as letras na ordem das questões ou peça o gabarito.")
    memoria.salvar_turno("Material antigo.pdf", "Crie uma questão", texto,
                         "questoes", [], {"quizzes": [quiz]})

    def abrir():
        at = _app().run(timeout=60)
        at.button(key=f"historico_{chave}").click().run(timeout=60)
        assert not at.exception and not at.chat_input, at.exception
        return at

    with patch("src.agent.chat", side_effect=AssertionError("Não regenerar o histórico")):
        at = abrir()
        outra = abrir()
        assert len(at.radio) == 1 and not any("Envie as letras" in m.value for m in at.markdown)
        at.radio[0].set_value(at.radio[0].options[1])
        next(b for b in at.button if b.label == "Corrigir respostas").click().run(timeout=60)
        assert not at.exception and memoria.resultados()[0]["arquivo"] == "Material antigo.pdf"
        outra.radio[0].set_value(outra.radio[0].options[0])
        next(b for b in outra.button if b.label == "Corrigir respostas").click().run(timeout=60)
        assert not outra.exception and any("1 de 1" in s.value for s in outra.success)
        assert len(memoria.resultados()) == 1 and memoria.resultados()[0]["respostas"] == [1]
        assert not Memoria(perfil, GERAL).resultados()
        nova = abrir()
        assert not nova.radio and any("1 de 1" in s.value for s in nova.success)
        next(b for b in nova.button if b.label == "Conversa geral").click().run(timeout=60)
        assert nova.chat_input and nova.session_state["pdf_sha256"] == GERAL

        quiz = atividade([QUESTAO], "Revisão", "chat")
        memoria.salvar_turno("Material antigo.pdf", "Outra questão", texto_das_questoes(quiz),
                             "questoes", [], {"quizzes": [quiz]})
        at = abrir()
        at.radio[0].set_value(at.radio[0].options[0])
        with patch.object(Memoria, "registrar", side_effect=SQLAlchemyError("offline")):
            next(b for b in at.button if b.label == "Corrigir respostas").click().run(timeout=60)
        assert not at.exception and quiz["id"] in at.session_state["notas_pendentes"]
        assert len(memoria.resultados()) == 1
        at.button(key="chat_reconectar").click().run(timeout=60)
        assert not at.exception and not at.session_state["notas_pendentes"]
        assert len(memoria.resultados()) == 2 and memoria.resultados()[-1]["respostas"] == [0]
    print("[OK] histórico sem PDF, duas sessões e nota pendente após reconexão")


def testar_biblioteca(perfil, outro):
    from src import biblioteca
    from src.contas import entrar, _derivar
    from src.estudo import atividade, corrigir
    from dev.test_app import QUESTAO
    nome = perfil.removeprefix("aluno:")
    senha = uuid4().hex
    # Registro anterior à migração, sem e-mail e com uma senha antiga de oito caracteres.
    senha = senha[:8]
    sal = uuid4().bytes
    with obter_engine().begin() as db:
        db.execute(Usuario.__table__.insert().values(
            perfil=perfil, senha=sal.hex() + "." + _derivar(senha, sal).hex()))
    assert entrar(nome, senha).perfil == perfil
    try:
        entrar(nome, senha + "x")
        raise AssertionError("Senha incorreta aceita")
    except ValueError:
        pass
    pdf = RAIZ / "eval" / "pdfs" / "Aula01_ConceitosBasicos.pdf"
    dados = pdf.read_bytes()
    chaves = [biblioteca.salvar(perfil, SimpleNamespace(name=pdf.name, getvalue=lambda: dados + extra))
              for extra in (b"", b"\n")]
    assert not biblioteca.listar(outro)
    try:
        biblioteca.abrir(outro, chaves)
        raise AssertionError("Material de outra conta foi aberto")
    except ValueError:
        pass
    arq = biblioteca.abrir(perfil, chaves)
    indice = biblioteca.IndiceBiblioteca(perfil, arq.partes)
    assert len(indice.buscar("teste de software")) == 3
    assert max(indice.chunks[-1].paginas) > arq.partes[0][3]
    memoria = Memoria(perfil, arq.file_id)
    quiz = atividade([QUESTAO], "Biologia", "chat")
    r = corrigir(quiz, [1], pdf.name)
    memoria.salvar_turno(arq.name, "Exercício", "Pergunta", "questoes", [], {"quizzes": [quiz]})
    assert memoria.carregar()[1][-1]["recursos"]["quizzes"] == [quiz]
    assert memoria.registrar(r) == r
    assert memoria.registrar({**r, "acertos": 0}) == r
    assert len(memoria.resultados()) == 1 and not Memoria(outro, arq.file_id).resultados()
    at = _app().run(timeout=60)
    assert not at.chat_input
    at.text_input[0].set_value(nome)
    at.text_input[1].set_value(senha)
    next(b for b in at.button if b.label == "Entrar").click().run(timeout=60)
    assert not at.exception and at.session_state["conta"] == perfil
    assert len(at.session_state["resultados"]) == 1
    at.chat_input[0].set_value("Olá").run(timeout=60)
    assert at.session_state["chat_messages"][-1]["acao"] == "saudacao"
    next(b for b in at.button if b.label == "Sair da conta").click().run(timeout=60)
    assert not at.exception and not at.chat_input and not at.session_state["resultados"]
    biblioteca.remover(perfil, chaves[0])
    assert list(biblioteca.listar(perfil)) == chaves[1:]
    print("[OK] contas, biblioteca, busca vetorial e notas por aluno")


def main():
    perfis = [f"teste-{uuid4().hex}" for _ in range(2)] + ["aluno:" + uuid4().hex]
    with (
        patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "true", "QUESTLY_PERFIL": perfis[0]}),
        patch("urllib.request.urlopen", side_effect=OSError("offline")),
    ):
        try:
            testar_biblioteca(perfis[2], perfis[1])
            with patch("src.acesso.exigir_login", new=sessao_teste):
                testar_memoria(*perfis[:2])
                testar_questoes_no_historico(perfis[0])
        finally:
            with obter_engine().begin() as conexao:
                conexao.execute(delete(Usuario).where(Usuario.perfil.in_(perfis)))


if __name__ == "__main__":
    main()
