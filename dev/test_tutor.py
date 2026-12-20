"""Cenários de estudo com provedor simulado, sem acesso à API externa."""
import os
import sys

import httpx
from openai import APIStatusError
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.test_app import QUESTAO, _app, sessao_teste
from src.agent import carregar_configuracao, planejar_acoes, processar_mensagem
from src.estudo import atividade, corrigir, diagnostico, respostas_do_chat
from src.llm import chat, monitorar, LLMConexaoError
from src.providers import ids_modelos
from src.tutor import saudacao


def testar_conversa():
    assert saudacao("Bia", 8) == "Bom dia, Bia!"
    at = _app().run(timeout=60)

    def enviar(pedido):
        at.chat_input[0].set_value(pedido).run(timeout=60)
        assert not at.exception and not at.error, (at.exception, at.error)
        return at.session_state["chat_messages"][-1]

    with patch("src.agent.chat", side_effect=AssertionError("Chamada desnecessária")):
        assert enviar("Olá, tudo bem?")["acao"] == "saudacao"
        assert "disciplina" in enviar("Tenho uma prova sexta")["content"]
        assert "tempo" in enviar("Engenharia de software")["content"]
        assert len(at.session_state["chat_messages"]) == 6
        assert enviar("Tenho um PDF")["acao"] == "orientacao"
        assert enviar("estou cansado")["acao"] == "motivacao"
        assert enviar("Tchau!")["acao"] == "despedida"

    with patch("src.agent.chat", side_effect=AssertionError("Não chamar o modelo sem tema")):
        pendente = enviar("Faça questões sobre")
        assert "Sobre qual assunto" in pendente["content"]
        assert pendente["recursos"]["aguardando_tema"]["acao"] == "questoes"
        assert "cancelei" in enviar("Cancelar")["content"]
        assert "Sobre qual assunto" in enviar("Faça uma questão sobre...")["content"]

    with patch("src.agent.gerar_questoes_livres", return_value=SimpleNamespace(
            questoes=[QUESTAO], erro=None, descartadas=0)) as gerar:
        msg = enviar("Biologia")
        assert gerar.call_args.args[:2] == ("Biologia", 1)
        assert "Gabarito" not in msg["content"] and msg["recursos"]["quizzes"]

    with patch("src.agent.chat", side_effect=AssertionError("Correção deve ser local")):
        assert "0 de 1" in enviar("1A")["content"]
        assert "já foi registrada" in enviar("B")["content"]
        assert len(at.session_state["resultados"]) == 1
        assert "Cloroplasto" in enviar("Mostre o gabarito")["content"]
        assert enviar("Revisar erros")["recursos"]["cartoes"]
        plano = enviar("Adapte meu plano")["recursos"]["planos"][0]
        at.checkbox(key=f"feito_{plano['id']}_0").set_value(True).run(timeout=60)
        assert not at.exception and plano["feitas"] == [0]
        assert any(m.label == "Tentativas" and m.value == "1" for m in at.metric)
    print("[OK] conversa sem PDF, gabarito original, progresso, cartões e checklist")


def testar_alternativas_no_chat():
    at = _app().run(timeout=60)
    segunda = QUESTAO.model_copy(update={"enunciado": "Em qual organela ocorre a fotossíntese?"})
    lote = SimpleNamespace(questoes=[QUESTAO, segunda], erro=None, descartadas=0)
    with patch("src.agent.gerar_questoes_livres", return_value=lote) as gerar, patch(
        "src.agent.chat", side_effect=AssertionError("As respostas devem ser corrigidas localmente")
    ):
        at.chat_input[0].set_value("Olá").run(timeout=60)
        at.chat_input[0].set_value("Faça duas questões sobre biologia").run(timeout=60)
        assert not at.exception and len(at.radio) == 2
        assert all(r.value is None and len(r.options) == 4 for r in at.radio)
        assert sum(QUESTAO.enunciado in m.value for m in at.markdown) == 1
        assert not any("Envie as letras" in m.value for m in at.markdown)
        assert not any(QUESTAO.justificativa in m.value for m in at.markdown)

        def corrigir():
            next(b for b in at.button if b.label == "Corrigir respostas").click().run(timeout=60)
            assert not at.exception, at.exception

        at.radio[0].set_value(at.radio[0].options[1])
        corrigir()
        assert not at.session_state["resultados"]
        assert any("questão 2" in aviso.value for aviso in at.warning)
        assert at.radio[0].value == "B) Cloroplasto"
        at.radio[1].set_value(at.radio[1].options[0])
        corrigir()
        assert any("1 de 2 acertos" in v.value for v in at.success)
        assert not at.radio
        assert any(QUESTAO.justificativa in m.value for m in at.markdown)
        assert at.session_state["resultados"][0]["respostas"] == [1, 0]
        at.chat_input[0].set_value("1B, 2B").run(timeout=60)
        assert len(at.session_state["resultados"]) == 1
        assert gerar.call_count == 1
    print("[OK] alternativas no chat, seleção incompleta, correção e nota única")


def testar_complemento():
    def pedir(texto, historico, indice=None):
        recursos = {}
        acao, resposta, _ = processar_mensagem(
            texto, historico, indice, "simples", "teste", "nvidia", recursos=recursos)
        return {"role": "assistant", "acao": acao, "content": resposta, "recursos": recursos}

    with patch("src.agent.chat", side_effect=AssertionError("Não chamar o planejador")):
        pendente = pedir("Crie duas questões sobre:", [], lambda: 1/0)
        assert pendente["acao"] == "esclarecimento"
        with patch("src.agent.executar_acao", return_value=("Questões", [])) as executar:
            from dev.test_app import CHUNK
            indice = SimpleNamespace(chunks=[CHUNK])
            pedir("Usar o PDF inteiro", [pendente], indice)
            etapa, trechos = executar.call_args.args[:2]
            assert etapa.acao == "questoes" and etapa.quantidade == 2 and not etapa.consulta
            assert trechos[0].chunk is CHUNK
            pedir("Fotossíntese", [pendente])
            assert executar.call_args.args[0].consulta == "Fotossíntese"
            pedir("Gere 3 flashcards sobre cálculo diferencial", [pendente])
            assert executar.call_args.args[0].acao == "flashcards"
            assert executar.call_args.args[0].quantidade == 3
            assert executar.call_args.args[0].consulta == "cálculo diferencial"
            pedir("Faça 2 questões sobre redes de computadores", [])
            assert executar.call_args.args[0].consulta == "redes de computadores"
    print("[OK] continuação com tema, PDF inteiro e mudança de atividade")


def testar_estudo():
    assert respostas_do_chat("2A, 1B", 2) == [1, 0]
    assert respostas_do_chat("1B 1A", 2) == []
    assert respostas_do_chat("A B C", 3) == [0, 1, 2]
    assert respostas_do_chat("boa noite", 2) is None
    r = corrigir(atividade([QUESTAO], "Biologia", "chat"), [1], "a.pdf")
    for n, intervalo in enumerate((3, 7, 14, 30, 30), 1):
        assert diagnostico([r]*n)[0]["dia"] == date.today() + timedelta(days=intervalo)
    acao, _, _ = processar_mensagem("Oi", [], lambda: 1/0, "simples", "modelo", "nvidia")
    assert acao == "saudacao"
    print("[OK] respostas numeradas e intervalos de revisão")


def testar_exportacao():
    import pymupdf
    from src.estudo import pdf_texto

    texto = "W" * 144 + "\n" + "Questões e revisão!\n" * 60
    with pymupdf.open(stream=pdf_texto("Simulado", texto)) as doc:
        assert len(doc) > 1
        extraido = "".join(p.get_text() for p in doc)
        assert extraido.count("W") == 144
        assert extraido.count("Questões e revisão!") == 60
    print("[OK] exportação com acentos, várias páginas e palavras largas")


def testar_revisoes_e_conversa():
    a = corrigir(atividade([QUESTAO], "Revisão", "chat"), [1], "a.pdf")
    b = corrigir(atividade([QUESTAO], "Revisão", "chat"), [0], "b.pdf")
    grupos = diagnostico([{**a, "escopo": "a"}, {**b, "escopo": "b"},
                          {**a, "escopo": "a", "tema": "REVISÃO"}])
    assert [(g["total"], g["nivel"]) for g in grupos] == [(1, "básico"), (2, "avançado")]
    assert respostas_do_chat("1A 2E", 2) == []

    with patch("src.agent.chat", return_value="Resposta") as modelo:
        for texto in ("O que é um arquivo JSON?", "O que significa PDF?"):
            assert processar_mensagem(texto, [], None, "simples", "teste", "nvidia")[1] == "Resposta"
        for texto in ("Leia o arquivo", "Resuma o PDF", "Do que trata este documento?"):
            assert processar_mensagem(texto, [], None, "simples", "teste", "nvidia")[0] == "orientacao"
        assert modelo.call_count == 2
        recursos = {}
        acao, msg, _ = processar_mensagem("Quero um plano", [], None, "simples", "teste", "nvidia",
                                         recursos=recursos)
        assert recursos["aguardando_tema"]["acao"] == "plano_estudo"
        historico = [{"role": "assistant", "content": msg, "acao": acao, "recursos": recursos}]
        with patch("src.agent.executar_acao", return_value=("Plano", [])) as executar:
            processar_mensagem("Biologia", historico, None, "simples", "teste", "nvidia")
            assert executar.call_args.args[0].acao == "plano_estudo"
            assert executar.call_args.args[0].consulta == "Biologia"
    print("[OK] histórico por material, planos pendentes e perguntas sobre arquivos")


def testar_reserva():
    registro = {}
    principal, reserva = ids_modelos("nvidia")[:2]
    with patch("src.llm.usa_ollama_local", return_value=False), patch(
        "src.llm._chamar", side_effect=[LLMConexaoError("DEGRADED"), "oi", "ok"]
    ) as chamada, monitorar(registro, reserva):
        assert chat([], modelo=principal, provedor="nvidia") == "oi"
        assert chat([], modelo=principal, provedor="nvidia") == "ok"
        assert [c.args[2] for c in chamada.call_args_list] == [principal, reserva, reserva]
    assert [c["status"] for c in registro["chamadas"]] == ["falhou", "ok", "ok"]
    print("[OK] troca de modelo no mesmo provedor e registro de chamadas")


def testar_reserva_por_validacao():
    principal, reserva = ids_modelos("nvidia")[:2]
    for alternativa in (reserva, None, "modelo-inexistente"):
        registro = {}
        with patch("src.llm.usa_ollama_local", return_value=False), patch(
            "src.llm._chamar", side_effect=['{"acoes":[]}', '{"acoes":[{"acao":"resumo"}]}']
        ) as chamada, monitorar(registro, alternativa):
            acoes = planejar_acoes("Resuma isso", [], principal, "nvidia", carregar_configuracao())
        assert acoes[0].acao == "resumo"
        esperado = reserva if alternativa == reserva else principal
        assert [c.args[2] for c in chamada.call_args_list] == [principal, esperado]
        assert registro["chamadas"][0]["status"] == "ações inválidas"
    print("[OK] troca por plano inválido respeita a configuração do aluno")


def testar_troca_por_falha():
    principal, reserva = ids_modelos("nvidia")[:2]
    with patch.dict(os.environ, {"LLM_API_KEY": "teste", "LLM_THINKING": "false"}):
        for status in (404, 410, 503, 401, 403, 429):
            http = httpx.Response(status, request=httpx.Request("POST", "https://test.invalid"))
            erro = APIStatusError("Falha", response=http, body={})
            resposta = SimpleNamespace(usage=None, choices=[
                SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")])
            registro = {}
            with patch("src.llm.get_client") as cliente, monitorar(registro, reserva):
                criar = cliente.return_value.with_options.return_value.chat.completions.create
                criar.side_effect = [erro, resposta]
                try:
                    assert chat([], modelo=principal, provedor="nvidia") == "ok"
                    assert status in (404, 410, 503)
                    assert registro["alternativo"] == reserva
                    assert [c.kwargs["model"] for c in criar.call_args_list] == [principal, reserva]
                    for c in criar.call_args_list:
                        assert not c.kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"]
                except APIStatusError:
                    assert status in (401, 403, 429)
                    assert criar.call_count == 1
    print("[OK] troca por indisponibilidade, sem repetir falhas de acesso ou cota")


@patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "false"})
@patch("src.acesso.exigir_login", new=sessao_teste)
def main():
    testar_estudo()
    testar_exportacao()
    testar_revisoes_e_conversa()
    testar_complemento()
    testar_reserva()
    testar_reserva_por_validacao()
    testar_troca_por_falha()
    testar_conversa()
    testar_alternativas_no_chat()


if __name__ == "__main__":
    main()
