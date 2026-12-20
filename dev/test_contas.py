"""Testes com usuários descartáveis no MariaDB local, sem chamadas externas."""
import os
import sys
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from sqlalchemy import delete, select, update

from dev.test_app import _app
from src import contas
from src.agent import processar_mensagem
from src.database import Usuario, obter_engine
from src.memory import GERAL, Memoria


def rejeitado(funcao, *args):
    try:
        funcao(*args)
    except ValueError:
        return
    raise AssertionError(f"{funcao.__name__} aceitou dados inválidos")


def clicar(at, texto):
    next(b for b in at.button if b.label == texto).click().run(timeout=60)
    assert not at.exception, at.exception


def preencher(at, **campos):
    for nome, valor in campos.items():
        next(c for c in at.text_input if c.label == nome).set_value(valor)


def testar_acesso(usuario, outro):
    senha, nova = uuid4().hex, uuid4().hex
    email = usuario + "@example.com"
    at = _app().run(timeout=60)
    assert not at.chat_input and not at.sidebar.button
    with patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "false", "QUESTLY_EXIGIR_LOGIN": "false"}):
        fechado = _app().run(timeout=60)
        assert not fechado.chat_input and not fechado.sidebar.button and fechado.error
    clicar(at, "Criar uma conta")
    preencher(at, **{"Nome completo": "Ana Lima", "Nome de usuário": usuario, "E-mail": email,
                     "Senha": senha, "Confirmar senha": senha, "Objetivo de estudo": "ENEM",
                     "Disciplinas": "Biologia"})
    at.number_input[0].set_value(40)
    at.selectbox(key="estilo_perfil").select("analogia")
    clicar(at, "Criar conta")
    assert at.chat_input and at.session_state["chat_estilo"] == "analogia", at.error
    aluno = at.session_state["aluno"]
    assert aluno.email == email and aluno.preferencias["minutos"] == 40
    assert contas.entrar(email.upper(), senha) == aluno
    for endereco, confirmacao in ((email.upper(), senha), ("inválido", senha), (outro+"@example.com", "x")):
        rejeitado(contas.cadastrar, outro, "Outro aluno", endereco, senha, confirmacao, {}, "simples")

    at.chat_input[0].set_value("Olá").run(timeout=60)
    resposta = at.session_state["chat_messages"][-1]["content"]
    assert "Ana" in resposta and "40 minutos" in resposta and "Biologia" in resposta
    with patch("src.agent.executar_acao", return_value=("Plano", [])) as executar:
        processar_mensagem("Quero um plano", [], None, "simples", "teste", "nvidia",
                           preferencias=aluno.preferencias)
        pedido = executar.call_args.args[0]
        assert pedido.consulta == "Biologia" and pedido.minutos_por_dia == 40 and pedido.objetivo == "ENEM"
        with patch("src.agent.planejar_acoes", return_value=[
            pedido.model_copy(update={"minutos_por_dia": 15, "objetivo": "Vestibular"})]):
            processar_mensagem("Plano de 15 minutos para o vestibular", [], None, "simples",
                               "teste", "nvidia", preferencias=aluno.preferencias)
            assert executar.call_args.args[0].minutos_por_dia == 15
            assert executar.call_args.args[0].objetivo == "Vestibular"

    clicar(at, "Meu perfil")
    assert not at.chat_input
    foto = BytesIO()
    Image.new("RGB", (360, 220), "blue").save(foto, "PNG")
    rejeitado(contas.preparar_foto, b"arquivo invalido")
    at.file_uploader[0].set_value(("foto.png", foto.getvalue(), "image/png"))
    novo_email = "novo." + email
    preencher(at, **{"Nome completo": "Ana Maria", "E-mail": novo_email,
                     "Confirme sua senha para salvar": senha})
    clicar(at, "Salvar alterações")
    atualizado = at.session_state["aluno"]
    assert atualizado.nome == "Ana Maria" and atualizado.email == novo_email, at.error
    with Image.open(BytesIO(atualizado.foto)) as miniatura:
        assert miniatura.size == (160, 160) and miniatura.format == "JPEG"
    assert not contas.consultar_sessao(aluno)
    preencher(at, **{"Senha atual": senha, "Nova senha": nova, "Confirmar nova senha": nova})
    clicar(at, "Alterar senha")
    assert not contas.consultar_sessao(atualizado), at.error
    clicar(at, "Voltar aos estudos")
    assert at.chat_input and at.session_state["chat_messages"][-1]["content"] == resposta
    at.session_state["ultima_atividade"] = 0
    at.run(timeout=60)
    assert not at.exception and not at.chat_input and "aluno" not in at.session_state
    assert not at.session_state["chat_messages"]
    preencher(at, **{"E-mail ou usuário": novo_email, "Senha": nova})
    clicar(at, "Entrar")
    assert at.chat_input
    clicar(at, "Meu perfil")
    preencher(at, **{"Digite seu nome de usuário para confirmar": usuario, "Senha da conta": nova})
    clicar(at, "Excluir conta permanentemente")
    assert not at.chat_input and not Memoria(aluno.perfil, GERAL).carregar()[1]
    print("[OK] cadastro, preferências, perfil, senha, expiração, login por e-mail e exclusão")


def testar_limite(usuario):
    senha = uuid4().hex
    aluno = contas.cadastrar(usuario, "Ana Lima", usuario+"@example.com", senha, senha, {}, "simples")
    for n in range(contas.MAX_FALHAS):
        rejeitado(contas.entrar, aluno.email if n % 2 else usuario, "senha incorreta")
    rejeitado(contas.entrar, usuario, senha)
    with obter_engine().begin() as db:
        assert db.scalar(select(Usuario.falhas_login).where(Usuario.id == aluno.id)) == contas.MAX_FALHAS
        antes = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=16)
        db.execute(update(Usuario).where(Usuario.id == aluno.id).values(inicio_falhas=antes))
    assert contas.entrar(aluno.email, senha) == aluno
    print("[OK] limite compartilhado por usuário e e-mail, com desbloqueio automático")


def main():
    usuarios = ["qa" + uuid4().hex for _ in range(2)]
    with patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "true"}):
        try:
            testar_acesso(*usuarios)
            testar_limite(usuarios[1])
        finally:
            with obter_engine().begin() as db:
                db.execute(delete(Usuario).where(Usuario.perfil.in_(["aluno:" + u for u in usuarios])))


if __name__ == "__main__":
    main()
