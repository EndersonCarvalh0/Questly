"""Fluxo de recuperação no MariaDB real. A conexão com o Gmail é simulada."""
import os
import re
import smtplib
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import delete, select, update

from dev.test_app import _app
from dev.test_contas import clicar, preencher, rejeitado
from src import contas, correio, recuperacao as rec
from src.database import CodigoEmail, Usuario, obter_engine


def _codigo(mensagem):
    return re.search(r"\b[0-9]{8}\b", mensagem.get_content()).group()


def _adiantar(aluno, **campos):
    with obter_engine().begin() as db:
        db.execute(update(CodigoEmail).where(CodigoEmail.usuario_id == aluno.id).values(**campos))


def _enviar(email):
    rec.solicitar_recuperacao(email).result(timeout=30)


def testar_codigos(aluno, senha, smtp):
    enviar = smtp.send_message
    _enviar("desconhecido@example.com")
    _enviar(aluno.email)
    assert not enviar.called
    smtp.login.side_effect = smtplib.SMTPAuthenticationError(535, b"erro")
    try:
        rec.solicitar_confirmacao(aluno)
        raise AssertionError("Falha no Gmail ignorada")
    except correio.FalhaEnvio:
        pass
    smtp.login.side_effect = None
    with obter_engine().connect() as db:
        assert db.scalar(select(CodigoEmail.resumo).where(CodigoEmail.usuario_id == aluno.id)) is None
    _adiantar(aluno, emitido_em=rec._agora() - timedelta(minutes=2))
    rec.solicitar_confirmacao(aluno)
    confirmar = _codigo(enviar.call_args.args[0])
    rejeitado(rec.redefinir_senha, aluno.email, confirmar, senha, senha)
    rec.confirmar_email(aluno, confirmar)
    rejeitado(rec.confirmar_email, aluno, confirmar)
    aluno = contas.consultar_sessao(aluno)
    assert aluno.email_confirmado

    _enviar(aluno.email)
    primeiro = _codigo(enviar.call_args.args[0])
    total = enviar.call_count
    _enviar(aluno.email)
    assert total == enviar.call_count
    _adiantar(aluno, emitido_em=rec._agora() - timedelta(minutes=11))
    rejeitado(rec.redefinir_senha, aluno.email, primeiro, senha, senha)
    _enviar(aluno.email)
    segundo = _codigo(enviar.call_args.args[0])
    errado = "00000000" if segundo != "00000000" else "11111111"
    for _ in range(rec.MAX_TENTATIVAS):
        rejeitado(rec.redefinir_senha, aluno.email, errado, senha, senha)
    rejeitado(rec.redefinir_senha, aluno.email, segundo, senha, senha)
    assert contas.entrar(aluno.usuario, senha) == aluno

    _adiantar(aluno, emitido_em=rec._agora() - timedelta(minutes=2))
    _enviar(aluno.email)
    terceiro = _codigo(enviar.call_args.args[0])
    total = enviar.call_count
    _adiantar(aluno, emitido_em=rec._agora() - timedelta(minutes=2))
    _enviar(aluno.email)
    assert enviar.call_count == total
    alterado = contas.editar(aluno, aluno.nome, "novo." + aluno.email, {}, "simples", None, senha)
    assert not alterado.email_confirmado
    rejeitado(rec.redefinir_senha, aluno.email, terceiro, senha, senha)
    rejeitado(rec.redefinir_senha, alterado.email, terceiro, senha, senha)
    print("[OK] falha SMTP, e-mail não confirmado, limites, finalidade, expiração e mudança de endereço")


def testar_telas(aluno, senha, smtp):
    at = _app().run(timeout=60)
    preencher(at, **{"E-mail ou usuário": aluno.usuario, "Senha": senha})
    clicar(at, "Entrar")
    clicar(at, "Meu perfil")
    clicar(at, "Enviar código de confirmação")
    msg = smtp.send_message.call_args.args[0]
    assert str(msg["To"]) == aluno.email
    preencher(at, **{"Código de 8 dígitos": _codigo(msg)})
    clicar(at, "Confirmar e-mail")
    assert at.session_state["aluno"].email_confirmado

    pedidos = []
    original = rec._agendar

    def acompanhar(*args):
        trabalho = original(*args)
        pedidos.append(trabalho)
        return trabalho

    with patch.object(rec, "_agendar", side_effect=acompanhar):
        login = _app().run(timeout=60)
        clicar(login, "Esqueci minha senha")
        preencher(login, **{"E-mail": aluno.email.upper()})
        clicar(login, "Enviar código")
        pedidos[-1].result(timeout=30)
        assert any("Se houver" in i.value for i in login.info)
        msg = smtp.send_message.call_args.args[0]
        assert "redefinir" in str(msg["Subject"])
        codigo = _codigo(msg)
        nova = uuid4().hex
        preencher(login, **{"Código de 8 dígitos": codigo, "Nova senha": nova, "Confirmar nova senha": nova})
        clicar(login, "Redefinir senha")
        pedidos[-1].result(timeout=30)
        assert "Senha alterada" in str(smtp.send_message.call_args.args[0]["Subject"])
        assert not login.chat_input and not contas.consultar_sessao(aluno)
        at.run(timeout=60)
        assert not at.chat_input and "aluno" not in at.session_state
        rejeitado(rec.redefinir_senha, aluno.email, codigo, senha, senha)
        rejeitado(contas.entrar, aluno.usuario, senha)
        preencher(login, **{"E-mail ou usuário": aluno.email, "Senha": nova})
        clicar(login, "Entrar")
        assert login.chat_input and login.session_state["aluno"].email_confirmado
    print("[OK] confirmação no perfil, recuperação, uso único, revogação de sessão e nova senha")


def main():
    nomes = ["qa" + uuid4().hex for _ in range(2)]
    with (
        patch.dict(os.environ, {"QUESTLY_DB_ENABLED": "true", "GMAIL_USUARIO": "questly@example.com",
                                "GMAIL_SENHA_APP": "abcd efgh ijkl mnop"}),
        patch("src.correio.smtplib.SMTP_SSL") as cliente,
        patch("urllib.request.urlopen", side_effect=OSError("offline")),
    ):
        try:
            for teste, nome in zip((testar_codigos, testar_telas), nomes):
                senha = uuid4().hex
                aluno = contas.cadastrar(nome, "Ana Lima", nome + "@example.com", senha, senha, {}, "simples")
                teste(aluno, senha, cliente.return_value.__enter__.return_value)
            assert cliente.call_args.args == ("smtp.gmail.com", 465)
            cliente.return_value.__enter__.return_value.login.assert_called_with(
                "questly@example.com", "abcdefghijklmnop")
            with patch.dict(os.environ, {"GMAIL_SENHA_APP": ""}):
                assert not correio.configurado()
                login = _app().run(timeout=60)
                clicar(login, "Esqueci minha senha")
                assert next(b.disabled for b in login.button if b.label == "Enviar código")
        finally:
            with obter_engine().begin() as db:
                db.execute(delete(Usuario).where(Usuario.perfil.in_(["aluno:" + n for n in nomes])))


if __name__ == "__main__":
    main()
