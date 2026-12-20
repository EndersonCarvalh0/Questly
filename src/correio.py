"""Envio pelo Gmail. A conexão só é aberta ao solicitar uma mensagem."""
import os
import smtplib
import ssl
from email.message import EmailMessage

from dotenv import load_dotenv
from email_validator import EmailNotValidError, validate_email


class FalhaEnvio(Exception):
    pass


def _credenciais():
    usuario = os.getenv("GMAIL_USUARIO", "").strip()
    senha = "".join(os.getenv("GMAIL_SENHA_APP", "").split())
    try:
        validate_email(usuario, check_deliverability=False)
    except EmailNotValidError:
        return None
    if len(senha) != 16 or not senha.isascii():
        return None
    return usuario, senha


def configurado():
    return bool(_credenciais())


def enviar(destinatario, assunto, texto):
    credenciais = _credenciais()
    if not credenciais:
        raise FalhaEnvio("Configure o remetente e a senha de app do Gmail.")
    usuario, senha = credenciais
    mensagem = EmailMessage()
    mensagem["From"] = f"Questly <{usuario}>"
    mensagem["To"] = destinatario
    mensagem["Subject"] = assunto
    mensagem.set_content(texto)
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=12) as smtp:
            smtp.login(usuario, senha)
            smtp.send_message(mensagem)
    except smtplib.SMTPAuthenticationError:
        raise FalhaEnvio("O Gmail recusou a autenticação do remetente. Confira a senha de app.") from None
    except (OSError, ValueError):
        raise FalhaEnvio("Não consegui enviar a mensagem pelo Gmail. Tente novamente mais tarde.") from None


if __name__ == "__main__":
    load_dotenv()
    print("Configuração preenchida." if configurado() else "Preencha GMAIL_USUARIO e GMAIL_SENHA_APP no .env.")
