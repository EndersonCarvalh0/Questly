"""Códigos de uso único para confirmar o endereço e recuperar o acesso."""
import hmac
import logging
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import BoundedSemaphore

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src import contas, correio
from src.database import CodigoEmail, Usuario, obter_engine

VALIDADE = timedelta(minutes=10)
INTERVALO = timedelta(minutes=1)
MAX_TENTATIVAS = 5
MAX_ENVIOS = 5
INVALIDO = "Código inválido ou expirado. Confira o código mais recente ou solicite outro."
CONFIRMAR = "confirmar"
RECUPERAR = "recuperar"
_fila = ThreadPoolExecutor(max_workers=2, thread_name_prefix="questly-email")
_vagas = BoundedSemaphore(16)
_log = logging.getLogger(__name__)


def _agora():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _aluno(db, email, conta):
    if conta:
        consulta = contas._identidade(conta).where(Usuario.email == email, Usuario.email_confirmado.is_(False))
    else:
        consulta = select(Usuario).where(Usuario.email == email, Usuario.email_confirmado.is_(True),
                                         Usuario.perfil.startswith("aluno:"), Usuario.senha.is_not(None))
    return db.scalar(consulta.with_for_update())


def _emitir(email, conta=None):
    finalidade = CONFIRMAR if conta else RECUPERAR
    with Session(obter_engine()) as db, db.begin():
        aluno = _aluno(db, email, conta)
        if not aluno:
            return
        agora = _agora()
        registro = db.get(CodigoEmail, aluno.id)
        if not registro:
            registro = CodigoEmail(usuario_id=aluno.id, inicio_janela=agora, envios=0)
            db.add(registro)
        elif agora - registro.inicio_janela >= timedelta(hours=1):
            registro.inicio_janela, registro.envios = agora, 0
        if registro.envios >= MAX_ENVIOS:
            raise ValueError("Limite de códigos atingido. Tente novamente em uma hora.")
        if (registro.emitido_em and registro.versao_sessao == aluno.versao_sessao
                and registro.finalidade == finalidade and agora - registro.emitido_em < INTERVALO):
            raise ValueError("Aguarde um minuto antes de solicitar outro código.")
        codigo = f"{secrets.randbelow(100_000_000):08d}"
        sal = secrets.token_bytes(16)
        resumo = sal.hex() + "." + contas._derivar(codigo, sal).hex()
        registro.resumo = resumo
        registro.versao_sessao = aluno.versao_sessao
        registro.finalidade = finalidade
        registro.emitido_em = agora
        registro.tentativas = 0
        registro.envios += 1
        usuario_id = aluno.id

    # A transmissão SMTP não mantém uma transação ou uma linha bloqueada.
    acao = "confirmar seu e-mail" if conta else "redefinir sua senha"
    try:
        correio.enviar(email, f"Questly | Código para {acao}",
                       f"Use este código no Questly para {acao}.\n\n{codigo}\n\n"
                       "Ele vale por 10 minutos e só pode ser usado uma vez. "
                       "Não compartilhe o código com ninguém.\n\n"
                       "Se você não fez o pedido, ignore esta mensagem.")
    except correio.FalhaEnvio:
        with Session(obter_engine()) as db, db.begin():
            registro = db.get(CodigoEmail, usuario_id, with_for_update=True)
            if registro and registro.resumo == resumo:
                registro.resumo = None
        raise


def solicitar_confirmacao(conta):
    if not conta.email or conta.email_confirmado:
        raise ValueError("Confira o e-mail do perfil.")
    _emitir(conta.email, conta)


def _agendar(funcao, *args):
    # O tempo de resposta público independe da existência da conta e da latência do Gmail.
    if not _vagas.acquire(blocking=False):
        raise correio.FalhaEnvio("Serviço de e-mail ocupado. Tente novamente em instantes.")

    def executar():
        try:
            funcao(*args)
        except (correio.FalhaEnvio, SQLAlchemyError) as erro:
            _log.warning("Falha no e-mail de conta (%s).", type(erro).__name__)
        except ValueError:
            # Os limites de envio não devem revelar uma conta a quem está fora dela.
            pass
        finally:
            _vagas.release()

    return _fila.submit(executar)


def solicitar_recuperacao(email):
    if not correio.configurado():
        raise correio.FalhaEnvio("O envio de e-mails ainda não está configurado.")
    return _agendar(_emitir, contas._email(email))


def _validar(email, codigo, *, conta=None, senha=None, confirmacao=None):
    codigo = codigo.strip()
    if not re.fullmatch("[0-9]{8}", codigo):
        raise ValueError(INVALIDO)
    with Session(obter_engine()) as db, db.begin():
        aluno = _aluno(db, email, conta)
        registro = db.get(CodigoEmail, aluno.id) if aluno else None
        if (not registro or not registro.resumo or registro.versao_sessao != aluno.versao_sessao
                or registro.finalidade != (CONFIRMAR if conta else RECUPERAR)
                or _agora() - registro.emitido_em >= VALIDADE):
            raise ValueError(INVALIDO)
        sal, esperado = registro.resumo.split(".")
        if hmac.compare_digest(contas._derivar(codigo, bytes.fromhex(sal)).hex(), esperado):
            if conta:
                aluno.email_confirmado = True
            else:
                aluno.senha = contas._senha_nova(senha, confirmacao)
                aluno.versao_sessao += 1
                aluno.falhas_login, aluno.inicio_falhas = 0, None
            registro.resumo = None
            return
        registro.tentativas += 1
        if registro.tentativas >= MAX_TENTATIVAS:
            registro.resumo = None
    # Persistir a tentativa incorreta antes de devolver a mensagem de erro.
    raise ValueError(INVALIDO)


def confirmar_email(conta, codigo):
    _validar(conta.email, codigo, conta=conta)


def redefinir_senha(email, codigo, senha, confirmacao):
    email = contas._email(email)
    _validar(email, codigo, senha=senha, confirmacao=confirmacao)
    try:
        _agendar(correio.enviar, email, "Questly | Senha alterada",
                 "A senha da sua conta foi redefinida e as sessões anteriores foram encerradas. "
                 "Se você não reconhece esta alteração, recupere o acesso e confira sua conta de e-mail.")
    except correio.FalhaEnvio:
        _log.warning("Não foi possível agendar o aviso de alteração de senha.")
