"""Cadastro e sessões das contas de aluno no MariaDB."""
import hashlib
import hmac
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from threading import BoundedSemaphore
from typing import get_args

from email_validator import EmailNotValidError, validate_email
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database import Usuario, obter_engine
from src.schemas_agent import Estilo

MAX_FALHAS = 5
JANELA = timedelta(minutes=15)
SENHA_MINIMA = 15
# Cada cálculo scrypt aloca cerca de 128 MiB.
_calculos = BoundedSemaphore(2)
ERRO_ACESSO = "Dados de acesso inválidos. Após 5 erros, aguarde até 15 minutos."


@dataclass(frozen=True)
class Conta:
    id: int
    perfil: str
    versao: int
    nome: str
    email: str
    preferencias: dict
    estilo: str
    foto: bytes | None
    email_confirmado: bool

    @property
    def usuario(self):
        return self.perfil.removeprefix("aluno:")


def _conta(u):
    return Conta(u.id, u.perfil, u.versao_sessao, u.nome or "", u.email or "",
                 u.preferencias or {}, u.estilo, u.foto, u.email_confirmado)


def _derivar(senha, sal):
    with _calculos:
        return hashlib.scrypt(senha.encode(), salt=sal, n=2**17, r=8, p=1, maxmem=256*1024**2)


def _senha_nova(senha, confirmacao):
    if senha != confirmacao:
        raise ValueError("As senhas não coincidem.")
    if not SENHA_MINIMA <= len(senha) <= 256 or not senha.strip():
        raise ValueError(f"Use uma senha com {SENHA_MINIMA} a 256 caracteres.")
    sal = secrets.token_bytes(16)
    return sal.hex() + "." + _derivar(senha, sal).hex()


def _email(valor):
    try:
        endereco = validate_email(valor.strip(), check_deliverability=False).normalized.casefold()
    except EmailNotValidError:
        raise ValueError("Informe um e-mail válido.") from None
    if len(endereco.encode()) > 254:
        raise ValueError("O e-mail é muito longo.")
    return endereco


def _dados(nome, email, preferencias, estilo):
    nome = " ".join(nome.split())
    if not 2 <= len(nome) <= 120 or not all(c.isalpha() or c in " .’-'" for c in nome) or not any(c.isalpha() for c in nome):
        raise ValueError("Informe seu nome com 2 a 120 caracteres.")
    if estilo not in get_args(Estilo):
        raise ValueError("Escolha um estilo de explicação válido.")
    minutos = preferencias.get("minutos")
    if minutos is not None and (type(minutos) is not int or not 5 <= minutos <= 600):
        raise ValueError("Informe entre 5 e 600 minutos por dia.")
    prefs = {"minutos": minutos}
    for chave in ("objetivo", "disciplinas"):
        valor = " ".join(preferencias.get(chave, "").split())
        if len(valor) > 160:
            raise ValueError("Use até 160 caracteres em cada preferência.")
        prefs[chave] = valor
    return dict(nome=nome, email=_email(email), preferencias=prefs, estilo=estilo)


def preparar_foto(dados):
    if len(dados) > 2 * 1024**2:
        raise ValueError("Escolha uma foto de até 2 MB.")
    try:
        with Image.open(BytesIO(dados), formats=["JPEG", "PNG"]) as imagem:
            if imagem.width * imagem.height > 16_000_000:
                raise ValueError("Escolha uma imagem de até 16 megapixels.")
            miniatura = ImageOps.fit(ImageOps.exif_transpose(imagem).convert("RGB"), (160, 160))
            saida = BytesIO()
            miniatura.save(saida, "JPEG", quality=85)
            return saida.getvalue()
    except (OSError, Image.DecompressionBombError, SyntaxError):
        raise ValueError("Escolha uma foto JPG ou PNG válida.") from None


def _gravar(db):
    try:
        db.flush()
    except IntegrityError:
        raise ValueError("Nome de usuário ou e-mail indisponível.") from None


def cadastrar(usuario, nome, email, senha, confirmacao, preferencias, estilo):
    usuario = usuario.strip().casefold()
    if not re.fullmatch(r"[\w.-]{3,40}", usuario):
        raise ValueError("Use de 3 a 40 letras, números, pontos, traços ou sublinhados no usuário.")
    dados = _dados(nome, email, preferencias, estilo)
    registro = _senha_nova(senha, confirmacao)
    with Session(obter_engine()) as db, db.begin():
        aluno = Usuario(perfil="aluno:" + usuario, senha=registro, **dados)
        db.add(aluno)
        _gravar(db)
        return _conta(aluno)


def _identidade(conta):
    return select(Usuario).where(Usuario.id == conta.id, Usuario.perfil == conta.perfil,
                                 Usuario.versao_sessao == conta.versao, Usuario.senha.is_not(None))


def consultar_sessao(conta):
    with Session(obter_engine()) as db:
        aluno = db.scalar(_identidade(conta))
        return _conta(aluno) if aluno else None


@contextmanager
def _autenticar(consulta, senha):
    # O bloqueio da linha mantém o mesmo contador em abas e identificadores diferentes.
    with Session(obter_engine()) as db, db.begin():
        aluno = db.scalar(consulta.where(Usuario.senha.is_not(None)).with_for_update())
        agora = datetime.now(timezone.utc).replace(tzinfo=None)
        if aluno and aluno.inicio_falhas and agora - aluno.inicio_falhas >= JANELA:
            aluno.inicio_falhas, aluno.falhas_login = None, 0
        if aluno and aluno.falhas_login >= MAX_FALHAS:
            raise ValueError(ERRO_ACESSO)
        sal, esperado = aluno.senha.split(".") if aluno else ("00"*16, "00"*64)
        correto = hmac.compare_digest(_derivar(senha[:257], bytes.fromhex(sal)).hex(), esperado)
        if aluno and correto:
            aluno.falhas_login, aluno.inicio_falhas = 0, None
            yield db, aluno
            return
        if aluno:
            aluno.inicio_falhas = aluno.inicio_falhas or agora
            aluno.falhas_login += 1
    # Sair da transação antes de informar a falha evita reverter o contador.
    raise ValueError(ERRO_ACESSO)


def entrar(identificador, senha):
    valor = identificador.strip().casefold()
    if not valor or len(valor) > 254 or not senha or len(senha) > 256:
        raise ValueError(ERRO_ACESSO)
    filtro = Usuario.email == _email(valor) if "@" in valor else Usuario.perfil == "aluno:" + valor
    consulta = select(Usuario).where(filtro, Usuario.perfil.startswith("aluno:"))
    with _autenticar(consulta, senha) as (_, aluno):
        return _conta(aluno)


def editar(conta, nome, email, preferencias, estilo, foto, senha):
    dados = _dados(nome, email, preferencias, estilo)
    with _autenticar(_identidade(conta), senha) as (db, aluno):
        if aluno.email != dados["email"]:
            aluno.email_confirmado = False
            aluno.versao_sessao += 1
        for campo, valor in dados.items():
            setattr(aluno, campo, valor)
        aluno.foto = foto
        _gravar(db)
        return _conta(aluno)


def alterar_senha(conta, atual, nova, confirmacao):
    if atual == nova:
        raise ValueError("A nova senha precisa ser diferente da atual.")
    with _autenticar(_identidade(conta), atual) as (_, aluno):
        aluno.senha = _senha_nova(nova, confirmacao)
        aluno.versao_sessao += 1
        return _conta(aluno)


def excluir(conta, senha, confirmacao):
    if confirmacao.strip() != conta.usuario:
        raise ValueError("Digite o nome de usuário para confirmar a exclusão.")
    with _autenticar(_identidade(conta), senha) as (db, aluno):
        db.delete(aluno)
