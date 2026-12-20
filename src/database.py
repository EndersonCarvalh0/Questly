"""Conexão e tabelas compartilhadas pelo aplicativo e pelas migrações."""

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import (
    JSON, DateTime, ForeignKey, Index, LargeBinary, String, UniqueConstraint, create_engine, func,
)
from sqlalchemy.dialects.mysql import LONGBLOB, LONGTEXT
from sqlalchemy.types import UserDefinedType
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ARQUIVO_BANCO = Path(__file__).resolve().parents[1] / ".env.mariadb"


def banco_habilitado() -> bool:
    opcao = os.getenv("QUESTLY_DB_ENABLED", "auto").strip().lower()
    if opcao == "auto":
        return ARQUIVO_BANCO.is_file() or bool(os.getenv("MARIADB_DATABASE"))
    return opcao in {"true", "1", "sim"}


@lru_cache(maxsize=1)
def obter_engine() -> Engine:
    arquivo = dotenv_values(ARQUIVO_BANCO, interpolate=False)

    def valor(chave: str, padrao: str = "") -> str:
        return os.getenv(chave, arquivo.get(chave) or padrao)

    if not all(valor(k) for k in ("MARIADB_USER", "MARIADB_PASSWORD", "MARIADB_DATABASE")):
        raise ValueError("Configure o acesso ao banco em .env.mariadb.")
    url = URL.create(
        "mariadb+pymysql",
        username=valor("MARIADB_USER"),
        password=valor("MARIADB_PASSWORD"),
        host=valor("MARIADB_HOST", "127.0.0.1"),
        port=int(valor("MARIADB_PORT", "3307")),
        database=valor("MARIADB_DATABASE"),
        query={"charset": "utf8mb4"},
    )
    return create_engine(
        url, pool_pre_ping=True, pool_recycle=1800, hide_parameters=True,
        connect_args={"binary_prefix": True, "connect_timeout": 3, "read_timeout": 10, "write_timeout": 10},
    )


class Base(DeclarativeBase):
    pass


class Usuario(Base):
    __tablename__ = "usuarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    __table_args__ = (UniqueConstraint("email", name="uq_usuarios_email"),)

    nome: Mapped[str | None] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(254, collation="utf8mb4_bin"))
    email_confirmado: Mapped[bool] = mapped_column(server_default="0")
    preferencias: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    foto: Mapped[bytes | None] = mapped_column(LargeBinary)
    versao_sessao: Mapped[int] = mapped_column(server_default="1")
    falhas_login: Mapped[int] = mapped_column(server_default="0")
    inicio_falhas: Mapped[datetime | None] = mapped_column(DateTime)
    perfil: Mapped[str] = mapped_column(String(100, collation="utf8mb4_bin"), unique=True)
    senha: Mapped[str | None] = mapped_column(String(256))
    estilo: Mapped[str] = mapped_column(String(40), server_default="simples")


class CodigoEmail(Base):
    __tablename__ = "codigos_email"

    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id", ondelete="CASCADE"), primary_key=True)
    versao_sessao: Mapped[int]
    finalidade: Mapped[str] = mapped_column(String(16))
    resumo: Mapped[str | None] = mapped_column(String(180))
    emitido_em: Mapped[datetime]
    tentativas: Mapped[int]
    inicio_janela: Mapped[datetime]
    envios: Mapped[int]


class Conversa(Base):
    __tablename__ = "conversas"
    __table_args__ = (UniqueConstraint("usuario_id", "pdf_sha256", name="uq_usuario_pdf"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id", ondelete="CASCADE"))
    pdf_sha256: Mapped[str] = mapped_column(String(64))
    arquivo: Mapped[str] = mapped_column(String(255))


class Mensagem(Base):
    __tablename__ = "mensagens"
    __table_args__ = (Index("ix_mensagens_conversa_id", "conversa_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    conversa_id: Mapped[int] = mapped_column(ForeignKey("conversas.id", ondelete="CASCADE"))
    papel: Mapped[str] = mapped_column(String(12))
    conteudo: Mapped[str] = mapped_column(LONGTEXT)
    acao: Mapped[str | None] = mapped_column(String(40))
    recursos: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    fontes: Mapped[list[dict] | None] = mapped_column(JSON)
    criada_em: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Tentativa(Base):
    __tablename__ = "tentativas"
    __table_args__ = (Index("ix_tentativas_perfil", "usuario_id", "pdf_sha256"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id", ondelete="CASCADE"))
    pdf_sha256: Mapped[str] = mapped_column(String(64))
    dados: Mapped[dict] = mapped_column(JSON)


class Material(Base):
    __tablename__ = "materiais"
    __table_args__ = (UniqueConstraint("usuario_id", "hash_pdf", name="uq_material_perfil"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    usuario_id: Mapped[int] = mapped_column(ForeignKey("usuarios.id", ondelete="CASCADE"))
    hash_pdf: Mapped[str] = mapped_column(String(64))
    nome: Mapped[str] = mapped_column(String(255))
    pdf: Mapped[bytes] = mapped_column(LONGBLOB)


class Vetor(UserDefinedType):
    cache_ok = True

    def __init__(self, dimensoes=384, **kw):
        self.dimensoes = dimensoes

    def get_col_spec(self, **kw):
        return f"VECTOR({self.dimensoes})"


class Passagem(Base):
    __tablename__ = "passagens"

    material_id: Mapped[int] = mapped_column(ForeignKey("materiais.id", ondelete="CASCADE"), primary_key=True)
    posicao: Mapped[int] = mapped_column(primary_key=True)
    texto: Mapped[str] = mapped_column(LONGTEXT)
    paginas: Mapped[list[int]] = mapped_column(JSON)
    tokens: Mapped[int]
    vetor: Mapped[bytes] = mapped_column(Vetor())
