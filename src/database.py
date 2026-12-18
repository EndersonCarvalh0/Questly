"""Conexão e tabelas compartilhadas pelo aplicativo e pelas migrações."""

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import (
    JSON, DateTime, ForeignKey, Index, String, UniqueConstraint, create_engine, func,
)
from sqlalchemy.dialects.mysql import LONGTEXT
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
        connect_args={"connect_timeout": 3, "read_timeout": 10, "write_timeout": 10},
    )


class Base(DeclarativeBase):
    pass


class Usuario(Base):
    __tablename__ = "usuarios"

    id: Mapped[int] = mapped_column(primary_key=True)
    perfil: Mapped[str] = mapped_column(String(100, collation="utf8mb4_bin"), unique=True)
    estilo: Mapped[str] = mapped_column(String(40), server_default="simples")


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
    fontes: Mapped[list[dict] | None] = mapped_column(JSON)
    criada_em: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
