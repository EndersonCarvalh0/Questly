"""Contas, atividades e biblioteca vetorial do aluno."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.mysql import LONGBLOB, LONGTEXT
from sqlalchemy.types import UserDefinedType

revision = "0002"
down_revision = "0001"


class Vector384(UserDefinedType):
    def get_col_spec(self, **kw):
        return "VECTOR(384)"


def upgrade():
    op.add_column("usuarios", sa.Column("senha", sa.String(256)))
    op.add_column("mensagens", sa.Column("recursos", sa.JSON()))
    op.create_table(
        "tentativas",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("usuario_id", sa.Integer, sa.ForeignKey("usuarios.id", ondelete="CASCADE"), nullable=False),
        sa.Column("pdf_sha256", sa.String(64), nullable=False),
        sa.Column("dados", sa.JSON(), nullable=False),
        mysql_charset="utf8mb4",
    )
    op.create_index("ix_tentativas_perfil", "tentativas", ["usuario_id", "pdf_sha256"])
    op.create_table(
        "materiais",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("usuario_id", sa.Integer, sa.ForeignKey("usuarios.id", ondelete="CASCADE"), nullable=False),
        sa.Column("hash_pdf", sa.String(64), nullable=False),
        sa.Column("nome", sa.String(255), nullable=False),
        sa.Column("pdf", LONGBLOB, nullable=False),
        sa.UniqueConstraint("usuario_id", "hash_pdf", name="uq_material_perfil"),
        mysql_charset="utf8mb4",
    )
    op.create_table(
        "passagens",
        sa.Column("material_id", sa.Integer, sa.ForeignKey("materiais.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("posicao", sa.Integer, primary_key=True),
        sa.Column("texto", LONGTEXT, nullable=False),
        sa.Column("paginas", sa.JSON(), nullable=False),
        sa.Column("tokens", sa.Integer, nullable=False),
        sa.Column("vetor", Vector384(), nullable=False),
        mysql_charset="utf8mb4",
    )


def downgrade():
    op.drop_table("passagens")
    op.drop_table("materiais")
    op.drop_table("tentativas")
    op.drop_column("mensagens", "recursos")
    op.drop_column("usuarios", "senha")
