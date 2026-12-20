"""Confirmação de e-mail e recuperação de senha."""
import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade():
    op.add_column("usuarios", sa.Column("email_confirmado", sa.Boolean(), nullable=False, server_default="0"))
    op.create_table(
        "codigos_email",
        sa.Column("usuario_id", sa.Integer(), sa.ForeignKey("usuarios.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("versao_sessao", sa.Integer(), nullable=False),
        sa.Column("finalidade", sa.String(16), nullable=False),
        sa.Column("resumo", sa.String(180)),
        sa.Column("emitido_em", sa.DateTime(), nullable=False),
        sa.Column("tentativas", sa.Integer(), nullable=False),
        sa.Column("inicio_janela", sa.DateTime(), nullable=False),
        sa.Column("envios", sa.Integer(), nullable=False),
        mysql_charset="utf8mb4",
    )


def downgrade():
    op.drop_table("codigos_email")
    op.drop_column("usuarios", "email_confirmado")
