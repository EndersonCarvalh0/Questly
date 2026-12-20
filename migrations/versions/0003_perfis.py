"""Identidade, preferências e controle de acesso das contas existentes e novas."""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade():
    # E-mails nulos mantêm os perfis antigos independentes até o titular preencher os dados.
    op.add_column("usuarios", sa.Column("nome", sa.String(120)))
    op.add_column("usuarios", sa.Column("email", sa.String(254, collation="utf8mb4_bin")))
    op.create_unique_constraint("uq_usuarios_email", "usuarios", ["email"])
    op.add_column("usuarios", sa.Column("preferencias", sa.JSON()))
    op.add_column("usuarios", sa.Column("foto", sa.LargeBinary()))
    op.add_column("usuarios", sa.Column("versao_sessao", sa.Integer, nullable=False, server_default="1"))
    op.add_column("usuarios", sa.Column("falhas_login", sa.Integer, nullable=False, server_default="0"))
    op.add_column("usuarios", sa.Column("inicio_falhas", sa.DateTime()))


def downgrade():
    op.drop_constraint("uq_usuarios_email", "usuarios", type_="unique")
    for campo in ("inicio_falhas", "falhas_login", "versao_sessao", "foto", "preferencias", "email", "nome"):
        op.drop_column("usuarios", campo)
