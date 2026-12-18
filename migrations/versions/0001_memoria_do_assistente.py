"""Memória persistente do assistente."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

revision = '0001'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'usuarios',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('perfil', sa.String(length=100, collation='utf8mb4_bin'), nullable=False),
        sa.Column('estilo', sa.String(length=40), server_default='simples', nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('perfil'),
        mysql_charset='utf8mb4',
    )
    op.create_table(
        'conversas',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('usuario_id', sa.Integer(), nullable=False),
        sa.Column('pdf_sha256', sa.String(length=64), nullable=False),
        sa.Column('arquivo', sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(['usuario_id'], ['usuarios.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('usuario_id', 'pdf_sha256', name='uq_usuario_pdf'),
        mysql_charset='utf8mb4',
    )
    op.create_table(
        'mensagens',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('conversa_id', sa.Integer(), nullable=False),
        sa.Column('papel', sa.String(length=12), nullable=False),
        sa.Column('conteudo', mysql.LONGTEXT(), nullable=False),
        sa.Column('acao', sa.String(length=40), nullable=True),
        sa.Column('fontes', sa.JSON(), nullable=True),
        sa.Column('criada_em', sa.DateTime(), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['conversa_id'], ['conversas.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        mysql_charset='utf8mb4',
    )
    op.create_index('ix_mensagens_conversa_id', 'mensagens', ['conversa_id', 'id'], unique=False)


def downgrade() -> None:
    op.drop_table('mensagens')
    op.drop_table('conversas')
    op.drop_table('usuarios')
