"""Janela do chat e persistência de turnos por perfil e conteúdo do PDF."""

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.orm import Session

from src.database import Conversa, Mensagem, Usuario, obter_engine


MAX_MESSAGES = 20


def adicionar_mensagem(historico: list[dict], papel: str, conteudo: str) -> list[dict]:
    atualizado = [*historico, {"role": papel, "content": conteudo}]
    return atualizado[-MAX_MESSAGES:]


def limpar_memoria() -> list[dict]:
    return []


@dataclass(frozen=True)
class Memoria:
    perfil: str
    pdf_sha256: str

    def _usuario_id(self):
        return select(Usuario.id).where(Usuario.perfil == self.perfil)

    def carregar(self, limite: int = MAX_MESSAGES) -> tuple[str, list[dict]]:
        with Session(obter_engine()) as sessao:
            usuario = sessao.scalar(select(Usuario).where(Usuario.perfil == self.perfil))
            if usuario is None:
                return "simples", []
            consulta = (
                select(Mensagem)
                .join(Conversa)
                .where(Conversa.usuario_id == usuario.id, Conversa.pdf_sha256 == self.pdf_sha256)
                .order_by(Mensagem.id.desc())
                .limit(limite)
            )
            mensagens = []
            for item in sessao.scalars(consulta):
                dados = {"role": item.papel, "content": item.conteudo}
                if item.papel == "assistant":
                    dados.update(acao=item.acao, fontes=item.fontes or [])
                mensagens.append(dados)
            return usuario.estilo, mensagens[::-1]

    def salvar_estilo(self, estilo: str) -> None:
        comando = insert(Usuario).values(perfil=self.perfil, estilo=estilo)
        with Session(obter_engine()) as sessao, sessao.begin():
            sessao.execute(comando.on_duplicate_key_update(estilo=estilo))

    def salvar_turno(
        self, arquivo: str, pedido: str, resposta: str, acao: str, fontes: list[dict]
    ) -> None:
        # O par inteiro é gravado na mesma transação, inclusive na primeira visita.
        with Session(obter_engine()) as sessao, sessao.begin():
            perfil = insert(Usuario).values(perfil=self.perfil)
            sessao.execute(perfil.on_duplicate_key_update(perfil=self.perfil))
            usuario_id = sessao.scalar(self._usuario_id())
            conversa = insert(Conversa).values(
                usuario_id=usuario_id, pdf_sha256=self.pdf_sha256, arquivo=arquivo[:255]
            )
            sessao.execute(conversa.on_duplicate_key_update(arquivo=arquivo[:255]))
            conversa_id = sessao.scalar(
                select(Conversa.id).where(
                    Conversa.usuario_id == usuario_id, Conversa.pdf_sha256 == self.pdf_sha256
                )
            )
            sessao.add_all([
                Mensagem(conversa_id=conversa_id, papel="user", conteudo=pedido),
                Mensagem(
                    conversa_id=conversa_id, papel="assistant", conteudo=resposta,
                    acao=acao, fontes=fontes,
                ),
            ])

    def limpar(self) -> None:
        with Session(obter_engine()) as sessao, sessao.begin():
            sessao.execute(
                delete(Conversa).where(
                    Conversa.usuario_id == self._usuario_id().scalar_subquery(),
                    Conversa.pdf_sha256 == self.pdf_sha256,
                )
            )
