"""Janela do chat e persistência de turnos por perfil e conteúdo do PDF."""

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.orm import Session

from src.database import Conversa, Mensagem, Tentativa, Usuario, obter_engine


MAX_MESSAGES = 20
GERAL = "geral"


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
                if item.recursos:
                    dados["recursos"] = item.recursos
                mensagens.append(dados)
            return usuario.estilo, mensagens[::-1]

    def salvar_estilo(self, estilo: str) -> None:
        comando = insert(Usuario).values(perfil=self.perfil, estilo=estilo)
        with Session(obter_engine()) as sessao, sessao.begin():
            sessao.execute(comando.on_duplicate_key_update(estilo=estilo))

    def salvar_turno(
        self, arquivo: str, pedido: str, resposta: str, acao: str, fontes: list[dict],
        recursos: dict | None = None,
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
                    acao=acao, fontes=fontes, recursos=recursos,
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

    def conversas(self):
        with Session(obter_engine()) as sessao:
            return sessao.execute(
                select(Conversa.pdf_sha256, Conversa.arquivo)
                .where(Conversa.usuario_id == self._usuario_id().scalar_subquery())
                .order_by(Conversa.id.desc())
            ).all()

    def registrar(self, dados) -> dict:
        """Devolve a primeira correção, inclusive se outra sessão a enviou antes."""
        with Session(obter_engine()) as sessao, sessao.begin():
            perfil = insert(Usuario).values(perfil=self.perfil)
            sessao.execute(perfil.on_duplicate_key_update(perfil=self.perfil))
            comando = insert(Tentativa).values(
                usuario_id=sessao.scalar(self._usuario_id()), id=dados["id"],
                pdf_sha256=self.pdf_sha256, dados=dados,
            )
            sessao.execute(comando.on_duplicate_key_update(id=Tentativa.id))
            return sessao.execute(
                select(Tentativa.dados).where(
                    Tentativa.id == dados["id"], Tentativa.pdf_sha256 == self.pdf_sha256,
                    Tentativa.usuario_id == self._usuario_id().scalar_subquery(),
                )
            ).scalar_one()

    def resultados(self, todos=False):
        filtro = select(Tentativa).where(Tentativa.usuario_id == self._usuario_id().scalar_subquery())
        if not todos:
            filtro = filtro.where(Tentativa.pdf_sha256 == self.pdf_sha256)
        with Session(obter_engine()) as sessao:
            return sorted(
                [{**t.dados, "escopo": t.pdf_sha256} for t in sessao.scalars(filtro)],
                key=lambda r: r["data"],
            )

    def atualizar_plano(self, identificador, feitas):
        with Session(obter_engine()) as sessao, sessao.begin():
            consulta = (select(Mensagem).join(Conversa)
                        .where(Conversa.usuario_id == self._usuario_id().scalar_subquery(),
                               Conversa.pdf_sha256 == self.pdf_sha256,
                               Mensagem.recursos.is_not(None))
                        .order_by(Mensagem.id.desc()).with_for_update())
            for msg in sessao.scalars(consulta):
                for plano in (msg.recursos or {}).get("planos", []):
                    if plano["id"] == identificador:
                        from sqlalchemy.orm.attributes import flag_modified
                        plano["feitas"] = feitas
                        flag_modified(msg, "recursos")
                        return
            raise ValueError("Plano não encontrado.")
