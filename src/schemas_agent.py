from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Acao = Literal[
    "conversa",
    "pergunta",
    "visao_geral",
    "questoes",
    "resumo",
    "flashcards",
    "plano_estudo",
]
Estilo = Literal[
    "simples", "passo_a_passo", "analogia", "tecnico", "socratico", "pratico", "revisao", "correcao"
]
MAX_ACOES = 6


class Ferramenta(BaseModel):
    nome: str = Field(min_length=1)
    descricao: str = Field(min_length=1)
    parametros: list[Literal["consulta", "quantidade", "estilo", "dias", "minutos_por_dia", "objetivo"]]


class PadraoExplicacao(BaseModel):
    nome: str = Field(min_length=1)
    instrucao: str = Field(min_length=1)


class Configuracao(BaseModel):
    estilos: dict[Estilo, PadraoExplicacao]
    acoes: dict[Acao, Ferramenta]


class Intencao(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    acao: Acao
    consulta: str = Field(default="", description="Tema a recuperar no material")
    quantidade: int = Field(default=5, ge=1, le=10)
    dias: int | None = Field(default=None, ge=1, le=365)
    minutos_por_dia: int | None = Field(default=None, ge=5, le=600)
    objetivo: str = ""
    estilo: Estilo | None = None

    @field_validator("consulta", "objetivo", mode="before")
    @classmethod
    def normalizar_texto_opcional(cls, valor):
        return "" if valor is None else valor

    @field_validator("quantidade", mode="before")
    @classmethod
    def quantidade_padrao_se_nula(cls, valor):
        return 5 if valor is None else valor

    @field_validator("dias", "minutos_por_dia", mode="before")
    @classmethod
    def disponibilidade_opcional(cls, valor):
        # Alguns modelos usam zero para um campo que o aluno não informou.
        return None if valor in (0, "0", "") else valor


class Planejamento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acoes: list[Intencao] = Field(min_length=1, max_length=MAX_ACOES)


class EtapaPlano(BaseModel):
    dia: int = Field(ge=1)
    tema: str = Field(min_length=2)
    duracao_minutos: int = Field(ge=5, le=600)
    atividade: str = Field(min_length=3)


class PlanoEstudo(BaseModel):
    objetivo: str = Field(min_length=3)
    etapas: list[EtapaPlano] = Field(min_length=1)

    def validar_disponibilidade(self, dias: int, minutos_por_dia: int) -> None:
        totais: dict[int, int] = {}
        for etapa in self.etapas:
            if etapa.dia > dias:
                raise ValueError(f"O dia {etapa.dia} ultrapassa o prazo de {dias} dia(s).")
            totais[etapa.dia] = totais.get(etapa.dia, 0) + etapa.duracao_minutos
            if totais[etapa.dia] > minutos_por_dia:
                raise ValueError(
                    f"O dia {etapa.dia} soma {totais[etapa.dia]} min e o limite é "
                    f"{minutos_por_dia} min."
                )
