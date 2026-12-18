from typing import Literal

from pydantic import BaseModel, Field, field_validator


Acao = Literal[
    "pergunta",
    "visao_geral",
    "questoes",
    "resumo",
    "flashcards",
    "plano_estudo",
]
Estilo = Literal["simples", "passo_a_passo", "analogia"]


class Intencao(BaseModel):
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

    @field_validator("dias", mode="before")
    @classmethod
    def dias_padrao_se_invalido(cls, valor):
        try:
            numero = int(valor)
        except (TypeError, ValueError):
            return None
        return numero if 1 <= numero <= 365 else None

    @field_validator("minutos_por_dia", mode="before")
    @classmethod
    def minutos_padrao_se_invalido(cls, valor):
        try:
            numero = int(valor)
        except (TypeError, ValueError):
            return None
        return numero if 5 <= numero <= 600 else None


class EtapaPlano(BaseModel):
    dia: int = Field(ge=1)
    tema: str = Field(min_length=2)
    duracao_minutos: int = Field(ge=5, le=600)
    atividade: str = Field(min_length=3)


class PlanoEstudo(BaseModel):
    objetivo: str = Field(min_length=3)
    etapas: list[EtapaPlano] = Field(min_length=1)
