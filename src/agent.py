"""Roteamento controlado das ações do assistente de estudos."""

import json
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from openai import OpenAIError
from pydantic import ValidationError

from src.geracao import gerar_questoes
from src.llm import LLMConexaoError, chat, extrair_json
from src.prompts import montar_contexto
from src.retrieval import Trecho
from src.schemas_agent import (
    MAX_ACOES, Acao, Configuracao, Estilo, Intencao, Planejamento, PlanoEstudo,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def carregar_configuracao() -> dict:
    estilos = json.loads((CONFIG_DIR / "estilos_explicacao.json").read_text(encoding="utf-8"))
    funcoes = json.loads((CONFIG_DIR / "funcoes.json").read_text(encoding="utf-8"))
    config = Configuracao(estilos=estilos["estilos"], acoes=funcoes["acoes"])
    if set(config.acoes) != set(get_args(Acao)) or set(config.estilos) != set(get_args(Estilo)):
        raise ValueError("Faltam ações ou estilos na configuração do assistente.")
    return config.model_dump()


def _pedido_de_visao_geral(mensagem: str) -> bool:
    # Só dispense o planejador quando o pedido inteiro for uma consulta simples.
    texto = unicodedata.normalize("NFKD", mensagem.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.fullmatch(
        r"(?:(?:do que (?:se trata|fala|trata)|sobre o que e|explique) (?:o|esse|este)"
        r"|(?:qual e o )?(?:conteudo|visao geral) (?:do|desse|deste)) (?:arquivo|pdf)",
        texto.strip(" .?!"),
    ) is not None


def planejar_acoes(
    mensagem: str, historico: list[dict], modelo: str, provedor: str, config: dict,
) -> list[Intencao]:
    if _pedido_de_visao_geral(mensagem):
        return [Intencao(acao="visao_geral")]

    catalogo = json.dumps(config["acoes"], ensure_ascii=False)
    estilos = ", ".join(config["estilos"])
    sistema = (
        f"Planeje de 1 a {MAX_ACOES} ações para o pedido atual do estudante. "
        "Retorne apenas um objeto JSON com a lista acoes, na ordem solicitada. "
        "Inclua cada tarefa explícita, mesmo quando há mais de uma no pedido. "
        "Use o histórico somente para resolver referências, sem repetir tarefas antigas. "
        "Use apenas o campo acao e os parâmetros da função escolhida. "
        "Escreva uma consulta autossuficiente por tarefa, repetindo o tema quando necessário. "
        "Para o PDF inteiro, deixe consulta vazia. Preserve quantidades (1 a 10), "
        "dias (1 a 365), minutos_por_dia (5 a 600) e objetivo informados. "
        f"Use estilo apenas se solicitado ({estilos}). Omita parâmetros ausentes. "
        f"Catálogo de funções: {catalogo}\n"
        'Exemplo para explicar uma dúvida: '
        '{"acoes":[{"acao":"pergunta","consulta":"Como funciona um teste unitário?"}]}\n'
        'Exemplo para resumir o PDF e criar 3 cartões: '
        '{"acoes":[{"acao":"resumo"},{"acao":"flashcards","quantidade":3}]}'
    )
    prompt = [
        {"role": "system", "content": sistema},
        *historico,
        {"role": "user", "content": mensagem},
    ]
    resposta = chat(prompt, temperature=0, modelo=modelo, provedor=provedor)
    try:
        dados = extrair_json(resposta)
        # Aceita também o formato anterior, de uma única ação.
        if "acao" in dados:
            dados = {"acoes": [dados]}
        plano = Planejamento.model_validate(dados)
        for etapa in plano.acoes:
            permitidos = config["acoes"][etapa.acao]["parametros"]
            extras = etapa.model_fields_set.difference(permitidos, {"acao"})
            if extras:
                raise ValueError(f"Parâmetros incompatíveis com {etapa.acao}.")
        return plano.acoes
    except ValueError as erro:
        raise ValueError(
            f"Não consegui organizar as atividades. Tente reformular o pedido "
            f"com até {MAX_ACOES} ações do assistente."
        ) from erro


def _montar_plano(contexto: str, intencao: Intencao, modelo: str, provedor: str) -> str:
    dias = intencao.dias or 7
    minutos = intencao.minutos_por_dia or 30
    prompt = [
        {
            "role": "system",
            "content": (
                "Monte um plano de estudo apenas com os temas do material. "
                "Retorne somente JSON com objetivo e uma lista etapas. Cada etapa deve "
                "ter dia (começando em 1), tema, duracao_minutos (mínimo 5) e atividade. "
                "A soma das durações em cada dia deve caber na disponibilidade diária."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Objetivo: {intencao.objetivo or intencao.consulta or 'Revisar o material'}\n"
                f"Prazo em dias: {dias}\nDisponibilidade diária em minutos: {minutos}\n"
                f"Material de referência:\n{contexto}"
            ),
        },
    ]
    for tentativa in range(2):
        resposta = chat(prompt, temperature=0.2, modelo=modelo, provedor=provedor)
        try:
            plano = PlanoEstudo.model_validate(extrair_json(resposta))
            plano.validar_disponibilidade(dias, minutos)
            break
        except ValueError as erro:
            motivo = (
                "Confira o formato JSON e os campos obrigatórios."
                if isinstance(erro, (ValidationError, json.JSONDecodeError)) else str(erro)
            )
            if tentativa:
                raise ValueError(f"Não consegui validar o plano de estudo. {motivo}") from erro
            prompt = [
                *prompt,
                {"role": "assistant", "content": resposta},
                {"role": "user", "content": f"Refaça o plano completo em JSON. {motivo}"},
            ]
    linhas = [
        f"**Objetivo** · {plano.objetivo}\n",
        f"Prazo de {dias} dia(s) · até {minutos} min por dia\n",
    ]
    for etapa in sorted(plano.etapas, key=lambda item: item.dia):
        linhas.append(
            f"- **Dia {etapa.dia} — {etapa.tema} ({etapa.duracao_minutos} min):** "
            f"{etapa.atividade}"
        )
    return "\n".join(linhas)


def executar_acao(
    intencao: Intencao,
    trechos: list[Trecho],
    historico: list[dict],
    estilo: str,
    modelo: str,
    provedor: str,
    config: dict,
) -> tuple[str, list[dict]]:
    if not trechos:
        raise ValueError("Não encontrei trechos relevantes no PDF para este pedido.")
    contexto = montar_contexto([trecho.chunk for trecho in trechos])
    fontes = [
        {
            "pagina": trecho.chunk.faixa_paginas,
            "texto": trecho.chunk.texto,
            "score": trecho.score or None,
        }
        for trecho in trechos
    ]

    if intencao.acao == "questoes":
        resultado = gerar_questoes(
            [trecho.chunk for trecho in trechos],
            intencao.quantidade,
            modelo=modelo,
            provedor=provedor,
        )
        if not resultado.questoes:
            if resultado.erro:
                raise LLMConexaoError(resultado.erro)
            raise ValueError("Não foi possível gerar questões válidas com os trechos encontrados.")
        linhas = [f"Gerei {len(resultado.questoes)} questão(ões):\n"]
        if resultado.erro:
            linhas.append(
                f"\nA geração foi interrompida: {resultado.erro} "
                "As questões já concluídas foram mantidas."
            )
        elif resultado.descartadas:
            linhas.append(
                f"\n{resultado.descartadas} questão(ões) não passaram na validação."
            )
        for indice, questao in enumerate(resultado.questoes, start=1):
            linhas.extend(
                [
                    f"**{indice}. {questao.enunciado}**",
                    *[
                        f"{'ABCD'[pos]}) {opcao}"
                        for pos, opcao in enumerate(questao.alternativas)
                    ],
                    "",
                ]
            )
        linhas.append("Peça o gabarito quando quiser conferir as respostas.")
        return "\n".join(linhas), []

    if intencao.acao == "plano_estudo":
        return _montar_plano(contexto, intencao, modelo, provedor), fontes

    estilo_uso = intencao.estilo or estilo
    instrucao = config["estilos"].get(estilo_uso, config["estilos"]["simples"])["instrucao"]
    tema = intencao.consulta or "os principais temas do PDF"
    if intencao.acao == "visao_geral":
        sistema = (
            "Apresente em português uma visão geral do PDF com base nos trechos de "
            "diferentes partes do documento. Explique objetivos, conceitos, exemplos e "
            "relações em 2 a 4 parágrafos. Não deduza informações ausentes do material. "
            "Cite as páginas nas afirmações principais no formato [p. N]. "
            + instrucao
        )
        pedido = "Do que trata este arquivo? Apresente uma visão geral do material."
    elif intencao.acao == "pergunta":
        sistema = (
            "Você é um assistente de estudos. Responda à dúvida usando prioritariamente "
            "o material fornecido. Se ele não trouxer a resposta, diga isso. Não invente "
            "páginas nem evidências. Explique de acordo com o estilo solicitado: " + instrucao
        )
        pedido = f"Dúvida do estudante: {intencao.consulta}"
    elif intencao.acao == "resumo":
        sistema = "Resuma somente os trechos fornecidos, em tópicos claros. Estilo: " + instrucao
        pedido = f"Faça um resumo sobre: {tema}"
    elif intencao.acao == "flashcards":
        sistema = (
            "Crie flashcards em português somente com base nos trechos. Formate cada cartão "
            "como Pergunta: ... / Resposta: ... e inclua referência à página quando disponível. "
            + instrucao
        )
        pedido = f"Crie até {intencao.quantidade} flashcards sobre: {tema}"
    else:
        raise ValueError("Ação não reconhecida pelo assistente.")
    mensagens = [{"role": "system", "content": sistema}, *historico[-6:]]
    mensagens.append({"role": "user", "content": f"{pedido}\n\nTRECHOS DO PDF:\n{contexto}"})
    resposta = chat(mensagens, temperature=0.2, modelo=modelo, provedor=provedor)
    return resposta, fontes


def _buscar_trechos(indice, etapa: Intencao) -> list[Trecho]:
    chunks = indice.chunks
    if not chunks:
        return []
    consulta = etapa.consulta or etapa.objetivo
    if etapa.acao == "visao_geral" or not consulta:
        # Uma tarefa sobre o documento inteiro precisa cobrir início, meio e fim.
        limite = min(10, len(chunks))
        passo = (len(chunks) - 1) / max(1, limite - 1)
        return [Trecho(chunk=chunks[round(i * passo)], score=0.0) for i in range(limite)]
    top_k = 5 if etapa.acao in ("questoes", "flashcards") else 7
    return indice.buscar(consulta, top_k=min(top_k, len(chunks)))


def processar_mensagem(
    mensagem: str,
    historico: list[dict],
    indice,
    estilo: str,
    modelo: str,
    provedor: str,
    progresso: Callable[[int, int, str], None] | None = None,
) -> tuple[str, str, list[dict]]:
    config = carregar_configuracao()
    contexto = [
        {"role": item["role"], "content": item["content"]}
        for item in historico[-6:]
        if item.get("role") in ("user", "assistant") and not item.get("erro")
    ]
    etapas = planejar_acoes(mensagem, contexto, modelo, provedor, config)
    blocos = []
    fontes_unicas = {}
    for numero, etapa in enumerate(etapas, start=1):
        nome = config["acoes"][etapa.acao]["nome"]
        if progresso:
            progresso(numero, len(etapas), nome)
        if etapa.acao == "pergunta" and not etapa.consulta:
            etapa.consulta = mensagem
        try:
            trechos = _buscar_trechos(indice, etapa)
            resposta, fontes = executar_acao(
                etapa, trechos, contexto, estilo, modelo, provedor, config
            )
        except ValueError as erro:
            if len(etapas) == 1:
                raise
            blocos.append(f"### {numero}. {nome}\n\nNão consegui concluir esta etapa. {erro}")
            continue
        except (RuntimeError, OpenAIError) as erro:
            if not blocos:
                raise
            # A resposta parcial pode ser persistida. Não grave erros brutos do provedor.
            if isinstance(erro, LLMConexaoError):
                motivo = str(erro)
            else:
                motivo = "Pedido interrompido por falha no provedor."
            blocos.append(f"### {numero}. {nome}\n\n{motivo}")
            break

        if len(etapas) == 1:
            return etapa.acao, resposta, fontes

        blocos.append(f"### {numero}. {nome}\n\n{resposta}")
        # As próximas atividades podem se referir ao conteúdo que acabamos de gerar.
        contexto.extend([
            {"role": "user", "content": f"{nome} — {etapa.consulta or 'PDF inteiro'}"},
            {"role": "assistant", "content": resposta},
        ])
        for fonte in fontes:
            chave = (fonte["pagina"], fonte["texto"])
            registro = fontes_unicas.setdefault(chave, {**fonte, "etapas": []})
            if registro["score"] != fonte["score"]:
                registro["score"] = None
            registro["etapas"].append(numero)
    return "multiplas", "\n\n---\n\n".join(blocos), list(fontes_unicas.values())
