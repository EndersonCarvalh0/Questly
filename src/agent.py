"""Roteamento controlado das ações do assistente de estudos."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from datetime import date
from uuid import uuid4
from typing import get_args

from openai import OpenAIError
from pydantic import ValidationError

from src.geracao import gerar_questoes, gerar_questoes_livres
from src.estudo import atividade, diagnostico, normalizar, texto_das_questoes
from src.tutor import atividade_direta, atividade_local, dialogo, pedir_tema
from src.llm import LLMConexaoError, chat, extrair_json, rejeitar_resposta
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
    texto = normalizar(mensagem)
    return re.fullmatch(
        r"(?:(?:do que (?:se trata|fala|trata)|sobre o que e|explique) (?:o|esse|este)"
        r"|(?:qual e o )?(?:conteudo|visao geral) (?:do|desse|deste)) (?:arquivo|pdf)",
        texto.strip(" .?!"),
    ) is not None


def _requer_anexo(mensagem: str) -> bool:
    """Distingue uma referência ao material de uma pergunta sobre formatos de arquivo."""
    texto = normalizar(mensagem)
    if _pedido_de_visao_geral(texto):
        return True
    if re.search(r"\b(?:meu|esse|este|desse|deste|nesse|neste|seu) (?:pdf|arquivo|documento|anexo)\b", texto):
        return True
    return bool(re.search(
        r"\b(?:pdf|arquivo|documento) (?:que (?:eu )?(?:enviei|anexei)|anexado|enviado|em anexo)\b"
        r"|\b(?:resuma|leia|analise|explique|use|abra|consulte|sintetize) (?:o )?(?:pdf|arquivo|documento|anexo)\b"
        r"|\b(?:do|no|pelo) (?:pdf|arquivo|documento|anexo)\b",
        texto,
    ))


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
        "Escolha conversa para interações pessoais ou quando for necessário esclarecer o pedido. "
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
    if config.get("livre"):
        sistema += (" Não há PDF. Use o tema da conversa como consulta, sem atribuir fontes. "
                    "Se faltar o tema, use conversa para pedir esclarecimento.")
    prompt = [
        {"role": "system", "content": sistema},
        *historico,
        {"role": "user", "content": mensagem},
    ]
    for tentativa in range(2):
        resposta = chat(prompt, temperature=0, modelo=modelo, provedor=provedor)
        try:
            return _validar_acoes(resposta, config)
        except ValueError:
            if tentativa == 0:
                rejeitar_resposta("ações inválidas")
                prompt = [*prompt, {"role": "assistant", "content": resposta}, {
                    "role": "user",
                    "content": (
                        'Refaça a seleção em JSON no formato {"acoes":[{"acao":"..."}]}. '
                        "Use apenas nomes e campos do catálogo, no mesmo nível de acao. "
                        "Se faltar informação, escolha conversa para pedir esclarecimento."
                    ),
                }]
    # Nenhuma ação foi autorizada. O chat pede esclarecimento sem executar uma parte inválida.
    return []


def _validar_acoes(resposta: str, config: dict) -> list[Intencao]:
    dados = extrair_json(resposta)
    if "acao" in dados:
        dados = {"acoes": [dados]}
    plano = Planejamento.model_validate(dados)
    for etapa in plano.acoes:
        permitidos = config["acoes"][etapa.acao]["parametros"]
        extras = etapa.model_fields_set.difference(permitidos, {"acao"})
        if extras:
            raise ValueError(f"Parâmetros incompatíveis com {etapa.acao}.")
    return plano.acoes


def _montar_plano(contexto: str, intencao: Intencao, modelo: str, provedor: str,
                   recursos=None, foco="") -> str:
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
                f"Prioridade de revisão: {foco}\n"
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
            rejeitar_resposta("plano inválido")
            prompt = [
                *prompt,
                {"role": "assistant", "content": resposta},
                {"role": "user", "content": f"Refaça o plano completo em JSON. {motivo}"},
            ]
    if recursos is not None:
        plano.etapas.sort(key=lambda e: e.dia)
        recursos.setdefault("planos", []).append({
            **plano.model_dump(), "id": uuid4().hex, "dias": dias, "minutos": minutos,
            "inicio": date.today().isoformat(), "feitas": [],
        })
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
    recursos = config.get("recursos", {})
    livre = config.get("livre", False)
    tema = intencao.consulta or intencao.objetivo or "os principais temas do PDF"
    estilo_uso = intencao.estilo or estilo
    instrucao = config["estilos"].get(estilo_uso, config["estilos"]["simples"])["instrucao"]
    if intencao.acao == "conversa" or (livre and intencao.acao == "pergunta"):
        sistema = (
            "Você é Questly, tutor brasileiro acolhedor e direto. Converse naturalmente em português. "
            "Acompanhe o objetivo, faça no máximo uma pergunta por vez se faltar informação, "
            "sugira um próximo passo concreto. Não diga que consultou arquivos ou executou ações. "
            "Responda com conhecimento geral quando pertinente. " + instrucao
        )
        return chat([{"role": "system", "content": sistema}, *historico[-6:],
                     {"role": "user", "content": intencao.consulta}],
                    modelo=modelo, provedor=provedor), []
    if not trechos and not livre:
        raise ValueError("Não encontrei trechos relevantes no PDF para este pedido.")
    if livre and not intencao.consulta and not intencao.objetivo:
        return "Qual assunto vamos estudar? Você também pode anexar o material.", []
    contexto = ("Conhecimento geral sobre " + (intencao.consulta or intencao.objetivo)
                if livre else montar_contexto([trecho.chunk for trecho in trechos]))
    fontes = [
        {
            "pagina": trecho.chunk.faixa_paginas,
            "texto": trecho.chunk.texto,
            "score": trecho.score or None,
        }
        for trecho in trechos
    ]

    if intencao.acao == "questoes":
        niveis = config.get("niveis", {})
        nivel = niveis.get((intencao.consulta or "Revisão geral").casefold(), "")
        if livre:
            resultado = gerar_questoes_livres(
                tema, intencao.quantidade, nivel=nivel, modelo=modelo, provedor=provedor,
            )
        else:
            resultado = gerar_questoes(
                [trecho.chunk for trecho in trechos], intencao.quantidade,
                nivel=nivel, modelo=modelo, provedor=provedor,
            )
        if not resultado.questoes:
            if resultado.erro:
                raise LLMConexaoError(resultado.erro)
            if livre:
                return (f"Não consegui validar as questões de {tema}. "
                        "Podemos tentar um tópico mais específico ou usar seu material de aula."), []
            raise ValueError("Não foi possível gerar questões válidas com os trechos encontrados.")
        total = len(resultado.questoes)
        titulo = "1 questão" if total == 1 else f"{total} questões"
        linhas = [f"**{titulo} sobre {tema}**\n"]
        if resultado.erro:
            linhas.append(
                f"\nA geração foi interrompida: {resultado.erro} "
                "As questões já concluídas foram mantidas."
            )
        elif resultado.descartadas:
            linhas.append(
                f"Consegui validar {total} de {intencao.quantidade}. Você já pode responder às questões abaixo.\n"
            )
        inicio = 1 + sum(len(q["questoes"]) for q in recursos.get("quizzes", []))
        quiz = atividade(resultado.questoes, intencao.consulta, "chat")
        quiz["livre"] = livre
        recursos.setdefault("quizzes", []).append(quiz)
        linhas.append(texto_das_questoes(quiz, inicio))
        return "\n".join(linhas), []

    if intencao.acao == "plano_estudo":
        return _montar_plano(contexto, intencao, modelo, provedor, recursos, config.get("foco", "")), fontes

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
            "Crie flashcards em português. Escreva cada cartão em duas linhas no formato "
            "Pergunta: ... e Resposta: ... sem markdown e sem numeração. "
            + instrucao
        )
        pedido = f"Crie até {intencao.quantidade} flashcards sobre: {tema}"
    else:
        raise ValueError("Ação não reconhecida pelo assistente.")
    if livre:
        sistema = ("Use conhecimento geral. Não invente fontes ou páginas. " + instrucao
                   + (" Use duas linhas por cartão, Pergunta: ... e Resposta: ..."
                      if intencao.acao == "flashcards" else ""))
    mensagens = [{"role": "system", "content": sistema}, *historico[-6:]]
    mensagens.append({"role": "user", "content": f"{pedido}\n\nReferência:\n{contexto}"})
    resposta = chat(mensagens, temperature=0.2, modelo=modelo, provedor=provedor)
    if intencao.acao == "flashcards":
        cartoes = re.findall(r"Pergunta\s*:\s*(.*?)\s*(?:/|\n)\s*Resposta\s*:\s*(.*?)(?=\n\s*Pergunta\s*:|\Z)",
                             resposta, re.I | re.S)
        if cartoes:
            recursos.setdefault("cartoes", []).extend([list(c) for c in cartoes])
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
    *, recursos=None, resultados=(), nome="", arquivo="Conversa geral", preferencias=None,
) -> tuple[str, str, list[dict]]:
    if recursos is None:
        recursos = {}
    livre = indice is None
    ultimo = historico[-1] if historico else {}
    pendente = ultimo.get("recursos", {}).get("aguardando_tema")
    preferencias = preferencias or {}
    minutos = preferencias.get("minutos")
    disciplinas = preferencias.get("disciplinas")
    local = dialogo(mensagem, historico, nome, not livre, resultados, preferencias)
    if not local:
        local = atividade_local(mensagem, historico, resultados, arquivo, recursos, minutos)
    direta = None
    if not local:
        pedido = atividade_direta(mensagem, pendente, not livre)
        if isinstance(pedido, str):
            local = ("orientacao", pedido)
        elif pedido:
            direta, falta_tema = pedido
            if (falta_tema and livre and disciplinas and direta.acao == "plano_estudo"
                    and not pendente and not normalizar(mensagem).rstrip(" .?!").endswith((" sobre", " de"))):
                direta.consulta = disciplinas
                falta_tema = False
            if falta_tema:
                local = ("esclarecimento", pedir_tema(direta, recursos, not livre))
    if local:
        recursos["etapas"] = [{"acao": local[0], "execucao": "local", "status": "concluída"}]
        return local[0], local[1], []
    if livre and _requer_anexo(mensagem):
        return "orientacao", "Anexe o PDF em Material de estudo ou selecione um item da biblioteca.", []
    config = carregar_configuracao()
    config.update(recursos=recursos, livre=livre)
    grupos = diagnostico(resultados)
    if grupos:
        config["niveis"] = {g["tema"].casefold(): g["nivel"] for g in grupos}
        config["foco"] = grupos[0]["tema"]
    contexto = [
        {"role": item["role"], "content": item["content"]}
        for item in historico[-6:]
        if item.get("role") in ("user", "assistant") and not item.get("erro")
    ]
    anterior = historico[-1]["content"] if historico else ""
    aceita = normalizar(mensagem).strip(" .!") in {"sim", "quero", "pode ser", "bora", "vamos"}
    if direta:
        etapas = [direta]
    elif aceita and anterior.endswith("um plano de estudo com esse tempo por dia?"):
        etapas = planejar_acoes("Monte um plano de estudo para o tema, prazo e tempo que combinamos.",
                                 contexto, modelo, provedor, config)
    elif aceita and anterior.endswith("uma visão geral do material?") and not livre:
        etapas = [Intencao(acao="visao_geral")]
    elif aceita and resultados and anterior.endswith("em um problema mais difícil?"):
        etapas = [Intencao(acao="questoes", consulta=resultados[-1]["tema"], quantidade=1)]
    elif livre and not pendente and not re.search(r"\b(planos?|cronograma|resum\w+|questao|questoes|exercicios?|"
                                 r"flash ?cards?|cartao|cartoes|simulado|quiz)\b", normalizar(mensagem)):
        etapas = [Intencao(acao="conversa", consulta=mensagem)]
    else:
        etapas = planejar_acoes(mensagem, contexto, modelo, provedor, config)
    if not etapas:
        recursos["etapas"] = [{"acao": "planejamento", "status": "aguardando esclarecimento"}]
        return ("esclarecimento",
                "Qual atividade você quer fazer primeiro? Posso explicar um conceito, resumir "
                "o conteúdo ou criar questões para praticar.", [])
    for etapa in etapas:
        if etapa.acao == "plano_estudo":
            etapa.minutos_por_dia = etapa.minutos_por_dia or minutos
            if livre and not etapa.consulta and not etapa.objetivo and disciplinas:
                etapa.consulta = disciplinas

    if livre and len(etapas) == 1:
        etapa = etapas[0]
        if (etapa.acao in {"questoes", "flashcards", "resumo", "plano_estudo"}
                and not etapa.consulta and not etapa.objetivo):
            return "esclarecimento", pedir_tema(etapa, recursos, False), []
    blocos = []
    fontes_unicas = {}
    for numero, etapa in enumerate(etapas, start=1):
        nome = config["acoes"][etapa.acao]["nome"]
        if progresso:
            progresso(numero, len(etapas), nome)
        if etapa.acao in ("pergunta", "conversa") and not etapa.consulta:
            etapa.consulta = mensagem
        registro = etapa.model_dump(exclude_none=True, exclude_defaults=True)
        registro["status"] = "pendente"
        recursos.setdefault("etapas", []).append(registro)
        try:
            if not livre and etapa.acao != "conversa" and callable(indice):
                indice = indice()
            trechos = [] if livre or etapa.acao == "conversa" else _buscar_trechos(indice, etapa)
            # O objetivo pessoal orienta o plano sem restringir a busca no PDF.
            if etapa.acao == "plano_estudo" and not etapa.objetivo and preferencias.get("objetivo"):
                etapa.objetivo = preferencias["objetivo"]
            resposta, fontes = executar_acao(
                etapa, trechos, contexto, estilo, modelo, provedor, config
            )
        except ValueError as erro:
            registro["status"] = "falhou"
            if len(etapas) == 1:
                raise
            blocos.append(f"### {numero}. {nome}\n\nNão consegui concluir esta etapa. {erro}")
            continue
        except (RuntimeError, OpenAIError) as erro:
            registro["status"] = "interrompida"
            if not blocos:
                raise
            # A resposta parcial pode ser persistida. Não grave erros brutos do provedor.
            if isinstance(erro, LLMConexaoError):
                motivo = str(erro)
            else:
                motivo = "Pedido interrompido por falha no provedor."
            blocos.append(f"### {numero}. {nome}\n\n{motivo}")
            break

        registro["status"] = "concluída"
        if len(etapas) == 1:
            return etapa.acao, resposta, fontes

        exibicao = resposta
        if etapa.acao == "flashcards" and recursos.get("cartoes"):
            exibicao = "Abra os cartões abaixo para conferir as respostas."
        blocos.append(f"### {numero}. {nome}\n\n{exibicao}")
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
