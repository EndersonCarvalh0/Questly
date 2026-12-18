"""Roteamento controlado das ações do assistente de estudos."""

import json
import unicodedata
from pathlib import Path

from pydantic import ValidationError

from src.geracao import gerar_questoes
from src.llm import chat, extrair_json
from src.prompts import montar_contexto
from src.retrieval import Trecho
from src.schemas_agent import Intencao, PlanoEstudo

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "estilos_explicacao.json"
ACOES = (
    "pergunta",
    "visao_geral",
    "questoes",
    "resumo",
    "flashcards",
    "plano_estudo",
)


def carregar_configuracao() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as arquivo:
        config = json.load(arquivo)
    if not isinstance(config.get("estilos"), dict) or not isinstance(config.get("acoes"), dict):
        raise ValueError("A configuração de estilos e ações está incompleta.")
    return config


def _json_da_resposta(texto: str) -> dict:
    try:
        return extrair_json(texto)
    except (ValueError, json.JSONDecodeError):
        # Alguns modelos incluem texto ao redor do JSON; tenta recuperar o objeto.
        inicio, fim = texto.find("{"), texto.rfind("}")
        if inicio < 0 or fim < inicio:
            raise ValueError("O modelo não retornou um objeto JSON válido.")
        return json.loads(texto[inicio : fim + 1])


def _pedido_de_visao_geral(mensagem: str) -> bool:
    texto = unicodedata.normalize("NFKD", mensagem.lower())
    texto = "".join(caractere for caractere in texto if not unicodedata.combining(caractere))
    expressoes = (
        "do que se trata",
        "sobre o que e",
        "do que fala",
        "visao geral",
        "conteudo do arquivo",
        "conteudo desse arquivo",
        "conteudo deste arquivo",
        "conteudo do pdf",
        "conteudo desse pdf",
        "conteudo deste pdf",
        "resumo do arquivo",
        "resuma o arquivo",
        "explique esse arquivo",
        "explique o arquivo",
        "explique esse pdf",
        "explique o pdf",
    )
    return any(expressao in texto for expressao in expressoes)


def identificar_intencao(mensagem: str, historico: list[dict], modelo: str, provedor: str) -> Intencao:
    config = carregar_configuracao()
    acoes_disponiveis = "\n".join(
        f"- {nome}: {descricao}"
        for nome, descricao in config["acoes"].items()
        if nome in ACOES
    )
    ultimas = historico[-6:]
    contexto_historico = "\n".join(
        f"{item['role']}: {item['content']}" for item in ultimas
        if item.get("role") in ("user", "assistant")
    )
    prompt = [
        {
            "role": "system",
            "content": (
                "Para pedidos amplos como 'do que se trata este arquivo/PDF?', escolha visao_geral. "
                "Classifique o pedido para um assistente de estudos usando somente uma "
                "das ações pré-programadas abaixo:\n"
                f"{acoes_disponiveis}\n"
                "Extraia consulta, quantidade (1-10), dias, minutos_por_dia, objetivo e estilo "
                "(simples, passo_a_passo, analogia, ou null). Use o histórico para resolver "
                "referências como 'isso' ou 'o tema anterior'. Retorne somente JSON válido."
            ),
        },
        {
            "role": "user",
            "content": (
                f"HISTÓRICO RECENTE:\n{contexto_historico or '(vazio)'}\n\n"
                f"PEDIDO ATUAL:\n{mensagem}\n\n"
                '{"acao":"pergunta","consulta":"tema","quantidade":5,"dias":7,'
                '"minutos_por_dia":30,"objetivo":"...","estilo":"simples"}'
            ),
        },
    ]
    dados = _json_da_resposta(chat(prompt, temperature=0, modelo=modelo, provedor=provedor))
    try:
        return Intencao.model_validate(dados)
    except ValidationError as erro:
        raise ValueError(f"Não consegui interpretar o pedido: {erro}") from erro


def _montar_plano(contexto: str, intencao: Intencao, modelo: str, provedor: str) -> str:
    prompt = [
        {
            "role": "system",
            "content": (
                "Monte um plano de estudo realista apenas com os temas do material. "
                "Retorne somente JSON com objetivo e etapas. Cada etapa deve ter dia, tema, "
                "duracao_minutos e atividade. Não invente conteúdo fora dos trechos."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Objetivo: {intencao.objetivo or intencao.consulta}\n"
                f"Prazo em dias: {intencao.dias or 7}\n"
                f"Disponibilidade diária em minutos: {intencao.minutos_por_dia or 30}\n"
                f"Material de referência:\n{contexto}"
            ),
        },
    ]
    dados = _json_da_resposta(chat(prompt, temperature=0.2, modelo=modelo, provedor=provedor))
    try:
        plano = PlanoEstudo.model_validate(dados)
    except ValidationError as erro:
        raise ValueError(f"O plano gerado não passou pela validação: {erro}") from erro
    linhas = [f"### Plano de estudo: {plano.objetivo}"]
    for etapa in plano.etapas:
        linhas.append(
            f"- **Dia {etapa.dia} — {etapa.tema} ({etapa.duracao_minutos} min):** "
            f"{etapa.atividade}"
        )
    return "\n".join(linhas)


def executar_acao(
    intencao: Intencao,
    trechos: list,
    historico: list[dict],
    estilo: str,
    modelo: str,
    provedor: str,
) -> tuple[str, list[dict]]:
    if not trechos:
        raise ValueError("Não encontrei trechos relevantes no PDF para este pedido.")
    contexto = montar_contexto([trecho.chunk for trecho in trechos])
    fontes = [
        {
            "pagina": trecho.chunk.faixa_paginas,
            "texto": trecho.chunk.texto,
            "score": trecho.score if intencao.acao != "visao_geral" else None,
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
            raise ValueError("Não foi possível gerar questões válidas com os trechos encontrados.")
        linhas = [f"Gerei {len(resultado.questoes)} questão(ões):"]
        for indice, questao in enumerate(resultado.questoes, start=1):
            linhas.extend(
                [
                    f"\n**{indice}. {questao.enunciado}**",
                    *[f"{'✅' if pos == questao.correta else '▫️'} {opcao}" for pos, opcao in enumerate(questao.alternativas)],
                    f"Resposta: **{questao.letra_correta}** — {questao.justificativa}",
                    f"Fonte: p. {questao.pagina} — “{questao.evidencia}”",
                ]
            )
        return "\n".join(linhas), fontes

    if intencao.acao == "plano_estudo":
        return _montar_plano(contexto, intencao, modelo, provedor), fontes

    config = carregar_configuracao()
    estilo_uso = intencao.estilo or estilo
    instrucao = config["estilos"].get(estilo_uso, config["estilos"]["simples"])["instrucao"]
    historico_recente = [
        {"role": item["role"], "content": item["content"]}
        for item in historico[-6:]
        if item.get("role") in ("user", "assistant")
    ]
    if intencao.acao == "visao_geral":
        sistema = (
            "Voce e um assistente de estudos. Responda em portugues e apresente uma visao fiel do documento inteiro usando todos os trechos, que vieram de diferentes partes do PDF. Explique o assunto e objetivo aparente, os principais conceitos e exemplos, e como se relacionam. Escreva de 2 a 4 paragrafos conectados ou uma lista curta com explicacoes completas. Evite fragmentos repetitivos. Nao deduza informacoes ausentes do material. Cite as paginas nas afirmacoes principais no formato [p. N]. "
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
        pedido = f"Faça um resumo sobre: {intencao.consulta}"
    else:
        sistema = (
            "Crie flashcards em português somente com base nos trechos. Formate cada cartão "
            "como Pergunta: ... / Resposta: ... e inclua referência à página quando disponível."
        )
        pedido = f"Crie até {intencao.quantidade} flashcards sobre: {intencao.consulta}"
    mensagens = [{"role": "system", "content": sistema}, *historico_recente]
    mensagens.append({"role": "user", "content": f"{pedido}\n\nTRECHOS DO PDF:\n{contexto}"})
    resposta = chat(mensagens, temperature=0.2, modelo=modelo, provedor=provedor)
    return resposta, fontes


def processar_mensagem(
    mensagem: str,
    historico: list[dict],
    indice,
    estilo: str,
    modelo: str,
    provedor: str,
) -> tuple[str, str, list[dict]]:
    if _pedido_de_visao_geral(mensagem):
        intencao = Intencao(acao="visao_geral", consulta=mensagem)
    else:
        intencao = identificar_intencao(mensagem, historico, modelo, provedor)
    if intencao.acao == "visao_geral":
        chunks = indice.chunks
        limite = min(10, len(chunks))
        if limite == 1:
            indices = [0]
        else:
            indices = sorted(
                {round(i * (len(chunks) - 1) / (limite - 1)) for i in range(limite)}
            )
        trechos = [Trecho(chunk=chunks[i], score=0.0) for i in indices]
    elif intencao.acao == "plano_estudo":
        consulta = intencao.consulta or intencao.objetivo or mensagem
        trechos = indice.buscar(consulta, top_k=min(7, len(indice.chunks)))
    else:
        consulta = intencao.consulta or mensagem
        top_k = 7 if intencao.acao in ("pergunta", "resumo") else 5
        trechos = indice.buscar(consulta, top_k=min(top_k, len(indice.chunks)))
    resposta, fontes = executar_acao(
        intencao, trechos, historico, estilo, modelo, provedor
    )
    return intencao.acao, resposta, fontes
