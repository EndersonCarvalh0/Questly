"""Atalhos locais do tutor. Pedidos compostos continuam no planejador."""
import re
from datetime import datetime
from uuid import uuid4

from src.schemas_agent import Intencao
from src.estudo import (corrigir, diagnostico, gabarito, normalizar, plano_adaptado,
                        quiz_da_mensagem, recomendar, respostas_do_chat, texto_plano)


# Só reconhece uma atividade isolada. Pedidos compostos seguem para o planejador.
_ATIVIDADE = re.compile(
    r"^(?:por favor,? )?(?:(?:voce )?pode |quero que voce )?(?:me )?"
    r"(?:(?:faca|faz|fazer|crie|cria|criar|gere|gera|gerar|monte|monta|montar|elabore|quero) )?"
    r"(?:(?P<n>\d{1,3}|um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez) )?"
    r"(?P<tipo>questao|questoes|perguntas?|exercicios?|flash ?cards?|cartoes|resumo|plano(?: de estudos?)?)"
    r"(?: (?P<preposicao>sobre|de|do|da|em)(?: (?P<tema>.+))?)?$"
)
_NUMEROS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5,
            "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10}
_NOVO_PEDIDO = re.compile(
    r"\b(?:faca|crie|gere|elabore|monte|quero|explique|resuma|mostre|me ajude|gabarito|"
    r"resumo|questoes|flashcards|plano de estudos?|cronograma|depois|em seguida)\b"
)
_PDF_INTEIRO = re.compile(r"(?:usar )?(?:o |esse |este )?(?:pdf|material|arquivo|documento)(?: inteiro| todo)?")


def atividade_direta(
    texto: str, pendente: dict | None, com_pdf: bool,
) -> tuple[Intencao, bool] | str | None:
    """Retorna (atividade, falta_tema), um aviso ou None para interpretação pelo agente."""
    original = " ".join(texto.split()).strip(" .,;:!?…")
    t = normalizar(original)
    pedido = _ATIVIDADE.fullmatch(t)
    if pedido:
        tipo, n = pedido["tipo"], pedido["n"]
        acao = "questoes"
        if tipo.startswith(("flash", "cart")):
            acao = "flashcards"
        elif tipo.startswith("plano"):
            acao = "plano_estudo"
        elif tipo == "resumo":
            acao = "resumo"
        # Prazos, estilos e referências ao histórico exigem interpretação do contexto.
        if pedido["tema"] and acao in ("resumo", "plano_estudo"):
            return None
        quantidade = int(n) if n and n.isdigit() else _NUMEROS.get(n)
        if quantidade is None and tipo in ("questao", "pergunta", "exercicio", "flashcard"):
            quantidade = 1
        if quantidade is not None and not 1 <= quantidade <= 10:
            return "Posso criar de 1 a 10 itens por vez. Quantos você quer e sobre qual tema?"
        dados = {"acao": acao}
        if quantidade and acao in ("questoes", "flashcards"):
            dados["quantidade"] = quantidade
        tema = ""
        if pedido["tema"]:
            # Preserve a grafia original do tema, inclusive acentos.
            tema = " ".join(original.split()[-len(pedido["tema"].split()):])
        elif com_pdf and not pedido["preposicao"]:
            return Intencao(**dados), False
    elif pendente:
        if t in {"cancelar", "cancela", "deixa pra la", "esquece", "nao", "desistir"}:
            return "Tudo bem, cancelei a atividade. O que você gostaria de fazer agora?"
        if t in {"sim", "ok", "pode ser", "nao sei", "sobre", ""}:
            return Intencao.model_validate(pendente), True
        if _NOVO_PEDIDO.search(t) or texto.rstrip().endswith("?"):
            return None
        dados = pendente
        tema = re.sub(r"^(?:sobre|o tema [ée]|o assunto [ée])\s+", "", original, flags=re.I)
    else:
        return None
    assunto = normalizar(tema)
    if _PDF_INTEIRO.fullmatch(assunto):
        if com_pdf:
            return Intencao(**dados), False
        return "Anexe o PDF em **Material de estudo** ou diga o tema que você quer estudar."
    if (_NOVO_PEDIDO.search(assunto) or assunto in {"isso", "esse tema", "esse assunto", "o que vimos"}
            or re.search(r"\b(?:dias?|minutos?|passo a passo|com gabarito)\b", assunto)):
        return None
    if assunto in {"a", "o", "os", "as", "um", "uma"} and not pendente:
        tema = ""
    return Intencao(**dados, consulta=tema), not tema


def pedir_tema(etapa, recursos, com_pdf):
    recursos["aguardando_tema"] = etapa.model_dump(exclude_defaults=True, exclude={"consulta"})
    descricoes = {
        "questoes": "as questões" if etapa.quantidade > 1 else "a questão",
        "flashcards": "os cartões" if etapa.quantidade > 1 else "o cartão",
        "resumo": "o resumo",
        "plano_estudo": "o plano de estudo",
    }
    dica = ("Você também pode escolher **Usar o PDF inteiro**." if com_pdf
            else "Pode responder só com o tema, por exemplo, **testes de software**.")
    return f"Sobre qual assunto você quer {descricoes[etapa.acao]}? {dica}"


def saudacao(nome="", hora=None):
    hora = datetime.now().hour if hora is None else hora
    inicio = "Bom dia" if 5 <= hora < 12 else "Boa tarde" if 12 <= hora < 18 else "Boa noite"
    return inicio + (f", {nome}" if nome and nome != "local" else "") + "!"


def dialogo(texto, historico, nome="", com_pdf=False, resultados=(), preferencias=None):
    t = re.sub(r"[^\w\s]", " ", normalizar(texto))
    t = " ".join(t.split())
    anterior = historico[-1].get("acao") if historico else None
    if re.fullmatch(r"(?:(?:ola+|oi+|oie+|opa|e ai|bom dia|boa tarde|boa noite|hey|hello)"
                    r"(?: questly| questia)?(?: (?:tudo (?:bem|bom|certo)|como vai|como voce esta))?"
                    r"|tudo (?:bem|bom|certo)|como vai|como voce esta)", t):
        proximo = "Como estão os estudos? Quer revisar algum assunto hoje?"
        if resultados:
            proximo = recomendar(resultados[-1])
        elif com_pdf:
            proximo = "Já tenho seu material. Quer que eu explique um conceito ou prepare um exercício?"
        elif preferencias and preferencias.get("disciplinas"):
            proximo = f"Quer estudar {preferencias['disciplinas']} hoje?"
        if preferencias and preferencias.get("minutos"):
            proximo = f"Você reservou {preferencias['minutos']} minutos por dia. " + proximo
        return "saudacao", f"{saudacao(nome)} Por aqui está tudo bem. E com você? {proximo}"
    if anterior == "saudacao" and re.fullmatch(
            r"(?:(?:eu )?(?:tambem )?(?:estou |to )?(?:muito )?bem|tudo (?:otimo|tranquilo)|otim[oa])"
            r"(?: tambem)?(?: obrigad[oa])?(?: e (?:voce|tu))?", t):
        if com_pdf:
            return "orientacao", "Que bom! Quer começar com uma visão geral do material?"
        return "orientacao", "Que bom! Qual disciplina você gostaria de estudar hoje?"
    if re.fullmatch(r"(?:tchau|ate (?:mais|amanha|logo)|valeu|obrigad[oa]|muito obrigad[oa])"
                    r"(?: (?:e )?ate (?:mais|amanha|logo))?", t):
        return "despedida", "Até a próxima! Quando voltar, podemos retomar de onde paramos."
    if re.fullmatch(r"ajuda|(?:o )?que (?:voce|tu) (?:sabe|consegue|pode) fazer|quem e voce|como funciona", t):
        return "esclarecimento", ("Sou o Questly, seu tutor de estudos. Posso explicar uma dúvida, montar "
            "um plano, gerar cartões e corrigir questões. Com um PDF, também mostro de onde veio a informação. "
            "Qual é seu objetivo agora?")
    if re.fullmatch(r"(?:eu )?(?:to|estou) (?:muito )?(?:cansad[oa]|desmotivad[oa])(?: de estudar)?"
                    r"|acho que vou reprovar|nao consigo estudar|estou sem motivacao", t):
        return "motivacao", ("Vamos diminuir a carga por enquanto. Que tal uma pausa e depois cinco minutos "
                             "para lembrar uma ideia sem consultar as anotações? Qual assunto parece mais difícil?")
    if re.fullmatch(r"tenho (?:um |o )?pdf|vou (?:mandar|enviar) (?:o |um )?pdf", t):
        return "orientacao", "Envie o arquivo em **Material de estudo**. Depois podemos começar por uma visão geral."
    if re.fullmatch(r"por onde (?:eu )?(?:comecar|comeco)|me ajuda(?: a estudar)?|"
                    r"(?:estou |to )?(?:meio )?perdid[oa]|quero estudar|"
                    r"(?:(?:estou |to )?(?:meio )?perdid[oa] (?:e )?)?(?:eu )?tenho (?:uma )?prova"
                    r"(?: (?:na |nesta )?(?:segunda|terca|quarta|quinta|sexta|sabado|domingo|amanha|hoje)"
                    r"(?: feira)?)?(?: me ajuda(?: a estudar)?)?", t):
        if resultados:
            return "orientacao", recomendar(resultados[-1])
        return "orientacao", "Vamos organizar isso juntos. Qual disciplina você precisa estudar?"
    if anterior == "orientacao" and "Qual disciplina" in historico[-1]["content"] and len(t.split()) <= 6:
        if not re.search(r"\b(crie|faca|explique|resuma|monte|gere|quero)\b", t):
            return "conversa_livre", (f"Vamos estudar {texto.strip(' .!')}. Quanto tempo você tem por dia? "
                                       "Se quiser usar as aulas como referência, pode enviar um PDF.")
    if anterior == "conversa_livre" and "Quanto tempo" in historico[-1]["content"]:
        tempo = re.fullmatch(r"(?:tenho |uns |so )?(\d{1,3}) ?(minutos?|min|h|horas?)(?: por dia)?", t)
        if tempo:
            minutos = int(tempo[1]) * (60 if tempo[2].startswith("h") else 1)
            if 5 <= minutos <= 600:
                a = max(1, minutos // 5)
                return "orientacao", (f"Para hoje, use {a} min para lembrar o que já sabe, "
                                      f"{minutos-2*a} min para praticar e {a} min para revisar seus erros. "
                                      "Quer que eu monte um plano de estudo com esse tempo por dia?")
    return None


def atividade_local(pedido, historico, resultados, arquivo, recursos, minutos=None):
    t = normalizar(pedido).strip(" .!?")
    if t in {"sim", "pode ser", "vamos", "quero", "bora"} and resultados and historico:
        if historico[-1]["content"].endswith(recomendar(resultados[-1])) and (
                resultados[-1]["acertos"] < resultados[-1]["total"]):
            t = "revisar erros"
    quizzes = next((m["recursos"]["quizzes"] for m in reversed(historico)
                    if m.get("recursos", {}).get("quizzes")), [])
    if re.fullmatch(r"(?:me (?:mostre|de|diga) |mostre |quero |qual (?:e )?)?(?:o )?"
                    r"gabarito(?: das questoes| do simulado)?(?: por favor)?", t):
        if not quizzes:
            return "gabarito", "Ainda não tenho questões com gabarito salvo nesta conversa. Peça um novo exercício."
        return "gabarito", gabarito(quiz_da_mensagem(quizzes))
    aguardando_tema = historico and historico[-1].get("recursos", {}).get("aguardando_tema")
    if quizzes and not aguardando_tema:
        quiz = quiz_da_mensagem(quizzes)
        total = len(quiz["questoes"])
        respostas = respostas_do_chat(t, total)
        if respostas is not None:
            if not respostas:
                exemplo = ", ".join(f"{n+1}{'ABCD'[n % 4]}" for n in range(total))
                return "orientacao", (f"Marque uma opção em cada questão e clique em **Corrigir respostas**. "
                                       f"Se preferir digitar, envie as letras na ordem, como **{exemplo}**.")
            anterior = next((r for r in resultados if r["id"] == quiz["id"]), None)
            if anterior:
                return "correcao", "Essa tentativa já foi registrada. Peça novas questões para praticar.\n\n" + gabarito(anterior)
            resultado = corrigir(quiz, respostas, arquivo)
            recursos["resultado"] = resultado
            return "correcao", gabarito(resultado)
    if re.fullmatch(r"(?:mostre |ver |como (?:esta|foi) )?(?:meu )?(?:desempenho|progresso|resultado)", t):
        if not resultados:
            return "orientacao", "Responda a um simulado para eu identificar o que você pode revisar."
        return "desempenho", "\n\n".join(
            f"**{g['tema']}** · {g['acertos']}/{g['total']} acertos · próxima revisão em {g['dia']:%d/%m}"
            for g in diagnostico(resultados))
    if resultados and re.fullmatch(r"(?:refaca|adapte|ajuste|reorganize|replaneje|monte|crie) "
                                   r"(?:(?:o|meu|um) )?plano(?: de estudos?)?(?: pelos meus erros| adaptado)?", t):
        ultimo = next((m["recursos"]["planos"][-1] for m in reversed(historico)
                       if m.get("recursos", {}).get("planos")), {})
        plano = plano_adaptado(resultados, ultimo.get("dias", 3), minutos or ultimo.get("minutos", 25))
        plano["id"] = uuid4().hex
        recursos["planos"] = [plano]
        return "plano_estudo", texto_plano(plano)
    if resultados and t in ("revisar erros", "revisar meus erros", "explique meus erros", "rever erros"):
        erros = [[q["enunciado"], q["alternativas"][q["correta"]] + " — " + q["justificativa"]] for q, v in zip(
            resultados[-1]["questoes"], resultados[-1]["respostas"]) if q["correta"] != v]
        if not erros:
            return "desempenho", recomendar(resultados[-1])
        recursos["cartoes"] = erros
        return "flashcards", "Tente explicar cada questão antes de revelar a justificativa."
    return None
