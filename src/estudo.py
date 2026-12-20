"""Correção independente do modelo, revisão espaçada e planejamento."""
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timedelta
from uuid import uuid4


def normalizar(texto):
    texto = unicodedata.normalize("NFKD", texto.casefold())
    return " ".join("".join(c for c in texto if not unicodedata.combining(c)).split())


def atividade(questoes, tema, origem):
    return dict(id=uuid4().hex, origem=origem, tema=tema.strip() or "Revisão geral",
                questoes=[q.model_dump() for q in questoes])


def quiz_da_mensagem(quizzes):
    """A numeração e a tentativa são únicas mesmo em um pedido com vários blocos."""
    if len(quizzes) == 1:
        return quizzes[0]
    return {
        **quizzes[0], "tema": "Revisão mista",
        "questoes": [q for bloco in quizzes for q in bloco["questoes"]],
    }


def texto_das_questoes(quiz, inicio=1):
    """Mantém as perguntas no contexto da conversa, sem revelar o gabarito."""
    linhas = []
    for numero, q in enumerate(quiz["questoes"], inicio):
        linhas.append(f"**{numero}. {q['enunciado']}**")
        linhas.extend(f"{letra}) {opcao}" for letra, opcao in zip("ABCD", q["alternativas"]))
        linhas.append("")
    return "\n".join(linhas).rstrip()


def respostas_do_chat(texto, total):
    """Aceita A B C ou 1B, 2A. A numeração pode vir fora de ordem."""
    t = normalizar(texto).strip(" .!")
    t = re.sub(r"^(?:minhas? respostas?|respostas?|corrigir|corrija)\s*:?\s*", "", t)
    # Uma sequência numerada com letra inválida ainda é uma tentativa de resposta.
    if re.fullmatch(r"(?:\d+\s*[-.():=]*\s*[a-z][ ,;./()]*)+", t) and re.search("[e-z]", t):
        return []
    if not t or not re.fullmatch(r"[\dabcd\s,;./:()=-]+", t):
        return None
    if re.search(r"[a-d]{2}", t) or not re.search(r"[a-d]", t):
        return None
    if re.search(r"\d", t):
        padrao = r"(\d+)\s*[-.():=]*\s*([a-d])"
        pares = re.findall(padrao, t)
        if re.sub(padrao, "", t).strip(" ,;./()"):
            return []
        if any(len(k) > 3 for k, _ in pares):
            return []
        mapa = {int(k): v for k, v in pares}
        if len(mapa) != len(pares) or set(mapa) != set(range(1, total + 1)):
            return []
        letras = [mapa[i] for i in range(1, total + 1)]
    else:
        letras = re.findall("[a-d]", t)
    return ["abcd".index(v) for v in letras] if len(letras) == total else []


def corrigir(quiz, respostas, arquivo):
    if len(respostas) != len(quiz["questoes"]):
        raise ValueError("Envie uma resposta para cada questão.")
    acertos = sum(q["correta"] == v for q, v in zip(quiz["questoes"], respostas))
    return {**quiz, "arquivo": arquivo, "respostas": respostas, "acertos": acertos,
            "total": len(respostas), "data": datetime.now().isoformat(timespec="microseconds")}


def gabarito(quiz):
    linhas = []
    if "acertos" in quiz:
        linhas.append(f"**Resultado · {quiz['acertos']} de {quiz['total']} acertos**")
    for i, q in enumerate(quiz["questoes"]):
        prefixo = ""
        if "respostas" in quiz:
            marcada = quiz["respostas"][i]
            prefixo = "✓ " if marcada == q["correta"] else "✗ "
            if marcada != q["correta"]:
                linhas.append(f"Você marcou {'ABCD'[marcada]}." if marcada is not None else "Em branco.")
        letra = "ABCD"[q["correta"]]
        fonte = "Conhecimento geral" if quiz.get("livre") else f"Pág. {q['pagina']}"
        linhas.append(f"{prefixo}**{i+1}. {letra}) {q['alternativas'][q['correta']]}**  \n"
                      f"{q['justificativa']}  \n*{fonte}* · “{q['evidencia']}”")
    if "acertos" in quiz:
        linhas.append(recomendar(quiz))
    return "\n\n".join(linhas)


def recomendar(r):
    taxa = r["acertos"] / r["total"]
    if taxa == 1:
        return "Você acertou todas. Que tal aplicar o conceito em um problema mais difícil?"
    if r.get("livre"):
        return "Quer rever as respostas que você errou com cartões de revisão?"
    paginas = sorted({q["pagina"] for q, v in zip(r["questoes"], r["respostas"]) if q["correta"] != v})
    paginas_txt = ", ".join(map(str, paginas))
    return f"Revisite as páginas {paginas_txt}. Quer rever os erros com cartões de revisão?"


def diagnostico(resultados):
    if not resultados:
        return None
    grupos = defaultdict(list)
    for r in sorted(resultados, key=lambda r: r["data"]):
        grupos[r.get("escopo", r.get("arquivo", "")), normalizar(r["tema"])].append(r)
    linhas = []
    for grupo in grupos.values():
        n = sum(r["total"] for r in grupo)
        a = sum(r["acertos"] for r in grupo)
        ultimo = grupo[-1]
        taxa = ultimo["acertos"] / ultimo["total"]
        sequencia = 0
        for r in reversed(grupo):
            if r["acertos"] / r["total"] < .8:
                break
            sequencia += 1
        intervalo = (1, 3, 7, 14, 30)[min(sequencia, 4)]
        dia = date.fromisoformat(ultimo["data"][:10]) + timedelta(days=intervalo)
        linhas.append({"tema": ultimo["tema"], "taxa": a/n, "total": n, "acertos": a, "dia": dia,
                       "nivel": "básico" if taxa < .5 else "intermediário" if taxa < .8 else "avançado",
                       "ultimo": ultimo})
    return sorted(linhas, key=lambda l: (l["dia"] > date.today(), l["taxa"], l["dia"]))


def plano_adaptado(resultados, dias=3, minutos=25):
    grupos = diagnostico(resultados)
    if not grupos:
        return None
    etapas = []
    for i in range(dias):
        grupo = grupos[i % len(grupos)]
        ultimo = grupo["ultimo"]
        foco = next((q["enunciado"] for q, v in zip(ultimo["questoes"], ultimo["respostas"])
                     if q["correta"] != v), ultimo["questoes"][0]["enunciado"])
        tarefa = ("Revise a justificativa e explique com suas palavras", "Resolva um caso semelhante",
                  "Teste sua memória sem olhar a resposta")[i % 3]
        etapas.append(dict(dia=i+1, duracao_minutos=minutos, tema=grupo["tema"],
                           atividade=f"{tarefa} — {foco}"))
    return {"objetivo": "Revisão pelo desempenho", "etapas": etapas, "minutos": minutos,
            "dias": dias, "inicio": date.today().isoformat(), "feitas": []}


def texto_plano(plano):
    return "\n\n".join([f"**{plano['objetivo']}**", *[
        f"Dia {e['dia']} · {e['tema']} ({e['duracao_minutos']} min) — {e['atividade']}"
        for e in plano["etapas"]]])


def _linhas_pdf(linha, fonte, tamanho, largura):
    """Prefere espaços, mas também quebra palavras que excedem a margem."""
    linha = " ".join(linha.split())
    if not linha:
        yield ""
        return
    medidas = fonte.char_lengths(linha, fontsize=tamanho)
    inicio = 0
    while inicio < len(linha):
        fim = inicio
        usado = 0
        while fim < len(linha) and usado + medidas[fim] <= largura:
            usado += medidas[fim]
            fim += 1
        if fim < len(linha):
            espaco = linha.rfind(" ", inicio, fim + 1)
            if espaco > inicio:
                fim = espaco
        fim = max(inicio + 1, fim)
        yield linha[inicio:fim]
        inicio = fim
        if inicio < len(linha) and linha[inicio] == " ":
            inicio += 1


def pdf_texto(titulo, texto):
    import pymupdf

    fonte = pymupdf.Font("helv")
    margem, tamanho = 42, 11
    substituicoes = str.maketrans("—–✓✗“”‘’", "--+-\"\"''")
    with pymupdf.open() as doc:
        pagina = doc.new_page()
        y = 55
        for linha in (titulo + "\n\n" + texto.replace("**", "")).translate(substituicoes).splitlines():
            for trecho in _linhas_pdf(linha, fonte, tamanho, pagina.rect.width - 2 * margem):
                if y > pagina.rect.height - margem:
                    pagina = doc.new_page()
                    y = 55
                pagina.insert_text((margem, y), trecho, fontsize=tamanho, fontname="helv")
                y += 16
        return doc.tobytes(deflate=True)
