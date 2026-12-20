from dataclasses import dataclass, field
import random
import re
from threading import Event

from openai import OpenAIError
from pydantic import ValidationError

from src.chunking import Chunk
from src.llm import LLMConexaoError, chat, extrair_json, rejeitar_resposta, ultimo_consumo
from src.prompts import montar_contexto, prompt_v1, prompt_v2
from src.schema import Questao
from src.validate import evidencia_no_contexto, normalizar, pagina_da_evidencia

PROMPTS = {"v1": prompt_v1, "v2": prompt_v2}

PROVEDORES_GRATUITOS = ("nvidia", "openrouter", "groq", "gemini")

CHECAGEM_LLM = "Chamada ao LLM"
CHECAGEM_JSON = "Formato JSON"
CHECAGEM_ESTRUTURA = "Estrutura, alternativas e índice"
CHECAGEM_EVIDENCIA = "Evidência no contexto"
CHECAGEM_PAGINA = "Página da evidência"

_REFERENCIA_ORIGEM = re.compile(
    r"\b(?:p[aá]gina(?:s)?\s*\d*|p\.\s*\d+|"
    r"de acordo com\s+(?:o\s+)?(?:texto|material|arquivo|pdf)|"
    r"segundo\s+(?:o\s+)?(?:texto|material|arquivo|pdf)|"
    r"com base\s+no\s+(?:texto|material|arquivo|pdf))\b",
    re.IGNORECASE,
)


def _limite_de_uso(erro: Exception) -> bool:
    status = getattr(erro, "status_code", None)
    texto = str(erro).lower()
    return status == 429 or "429" in texto or "resource_exhausted" in texto


def _erro_fatal(erro: Exception) -> bool:
    status = getattr(erro, "status_code", None)
    if status in (401, 403, 404):
        return True
    texto = str(erro).lower()
    return any(
        chave in texto
        for chave in (
            "401",
            "403",
            "404",
            "unauthorized",
            "forbidden",
            "function not found for account",
            "model not found",
        )
    )


def _erro_configuracao(erro: Exception) -> bool:
    if not isinstance(erro, RuntimeError):
        return False
    texto = str(erro).lower()
    return (
        "configure" in texto
        or "não está disponível" in texto
        or "não está instalado" in texto
        or ("chave" in texto and "inválida" in texto)
    )


def _mensagem_fatal(erro: Exception, provedor: str | None) -> str:
    status = getattr(erro, "status_code", None)
    nome = provedor or "NVIDIA"
    if status == 401:
        return (
            f"Chave inválida ou ausente (401) em {nome}. "
            "Confira a chave configurada no .env."
        )
    if status == 403:
        return (
            f"Acesso negado (403) em {nome}. "
            "Confira se a chave tem permissão para o modelo escolhido."
        )
    if status == 404:
        return (
            f"Modelo não encontrado ou não liberado (404) em {nome}. "
            "Escolha outro modelo na interface."
        )
    return f"Erro fatal em {nome}: {erro}"


@dataclass
class Checagem:
    questao: int
    tentativa: int
    titulo: str
    status: str
    detalhe: str = ""


@dataclass
class Resultado:
    questoes: list[Questao] = field(default_factory=list)
    descartadas: int = 0
    usages: list[dict] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    cancelado: bool = False
    checagens: list[Checagem] = field(default_factory=list)
    erro: str | None = None


def _gerar_uma(
    contexto: str,
    versao: str,
    temperatura: float,
    evita: list[str],
    modelo: str | None = None,
    feedback: str | None = None,
    provedor: str | None = None,
    trechos: list[Chunk] | None = None,
    checagens: list[tuple[str, str, str]] | None = None,
    nivel: str = "",
) -> tuple[Questao | None, str]:
    def registrar(titulo: str, status: str, detalhe: str = "") -> None:
        if checagens is not None:
            checagens.append((titulo, status, detalhe))

    def pular(*titulos: str) -> None:
        for titulo in titulos:
            registrar(titulo, "nao_executado")

    mensagens = PROMPTS[versao](contexto, evita)
    if nivel:
        mensagens[0]["content"] += f" Ajuste a dificuldade ao nível {nivel} do estudante."
    if feedback:
        mensagens.append(
            {
                "role": "user",
                "content": (
                    "CORRIJA A RESPOSTA ANTERIOR. Ela foi rejeitada por este motivo: "
                    f"{feedback}. Gere novamente um único objeto JSON válido com "
                    "todos os campos obrigatórios: enunciado, alternativas (4), "
                    "correta (índice 0 a 3), justificativa, evidencia e pagina. "
                    "A evidencia deve ser uma sequência de palavras copiada do material, "
                    "sem reticências nem paráfrase. Responda somente com o JSON."
                ),
            }
        )
    try:
        bruto = chat(
            mensagens, temperature=temperatura, modelo=modelo, provedor=provedor
        )
    except LLMConexaoError as erro:
        registrar(CHECAGEM_LLM, "falhou", str(erro))
        pular(
            CHECAGEM_JSON,
            CHECAGEM_ESTRUTURA,
            CHECAGEM_EVIDENCIA,
            CHECAGEM_PAGINA,
        )
        raise
    except Exception as e:
        if _erro_configuracao(e):
            raise
        if provedor in PROVEDORES_GRATUITOS and _limite_de_uso(e):
            raise RuntimeError(
                "Limite do plano gratuito atingido (429). "
                "Aguarde o limite renovar ou escolha outro provedor/modelo."
            ) from e
        if _erro_fatal(e):
            raise RuntimeError(_mensagem_fatal(e, provedor)) from e
        registrar(CHECAGEM_LLM, "falhou", type(e).__name__)
        pular(
            CHECAGEM_JSON,
            CHECAGEM_ESTRUTURA,
            CHECAGEM_EVIDENCIA,
            CHECAGEM_PAGINA,
        )
        return None, f"erro na API ({type(e).__name__})"
    registrar(CHECAGEM_LLM, "ok")
    try:
        dados = extrair_json(bruto)
    except ValueError as e:
        registrar(CHECAGEM_JSON, "falhou", "JSON inválido ou ausente")
        pular(CHECAGEM_ESTRUTURA, CHECAGEM_EVIDENCIA, CHECAGEM_PAGINA)
        return None, f"JSON inválido: {e}"
    registrar(CHECAGEM_JSON, "ok")
    try:
        questao = Questao.model_validate(dados)
    except ValidationError as e:
        registrar(CHECAGEM_ESTRUTURA, "falhou", "campos ou alternativas inválidas")
        pular(CHECAGEM_EVIDENCIA, CHECAGEM_PAGINA)
        return None, f"JSON inválido: {e}"
    if any(normalizar(anterior) == normalizar(questao.enunciado) for anterior in (evita or [])):
        registrar(CHECAGEM_ESTRUTURA, "falhou", "enunciado repetido")
        pular(CHECAGEM_EVIDENCIA, CHECAGEM_PAGINA)
        return None, "enunciado repetido, avalie outro aspecto do material"
    if _REFERENCIA_ORIGEM.search(questao.enunciado):
        registrar(
            CHECAGEM_ESTRUTURA,
            "falhou",
            "enunciado menciona página ou material; fazer pergunta direta",
        )
        pular(CHECAGEM_EVIDENCIA, CHECAGEM_PAGINA)
        return None, (
            "o enunciado menciona a página ou a fonte; reescreva como uma pergunta "
            "direta, sem indicar de onde veio a informação"
        )
    registrar(CHECAGEM_ESTRUTURA, "ok")
    if not evidencia_no_contexto(questao, contexto):
        registrar(CHECAGEM_EVIDENCIA, "falhou", "trecho não encontrado no contexto")
        pular(CHECAGEM_PAGINA)
        return None, "evidência não encontrada no contexto"
    registrar(CHECAGEM_EVIDENCIA, "ok")
    if trechos:
        pagina = pagina_da_evidencia(questao.evidencia, trechos)
        if pagina is None:
            registrar(CHECAGEM_PAGINA, "falhou", "evidência não encontrada nos trechos")
            return None, "evidência não encontrada nos trechos recuperados"
        if questao.pagina != pagina:
            original = questao.pagina
            questao = questao.model_copy(update={"pagina": pagina})
            registrar(CHECAGEM_PAGINA, "corrigida", f"de {original} para {pagina}")
            return questao, f"ok (página corrigida de {original} para {pagina})"
        registrar(CHECAGEM_PAGINA, "ok")
    else:
        registrar(CHECAGEM_PAGINA, "nao_executado", "sem trechos recuperados")
    return questao, "ok"


def _reposicionar(questao: Questao, posicao: int) -> Questao:
    alternativas = questao.alternativas.copy()
    resposta = alternativas.pop(questao.correta)
    random.shuffle(alternativas)
    alternativas.insert(posicao, resposta)
    return questao.model_copy(update={"alternativas": alternativas, "correta": posicao})


def gerar_questoes_livres(tema, n, *, modelo, provedor, nivel="") -> Resultado:
    """Sem PDF, gera a base e os exercícios juntos, reaproveitando itens válidos."""
    resultado = Resultado()
    posicoes = list(range(4)) * ((n + 3) // 4)
    random.shuffle(posicoes)
    sistema = (
        "Crie exercícios em português brasileiro. Responda somente com um objeto JSON "
        'no formato {"base":"texto didático curto","questoes":[{"enunciado":"...",'
        '"alternativas":["...","...","...","..."],"correta":0,"justificativa":"...",'
        '"evidencia":"..."}]}. Escreva na base uma frase factual por conceito. '
        "Copie uma frase literal da base em cada evidencia. Varie os conceitos. "
        "Prefira situações de aplicação com uma pergunta objetiva. Varie a formulação. "
        "Não use letras ou números para rotular as alternativas. Não revele a letra na justificativa. "
        "Use quatro alternativas plausíveis e "
        "distintas, uma só correta. O índice correta começa em 0. Justifique em uma frase. "
        "Não cite arquivos ou páginas."
    )
    if nivel:
        sistema += f" Dificuldade de nível {nivel}."
    vistos = set()
    # Um candidato extra permite descartar itens inválidos sem outra chamada.
    tentativas = (n + 4) // 5 + 1
    for tentativa in range(tentativas):
        faltam = min(5, n - len(resultado.questoes))
        if not faltam:
            break
        candidatos = faltam + int(faltam > 1 or tentativa > 0)
        pedido = f"Crie {candidatos} questões sobre {tema}." if candidatos > 1 else f"Crie uma questão sobre {tema}."
        if resultado.questoes:
            pedido += "\nNão repita as perguntas já usadas:\n" + "\n".join(
                q.enunciado for q in resultado.questoes)
        if tentativa:
            pedido += "\nConfira o JSON e copie as evidências exatamente da base."
        try:
            texto = chat([{"role": "system", "content": sistema}, {"role": "user", "content": pedido}],
                         temperature=0.2, modelo=modelo, provedor=provedor)
            dados = extrair_json(texto)
        except (RuntimeError, OpenAIError) as erro:
            if not resultado.questoes:
                raise
            resultado.erro = str(erro) if isinstance(erro, LLMConexaoError) else "O provedor interrompeu a geração."
            break
        except ValueError:
            if tentativa + 1 < tentativas:
                rejeitar_resposta("JSON inválido")
            continue
        base, itens = dados.get("base"), dados.get("questoes")
        if not isinstance(base, str) or not isinstance(itens, list):
            itens = []
        antes = len(resultado.questoes)
        for item in itens:
            if not isinstance(item, dict):
                continue
            try:
                q = Questao.model_validate({**item, "pagina": 1})
            except ValidationError:
                continue
            chave = normalizar(q.enunciado)
            if (chave in vistos or _REFERENCIA_ORIGEM.search(q.enunciado)
                    or not evidencia_no_contexto(q, base)):
                continue
            vistos.add(chave)
            resultado.questoes.append(_reposicionar(q, posicoes[len(resultado.questoes)]))
            if len(resultado.questoes) == n:
                break
        if len(resultado.questoes) - antes < faltam and tentativa + 1 < tentativas:
            rejeitar_resposta("lote incompleto")
    if not resultado.erro:
        resultado.descartadas = n - len(resultado.questoes)
    return resultado


def gerar_questoes(
    trechos: list[Chunk],
    n: int,
    versao: str = "v2",
    temperatura: float = 0.2,
    tentativas: int = 3,
    modelo: str | None = None,
    progresso=None,
    provedor: str | None = None,
    cancelar: Event | None = None,
    nivel: str = "",
) -> Resultado:
    contexto = montar_contexto(trechos)
    res = Resultado()
    evita: list[str] = []
    # Distribui a posição correta de forma equilibrada no simulado. O LLM
    # costuma favorecer uma posição; embaralhamos após validar a questão para
    # evitar que esse viés apareça no gabarito apresentado ao usuário.
    posicoes_corretas = list(range(4)) * ((n + 3) // 4)
    random.shuffle(posicoes_corretas)

    for i in range(n):
        if cancelar and cancelar.is_set():
            res.cancelado = True
            break
        if progresso:
            progresso(i, n)
        questao = None
        feedback = None
        for t in range(tentativas):
            checagens_tentativa: list[tuple[str, str, str]] = []
            try:
                questao, motivo = _gerar_uma(
                    contexto,
                    versao,
                    temperatura,
                    evita,
                    modelo,
                    feedback,
                    provedor,
                    trechos,
                    checagens_tentativa,
                    nivel,
                )
            except RuntimeError as erro:
                res.erro = str(erro)
                for titulo, status, detalhe in checagens_tentativa:
                    res.checagens.append(
                        Checagem(i + 1, t + 1, titulo, status, detalhe)
                    )
                res.logs.append(f"Q{i+1} tentativa {t+1}: {erro}")
                break
            for titulo, status, detalhe in checagens_tentativa:
                res.checagens.append(
                    Checagem(i + 1, t + 1, titulo, status, detalhe)
                )
            if consumo := ultimo_consumo():
                res.usages.append(consumo)
            res.logs.append(f"Q{i+1} tentativa {t+1}: {motivo}")
            if questao:
                break
            if cancelar and cancelar.is_set():
                break
            if t + 1 < tentativas:
                rejeitar_resposta("questão inválida")
            feedback = motivo
        if questao:
            questao = _reposicionar(questao, posicoes_corretas[i])
            res.questoes.append(questao)
            evita.append(questao.enunciado)
        elif not res.erro:
            res.descartadas += 1
        if cancelar and cancelar.is_set():
            res.cancelado = True
            break
        if res.erro:
            break

    return res
