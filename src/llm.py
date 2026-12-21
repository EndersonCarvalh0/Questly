import json
import os
import re
import time
import urllib.request
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, OpenAI

from src.providers import obter_provedor

load_dotenv()

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
OLLAMA_URL = "http://localhost:11434/v1"
OLLAMA_MODEL = "qwen2.5:3b"
_OLLAMA_STATUS = {"ts": 0.0, "ok": False}
_OLLAMA_TTL = 15.0

_EXCLUIR = (
    "embed", "vision", "deplot", "neva", "vila", "nvclip", "kosmos",
    "fuyu", "guard", "safety", "content-safety", "topic-control",
    "reward", "code", "video-detector", "parse", "diffusion",
    "recurrentgemma", "starcoder", "riva-translate",
)


class LLMConexaoError(RuntimeError):
    """Falha transitória de conexão ou de disponibilidade do modelo."""


@lru_cache(maxsize=16)
def _cliente_openai(
    base_url: str, api_key: str | None, max_retries: int, timeout: int
) -> OpenAI:
    """Reuse HTTP clients so consecutive calls share keep-alive connections."""
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        max_retries=max_retries,
        timeout=timeout,
    )


def _provedor_efetivo(provedor: str | None = None) -> str | None:
    if provedor:
        return provedor.strip().lower()
    env = os.getenv("LLM_PROVIDER", "").strip().lower()
    return env or None


def ollama_disponivel(timeout: float = 0.5) -> bool:
    """Checagem curta e cacheada do servidor local do Ollama."""
    agora = time.monotonic()
    if agora - _OLLAMA_STATUS["ts"] < _OLLAMA_TTL:
        return bool(_OLLAMA_STATUS["ok"])

    base = os.getenv("OLLAMA_BASE_URL", OLLAMA_URL).rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            ok = 200 <= getattr(resp, "status", 0) < 300
    except Exception:
        ok = False

    _OLLAMA_STATUS["ts"] = agora
    _OLLAMA_STATUS["ok"] = ok
    return ok


def usa_ollama_local(provedor: str | None = None) -> bool:
    """Sem chave NVIDIA, usa Ollama local automaticamente."""
    prov = _provedor_efetivo(provedor)
    if prov and prov != "nvidia":
        return prov == "ollama"
    chave = os.getenv("LLM_API_KEY", "").strip()
    return not chave or chave.startswith("nvapi-...")


def _client_legado(provedor: str | None = None) -> OpenAI:
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY")
    if usa_ollama_local(provedor):
        if not ollama_disponivel():
            raise RuntimeError(
                "LLM_API_KEY não configurada e o Ollama não está disponível. "
                "Configure a chave da NVIDIA no .env ou escolha outro provedor."
            )
        return _cliente_openai(
            os.getenv("OLLAMA_BASE_URL", OLLAMA_URL), "ollama", 2, 300
        )
    if not base_url:
        raise RuntimeError(
            "Configure LLM_BASE_URL no arquivo .env."
        )
    return _cliente_openai(base_url, api_key, 0, 45)


def _client_do_provedor(provedor: str) -> OpenAI:
    p = obter_provedor(provedor)
    if p.id == "nvidia":
        return _client_legado(p.id)
    if p.id == "ollama":
        if not ollama_disponivel():
            raise RuntimeError(
                "O Ollama não está instalado/executando em http://localhost:11434. "
                "Instale o Ollama ou escolha outro provedor."
            )
        return _cliente_openai(
            os.getenv("OLLAMA_BASE_URL", p.base_url), "ollama", 2, 300
        )
    chave = os.getenv(p.env_key, "").strip()
    if not chave or chave.endswith("..."):
        raise RuntimeError(
            f"Configure {p.env_key} no arquivo .env para usar {p.nome}."
        )
    return _cliente_openai(p.base_url, chave, 3, 120)


def get_client(provedor: str | None = None) -> OpenAI:
    prov = _provedor_efetivo(provedor)
    if prov is None or prov == "nvidia":
        return _client_legado(prov)
    return _client_do_provedor(prov)


def get_modelo(provedor: str | None = None) -> str:
    prov = _provedor_efetivo(provedor)
    if prov is None or prov == "nvidia":
        if usa_ollama_local(prov) and ollama_disponivel():
            return os.getenv("OLLAMA_MODEL", OLLAMA_MODEL)
        return os.getenv("LLM_MODEL", "").strip() or obter_provedor("nvidia").modelos[0].id
    p = obter_provedor(prov)
    override = os.getenv(p.env_modelo, "").strip()
    if override:
        return override
    if p.id == "ollama":
        return os.getenv("OLLAMA_MODEL", p.modelos[0].id)
    return p.modelos[0].id


def listar_modelos_texto(provedor: str | None = None) -> list[str]:
    """Modelos do catálogo, sem os que claramente não são de chat/texto."""
    prov = _provedor_efetivo(provedor)
    if prov is None or prov == "nvidia":
        ids = sorted(m.id for m in get_client(prov).models.list())
        return [i for i in ids if not any(e in i for e in _EXCLUIR)]
    p = obter_provedor(prov)
    try:
        cliente = get_client(p.id)
        if p.id == "opencode_go":
            chave = os.getenv(p.env_key, "").strip()
            cliente = _cliente_openai(
                "https://opencode.ai/inference/go/v1", chave, 0, 30
            )
        ids = sorted(m.id for m in cliente.models.list())
    except Exception:
        return [m.id for m in p.modelos]
    if p.id == "opencode_go":
        return ids
    if p.somente_gratis:
        return [i for i in ids if i.endswith(":free")]
    return [i for i in ids if not any(e in i for e in _EXCLUIR)]


def _parametros_extras(modelo: str, provedor: str | None = None) -> dict:
    prov = _provedor_efetivo(provedor)
    extras: dict = {}
    if prov is None or prov == "nvidia":
        thinking = os.getenv("LLM_THINKING", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }
        if usa_ollama_local(prov):
            return extras
        if modelo.startswith(("qwen/qwen4-", "nvidia/nemotron-3.5-lightning", "nvidia/nemotron-3-ultra")):
            extras["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
        extras["max_tokens"] = int(os.getenv("LLM_MAX_TOKENS", "4096"))
        return extras
    if prov == "openrouter":
        if "reasoning" in modelo.lower() or "ultra" in modelo.lower():
            esforco = os.getenv("OPENROUTER_REASONING_EFFORT", "low").strip().lower()
            if esforco and esforco != "none":
                extras["extra_body"] = {"reasoning": {"effort": esforco}}
        extras["max_tokens"] = int(
            os.getenv("OPENROUTER_MAX_TOKENS", os.getenv("LLM_MAX_TOKENS", "8192"))
        )
    return extras


_execucao = ContextVar("execucao", default=None)
_consumo = ContextVar("consumo", default=None)
_sessao_opencode = ContextVar("sessao_opencode", default=None)


@contextmanager
def sessao_opencode(session_id: str):
    """Mantém o mesmo identificador nas chamadas OpenCode Go de um turno."""
    token = _sessao_opencode.set(session_id)
    try:
        yield
    finally:
        _sessao_opencode.reset(token)


def ultimo_consumo():
    """O chat e os simulados podem chamar o modelo ao mesmo tempo."""
    return dict(_consumo.get() or {})


@contextmanager
def monitorar(registro, reserva=None):
    token = _execucao.set((registro, reserva))
    try:
        yield
    finally:
        _execucao.reset(token)


def _reserva_permitida(provedor, modelo, reserva):
    if not reserva or reserva == modelo:
        return False
    if provedor == "nvidia" and not usa_ollama_local(provedor):
        return reserva in {m.id for m in obter_provedor(provedor).modelos}
    return provedor == "openrouter" and reserva.endswith(":free")


def rejeitar_resposta(motivo: str):
    """Registra a rejeição e troca o modelo na próxima tentativa já prevista."""
    contexto = _execucao.get()
    if not contexto:
        return
    registro, reserva = contexto
    if not registro.get("chamadas"):
        return
    ultima = registro["chamadas"][-1]
    if ultima["status"] != "ok":
        return
    ultima["status"] = motivo
    if _reserva_permitida(ultima["provedor"], ultima["modelo"], reserva):
        registro["alternativo"] = reserva


def chat(mensagens, temperature=0.2, modelo=None, provedor=None):
    contexto = _execucao.get()
    if not contexto:
        return _chamar(mensagens, temperature, modelo, provedor)
    registro, reserva = contexto
    principal = modelo or get_modelo(provedor)
    opcoes = [registro.get("alternativo", principal)]
    prov = _provedor_efetivo(provedor) or "nvidia"
    if _reserva_permitida(prov, opcoes[0], reserva):
        opcoes.append(reserva)
    for i, escolhido in enumerate(opcoes):
        inicio = time.perf_counter()
        chamada = {"modelo": escolhido, "provedor": prov, "status": "falhou"}
        registro.setdefault("chamadas", []).append(chamada)
        try:
            texto = _chamar(mensagens, temperature, escolhido, provedor)
            chamada["status"] = "ok"
            return texto
        except LLMConexaoError:
            if i + 1 == len(opcoes):
                if i:
                    raise LLMConexaoError(
                        f"Os modelos {principal} e {escolhido} falharam no mesmo pedido. "
                        "Teste os modelos nas preferências ou tente novamente em instantes."
                    ) from None
                raise
            registro["alternativo"] = opcoes[i + 1]
        finally:
            chamada["segundos"] = round(time.perf_counter() - inicio, 2)


def _chamar(
    mensagens: list[dict],
    temperature: float = 0.2,
    modelo: str | None = None,
    provedor: str | None = None,
) -> str:
    _consumo.set(None)
    client = get_client(provedor)
    modelo_uso = modelo or get_modelo(provedor)
    try:
        if _execucao.get() and _execucao.get()[1] and hasattr(client, "with_options"):
            registro, _ = _execucao.get()
            # O Qwen pode precisar de mais de 20 s para um lote de questões.
            espera = 35 if modelo_uso.startswith("qwen/qwen4-") else 20
            client = client.with_options(max_retries=0, timeout=40 if "alternativo" in registro else espera)
        parametros = _parametros_extras(modelo_uso, provedor)
        if _provedor_efetivo(provedor) == "opencode_go":
            sessao = _sessao_opencode.get()
            if not sessao:
                raise RuntimeError(
                    "OpenCode Go precisa de um identificador estável por conversa. "
                    "Reinicie a conversa e tente novamente."
                )
            parametros["extra_headers"] = {
                "x-opencode-session": sessao,
                "User-Agent": "QuestIA/1.0",
            }
        resp = client.chat.completions.create(
            model=modelo_uso,
            messages=mensagens,
            temperature=temperature,
            **parametros,
        )
    except BadRequestError as e:
        # O NIM também usa HTTP 400 quando a função está sem instâncias.
        # Outros erros de requisição devem manter o tratamento original.
        detalhe = e.body.get("detail") if isinstance(e.body, dict) else None
        if provedor == "gemini" and "api_key_invalid" in str(e).lower():
            raise RuntimeError("O Gemini recusou a chave. Confira GEMINI_API_KEY no .env.") from e
        if "degraded function cannot be invoked" not in str(detalhe or e).lower():
            raise
        nome = obter_provedor(_provedor_efetivo(provedor) or "nvidia").nome
        raise LLMConexaoError(
            f"O modelo {modelo_uso} está indisponível no {nome} (DEGRADED). "
            "Escolha outro modelo em Preferências do assistente e tente novamente "
            "ou aguarde a recuperação do serviço."
        ) from e
    except APIStatusError as e:
        if e.status_code in (404, 410) and _execucao.get() and _execucao.get()[1]:
            raise LLMConexaoError(
                f"Modelo {modelo_uso} não encontrado ou sem acesso ({e.status_code})."
            ) from e
        if e.status_code in (500, 502, 503, 504):
            raise LLMConexaoError(
                f"O serviço do modelo {modelo_uso} está indisponível ({e.status_code}). "
                "Aguarde um pouco ou escolha outro modelo."
            ) from e
        raise
    except APITimeoutError as e:
        nome = obter_provedor(provedor or "nvidia").nome
        raise LLMConexaoError(
            f"A chamada ao {nome} usando o modelo {modelo_uso} excedeu o tempo "
            "limite de resposta. O provedor não concluiu a geração; tente novamente "
            "mais tarde ou escolha outro provedor."
        ) from e
    except APIConnectionError as e:
        if usa_ollama_local(provedor):
            if ollama_disponivel():
                raise LLMConexaoError(
                    "Não consegui conectar ao Ollama em http://localhost:11434. "
                    "Verifique se o servidor está em execução e se o modelo foi baixado."
                ) from e
            raise LLMConexaoError(
                "LLM_API_KEY não configurada e o Ollama não está disponível. "
                "Configure a chave da NVIDIA no .env ou escolha outro provedor."
            ) from e
        nome = obter_provedor(provedor or "nvidia").nome
        raise LLMConexaoError(
            f"Não consegui conectar ao {nome} usando o modelo {modelo_uso}. "
            "Confira sua internet e tente novamente; "
            "se o problema continuar, o provedor pode estar instável."
        ) from e
    usage = getattr(resp, "usage", None)
    if usage:
        _consumo.set({
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        })
    contexto = _execucao.get()
    if contexto and usage:
        contexto[0]["chamadas"][-1]["tokens"] = usage.total_tokens or 0
    escolha = resp.choices[0] if resp.choices else None
    conteudo = (escolha.message.content or "") if escolha and escolha.message else ""
    if not conteudo.strip() or escolha.finish_reason == "length":
        raise LLMConexaoError(
            f"O modelo {modelo_uso} retornou uma resposta vazia ou incompleta. "
            "Tente outro modelo ou reduza o tamanho do pedido."
        )
    return conteudo


def extrair_json(texto: str) -> dict:
    m = _FENCE.search(texto)
    if m:
        texto = m.group(1)
    inicio, fim = texto.find("{"), texto.rfind("}")
    if inicio == -1 or fim == -1 or fim < inicio:
        raise ValueError("nenhum objeto JSON encontrado na resposta")
    return json.loads(texto[inicio : fim + 1])


def testar_modelo(provedor: str, modelo: str) -> tuple[bool, str]:
    """Testa a execução do modelo isoladamente com uma solicitação sintética."""
    inicio = time.monotonic()
    try:
        cliente = get_client(provedor).with_options(max_retries=0, timeout=15)
        parametros = _parametros_extras(modelo, provedor)
        parametros["max_tokens"] = 256
        if provedor == "opencode_go":
            parametros["extra_headers"] = {
                "x-opencode-session": "ses_questia_model_check",
                "User-Agent": "QuestIA/1.0",
            }
        resposta = cliente.chat.completions.create(
            model=modelo, temperature=0, **parametros,
            messages=[{"role": "user", "content": 'Retorne apenas o JSON {"acao":"resumo"}'}],
        )
        if resposta.choices and extrair_json(resposta.choices[0].message.content or "") == {"acao": "resumo"}:
            return True, f"JSON válido em {time.monotonic() - inicio:.1f} s"
        return False, "Resposta fora do formato esperado."
    except APIStatusError as erro:
        if "degraded" in str(erro).lower():
            return False, "Indisponível no provedor (DEGRADED)."
        if erro.status_code == 401 or "api_key_invalid" in str(erro).lower():
            return False, f"Chave recusada. Confira {obter_provedor(provedor).env_key} no .env."
        return False, f"Pedido recusado (HTTP {erro.status_code})."
    except APIConnectionError:
        return False, "Sem conexão ou tempo de resposta excedido."
    except ValueError:
        return False, "O modelo não retornou JSON válido."
    except RuntimeError as erro:
        return False, str(erro)
