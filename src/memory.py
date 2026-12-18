"""Memória de conversa limitada à sessão atual do Streamlit."""


MAX_MESSAGES = 20


def adicionar_mensagem(historico: list[dict], papel: str, conteudo: str) -> list[dict]:
    atualizado = [*historico, {"role": papel, "content": conteudo}]
    return atualizado[-MAX_MESSAGES:]


def limpar_memoria() -> list[dict]:
    return []
