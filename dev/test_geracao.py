import json
import sys
from unittest.mock import patch

import httpx
from openai import BadRequestError

sys.path.insert(0, ".")

from src import geracao
from src.chunking import Chunk

CHUNK = Chunk(
    "A clorofila fica nos cloroplastos e absorve a luz solar.",
    [1],
    12,
)
CONTEXTO = CHUNK.texto
QUESTAO = {
    "enunciado": "Onde fica a clorofila que absorve a luz solar?",
    "alternativas": ["Mitocôndria", "Cloroplasto", "Ribossomo", "Lisossomo"],
    "correta": 1,
    "justificativa": "A clorofila está nos cloroplastos, onde ocorre a fotossíntese.",
    "evidencia": "A clorofila fica nos cloroplastos",
    "pagina": 2,
}


class ErroHTTP(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def testar_pagina_corrigida() -> None:
    checagens = []
    original = geracao.chat
    geracao.chat = lambda *args, **kwargs: json.dumps(QUESTAO, ensure_ascii=False)
    try:
        questao, motivo = geracao._gerar_uma(
            CONTEXTO,
            "v2",
            0.2,
            [],
            provedor="nvidia",
            trechos=[CHUNK],
            checagens=checagens,
        )
    finally:
        geracao.chat = original

    assert questao is not None
    assert questao.pagina == 1
    assert "página corrigida" in motivo
    status = {titulo: status for titulo, status, _ in checagens}
    detalhe = {titulo: detalhe for titulo, _, detalhe in checagens}
    assert status[geracao.CHECAGEM_LLM] == "ok"
    assert status[geracao.CHECAGEM_JSON] == "ok"
    assert status[geracao.CHECAGEM_ESTRUTURA] == "ok"
    assert status[geracao.CHECAGEM_EVIDENCIA] == "ok"
    assert status[geracao.CHECAGEM_PAGINA] == "corrigida"
    assert detalhe[geracao.CHECAGEM_PAGINA] == "de 2 para 1"


def testar_checagens_json_invalido() -> None:
    checagens = []
    original = geracao.chat
    geracao.chat = lambda *args, **kwargs: "resposta sem JSON"
    try:
        questao, _ = geracao._gerar_uma(
            CONTEXTO,
            "v2",
            0.2,
            [],
            provedor="nvidia",
            trechos=[CHUNK],
            checagens=checagens,
        )
    finally:
        geracao.chat = original

    assert questao is None
    status = {titulo: status for titulo, status, _ in checagens}
    assert status[geracao.CHECAGEM_LLM] == "ok"
    assert status[geracao.CHECAGEM_JSON] == "falhou"
    assert status[geracao.CHECAGEM_ESTRUTURA] == "nao_executado"
    assert status[geracao.CHECAGEM_EVIDENCIA] == "nao_executado"
    assert status[geracao.CHECAGEM_PAGINA] == "nao_executado"


def testar_checagens_evidencia() -> None:
    invalida = dict(
        QUESTAO,
        evidencia="texto que não existe no material",
    )
    checagens = []
    original = geracao.chat
    geracao.chat = lambda *args, **kwargs: json.dumps(
        invalida, ensure_ascii=False
    )
    try:
        questao, _ = geracao._gerar_uma(
            CONTEXTO,
            "v2",
            0.2,
            [],
            provedor="nvidia",
            trechos=[CHUNK],
            checagens=checagens,
        )
    finally:
        geracao.chat = original

    assert questao is None
    status = {titulo: status for titulo, status, _ in checagens}
    assert status[geracao.CHECAGEM_EVIDENCIA] == "falhou"
    assert status[geracao.CHECAGEM_PAGINA] == "nao_executado"


def testar_enunciado_sem_referencia_a_pagina() -> None:
    invalida = dict(
        QUESTAO,
        enunciado="Na página 2 do material, onde fica a clorofila que absorve a luz?",
    )
    original = geracao.chat
    geracao.chat = lambda *args, **kwargs: json.dumps(invalida, ensure_ascii=False)
    try:
        questao, motivo = geracao._gerar_uma(
            CONTEXTO,
            "v2",
            0.2,
            [],
            provedor="nvidia",
            trechos=[CHUNK],
        )
    finally:
        geracao.chat = original

    assert questao is None
    assert "pergunta direta" in motivo


def testar_checagens_em_gerar_questoes() -> None:
    def chat_fake(*args, **kwargs):
        return json.dumps(QUESTAO, ensure_ascii=False)

    original = geracao.chat
    geracao.chat = chat_fake
    try:
        res = geracao.gerar_questoes([CHUNK], 1, provedor="nvidia")
    finally:
        geracao.chat = original

    assert len(res.checagens) == 5
    assert all(c.questao == 1 and c.tentativa == 1 for c in res.checagens)
    assert res.checagens[0].titulo == geracao.CHECAGEM_LLM
    assert res.checagens[-1].status == "corrigida"


def testar_checagens_em_retry() -> None:
    respostas = iter(["sem JSON", json.dumps(QUESTAO, ensure_ascii=False)])

    def chat_fake(*args, **kwargs):
        return next(respostas)

    original = geracao.chat
    geracao.chat = chat_fake
    try:
        res = geracao.gerar_questoes([CHUNK], 1, provedor="nvidia")
    finally:
        geracao.chat = original

    assert len(res.questoes) == 1
    assert len(res.checagens) == 10
    primeira = {
        c.titulo: c.status
        for c in res.checagens
        if c.tentativa == 1
    }
    segunda = {
        c.titulo: c.status
        for c in res.checagens
        if c.tentativa == 2
    }
    assert primeira[geracao.CHECAGEM_JSON] == "falhou"
    assert primeira[geracao.CHECAGEM_EVIDENCIA] == "nao_executado"
    assert segunda[geracao.CHECAGEM_JSON] == "ok"
    assert segunda[geracao.CHECAGEM_PAGINA] == "corrigida"


def testar_terceira_tentativa_de_validacao() -> None:
    respostas = iter(["sem JSON", "ainda sem JSON", json.dumps(QUESTAO, ensure_ascii=False)])

    def chat_fake(*args, **kwargs):
        return next(respostas)

    original = geracao.chat
    geracao.chat = chat_fake
    try:
        res = geracao.gerar_questoes([CHUNK], 1, provedor="nvidia")
    finally:
        geracao.chat = original

    assert len(res.questoes) == 1
    assert any(c.tentativa == 3 and c.titulo == geracao.CHECAGEM_JSON for c in res.checagens)


def testar_conexao_nao_conta_como_questao_descartada() -> None:
    chamadas = 0

    def chat_fake(*args, **kwargs):
        nonlocal chamadas
        chamadas += 1
        if chamadas == 2:
            raise geracao.LLMConexaoError("Conexão temporariamente indisponível.")
        return json.dumps(QUESTAO, ensure_ascii=False)

    original = geracao.chat
    geracao.chat = chat_fake
    try:
        res = geracao.gerar_questoes([CHUNK], 3, provedor="nvidia")
    finally:
        geracao.chat = original

    assert len(res.questoes) == 1
    assert res.descartadas == 0
    assert "temporariamente indisponível" in res.erro
    assert chamadas == 2


def testar_modelo_degradado() -> None:
    resposta = httpx.Response(400, request=httpx.Request("POST", "https://test.invalid"))
    falha = BadRequestError(
        "Bad Request", response=resposta,
        body={"detail": "Function id 'id-interno': DEGRADED function cannot be invoked"},
    )
    with patch("src.llm.get_client") as cliente:
        criar = cliente.return_value.chat.completions.create
        criar.side_effect = falha
        resultado = geracao.gerar_questoes([CHUNK], 3, modelo="modelo-teste", provedor="nvidia")
        assert criar.call_count == 1
        assert resultado.descartadas == 0
        assert "modelo-teste" in resultado.erro and "DEGRADED" in resultado.erro
        assert "id-interno" not in resultado.erro
        assert resultado.checagens[0].detalhe == resultado.erro
        outro = BadRequestError("Bad Request", response=resposta, body={"detail": "invalid input"})
        criar.side_effect = outro
        try:
            geracao.chat([], modelo="modelo-teste", provedor="nvidia")
        except BadRequestError as erro:
            assert erro is outro
        else:
            raise AssertionError("Um erro 400 comum deve continuar sendo reportado.")


def testar_erro_fatal() -> None:
    original = geracao.chat

    def falhar(*args, **kwargs):
        raise ErroHTTP(401)

    geracao.chat = falhar
    try:
        try:
            geracao._gerar_uma(CONTEXTO, "v2", 0.2, [], provedor="nvidia")
        except RuntimeError as e:
            assert "401" in str(e)
        else:
            raise AssertionError("401 deveria ser fatal")
    finally:
        geracao.chat = original


def testar_limite_429() -> None:
    original = geracao.chat

    def falhar(*args, **kwargs):
        raise ErroHTTP(429)

    geracao.chat = falhar
    try:
        try:
            geracao._gerar_uma(CONTEXTO, "v2", 0.2, [], provedor="groq")
        except RuntimeError as e:
            assert "429" in str(e) or "Limite" in str(e)
        else:
            raise AssertionError("429 deveria parar o provedor experimental")
    finally:
        geracao.chat = original


def testar_rotulos():
    opcoes = QUESTAO["alternativas"]
    for formato in ("{}) ", "({}) ", "{}. "):
        rotuladas = [formato.format(letra) + a for letra, a in zip("ABCD", opcoes)]
        q = geracao.Questao.model_validate({**QUESTAO, "alternativas": rotuladas})
        assert q.alternativas == opcoes
        for posicao in range(4):
            final = geracao._reposicionar(q, posicao)
            assert final.alternativas[final.correta] == opcoes[QUESTAO["correta"]]
    try:
        geracao.Questao.model_validate({**QUESTAO, "alternativas": ["A) Sol", "B) sol", "C) Ar", "D) Água"]})
    except ValueError:
        pass
    else:
        raise AssertionError("Opções duplicadas aceitas")
    print("[OK] gabarito após remover rótulos e embaralhar alternativas")


def testar_questoes_livres():
    segunda = {**QUESTAO, "enunciado": "Qual organela contém a clorofila?"}
    invalida = {**QUESTAO, "enunciado": "Qual é a fonte da energia?", "evidencia": "Trecho inventado"}

    def lote(*itens):
        return json.dumps({"base": CONTEXTO, "questoes": itens})

    with patch("src.geracao.chat", return_value=lote(QUESTAO, segunda)) as modelo:
        r = geracao.gerar_questoes_livres("Clorofila", 2, modelo="teste", provedor="nvidia")
        assert modelo.call_count == 1 and len(r.questoes) == 2
        assert all(q.alternativas[q.correta] == "Cloroplasto" for q in r.questoes)
    with patch("src.geracao.chat", side_effect=[lote(QUESTAO, QUESTAO, invalida), lote(segunda)]) as modelo:
        r = geracao.gerar_questoes_livres("Clorofila", 2, modelo="teste", provedor="nvidia")
        assert modelo.call_count == 2 and not r.descartadas
        assert [q.enunciado for q in r.questoes] == [QUESTAO["enunciado"], segunda["enunciado"]]
    with patch("src.geracao.chat", side_effect=[lote(QUESTAO), geracao.LLMConexaoError("offline")]):
        r = geracao.gerar_questoes_livres("Clorofila", 2, modelo="teste", provedor="nvidia")
        assert len(r.questoes) == 1 and r.erro == "offline"
    print("[OK] geração sem PDF em lote, validação e recuperação de itens")


def testar_questoes_repetidas_e_falha_parcial():
    primeira = json.dumps(QUESTAO)
    segunda = json.dumps({**QUESTAO, "enunciado": "Qual organela contém a clorofila?"})
    consumos = [{"total_tokens": n} for n in (10, 20, 30)]
    with (
        patch("src.geracao.chat", side_effect=[primeira, primeira, segunda]),
        patch("src.geracao.ultimo_consumo", side_effect=consumos),
    ):
        r = geracao.gerar_questoes([CHUNK], 2, provedor="nvidia")
        assert len({q.enunciado for q in r.questoes}) == 2
        assert any("repetido" in linha for linha in r.logs)
        assert r.usages == consumos
    with patch("src.geracao.chat", side_effect=[primeira, ErroHTTP(429)]):
        r = geracao.gerar_questoes([CHUNK], 2, provedor="nvidia")
        assert len(r.questoes) == 1 and "429" in r.erro and not r.descartadas
    print("[OK] simulado sem duplicatas preserva questões se acabar a cota")


def main() -> None:
    testar_rotulos()
    testar_questoes_repetidas_e_falha_parcial()
    testar_questoes_livres()
    testar_pagina_corrigida()
    testar_checagens_json_invalido()
    testar_checagens_evidencia()
    testar_enunciado_sem_referencia_a_pagina()
    testar_checagens_em_gerar_questoes()
    testar_checagens_em_retry()
    testar_terceira_tentativa_de_validacao()
    testar_conexao_nao_conta_como_questao_descartada()
    testar_modelo_degradado()
    testar_erro_fatal()
    testar_limite_429()
    print("[OK] geração, página, checagens e erros fatais")


if __name__ == "__main__":
    main()
