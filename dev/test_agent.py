import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, ".")

from src.agent import (
    _pedido_de_visao_geral,
    carregar_configuracao,
    executar_acao,
    processar_mensagem,
)
from src.chunking import Chunk
from src.retrieval import Trecho
from src.schema import Questao
from src.schemas_agent import MAX_ACOES, Intencao


def testar_campos_nulos_e_invalidos():
    intencao = Intencao.model_validate(
        {
            "acao": "plano_estudo",
            "consulta": None,
            "objetivo": None,
            "quantidade": None,
            "dias": 0,
            "minutos_por_dia": 0,
        }
    )
    assert intencao.consulta == ""
    assert intencao.objetivo == ""
    assert intencao.quantidade == 5
    assert intencao.dias is None
    assert intencao.minutos_por_dia is None


def testar_identificacao_de_visao_geral():
    assert _pedido_de_visao_geral("Do que se trata esse arquivo?")
    assert _pedido_de_visao_geral("Qual é o conteúdo do PDF?")
    assert not _pedido_de_visao_geral("Como funciona o mock?")
    assert not _pedido_de_visao_geral("Explique o PDF e crie 3 questões.")
    assert not _pedido_de_visao_geral("Resuma o arquivo e crie 3 flashcards.")


def testar_visao_geral_amostra_o_documento():
    class IndiceFalso:
        def __init__(self):
            self.chunks = [
                Chunk(f"Conteúdo da página {pagina}.", [pagina], 8)
                for pagina in range(1, 21)
            ]

        def buscar(self, consulta, top_k=3):
            raise AssertionError("Visão geral não deve usar busca temática")

    indice = IndiceFalso()
    capturado = {}

    def executar_falso(intencao, trechos, *args):
        capturado["acao"] = intencao.acao
        capturado["paginas"] = [trecho.chunk.paginas[0] for trecho in trechos]
        return "Resumo do documento", []

    with patch("src.agent.executar_acao", side_effect=executar_falso):
        acao, resposta, _ = processar_mensagem(
            "Do que se trata este arquivo?",
            [],
            indice,
            "simples",
            "modelo-teste",
            "nvidia",
        )

    assert acao == "visao_geral"
    assert capturado["acao"] == "visao_geral"
    assert len(capturado["paginas"]) == 10
    assert capturado["paginas"][0] == 1
    assert capturado["paginas"][-1] == 20
    assert capturado["paginas"] == sorted(capturado["paginas"])
    assert resposta == "Resumo do documento"


def testar_configuracao_de_acoes_e_estilos():
    config = carregar_configuracao()
    assert "visao_geral" in config["acoes"]
    assert "simples" in config["estilos"]
    assert "quantidade" in config["acoes"]["flashcards"]["parametros"]


def testar_questoes_no_chat_sem_gabarito():
    chunk = Chunk("A clorofila absorve luz solar nos cloroplastos.", [3], 10)
    questao = Questao(
        enunciado="Qual é a função da clorofila na fotossíntese?",
        alternativas=[
            "Armazenar água",
            "Absorver energia luminosa",
            "Produzir sais minerais",
            "Transportar oxigênio",
        ],
        correta=1,
        justificativa="A clorofila absorve a luz solar.",
        evidencia="A clorofila absorve luz solar",
        pagina=3,
    )
    segunda = questao.model_copy(
        update={"enunciado": "Em qual organela ocorre a fotossíntese?"}
    )
    resultado = SimpleNamespace(
        questoes=[questao, segunda], descartadas=0, erro=None
    )
    with patch("src.agent.gerar_questoes", return_value=resultado):
        resposta, fontes = executar_acao(
            Intencao(acao="questoes", quantidade=2),
            [Trecho(chunk, 0.9)],
            [],
            "simples",
            "modelo-teste",
            "nvidia",
            carregar_configuracao(),
        )

    assert "**1. Qual é a função" in resposta
    assert "**2. Em qual organela" in resposta
    assert "A) Armazenar água" in resposta and "B) Absorver energia luminosa" in resposta
    assert "Resposta:" not in resposta
    assert "Justificativa:" not in resposta
    assert "evidência" not in resposta.lower()
    assert "Fonte:" not in resposta and "✅" not in resposta
    assert fontes == []


def executar_pedido(respostas, progresso=None):
    chunk = Chunk("Uma falha pode revelar um defeito.", [2], 8)
    indice = SimpleNamespace(
        chunks=[chunk], buscar=Mock(return_value=[Trecho(chunk, 0.8)])
    )
    with patch("src.agent.chat", side_effect=respostas) as chat:
        resultado = processar_mensagem(
            "Resuma o arquivo e crie 3 flashcards.", [], indice, "simples",
            "modelo-teste", "nvidia", progresso=progresso,
        )
    return resultado, chat.call_args_list, indice.buscar


def testar_pedido_composto():
    roteiro = {"acoes": [
        {"acao": "resumo"},
        {"acao": "flashcards", "consulta": "falhas", "quantidade": 3},
    ]}
    progresso = Mock()
    resultado, chamadas, buscar = executar_pedido(
        [json.dumps(roteiro), "Resumo das falhas", "Cartões sobre falhas"], progresso
    )
    acao, texto, fontes = resultado
    assert acao == "multiplas"
    assert texto.index("Resumo das falhas") < texto.index("Cartões sobre falhas")
    assert [c.args for c in progresso.call_args_list] == [(1, 2, "Resumo"), (2, 2, "Flashcards")]
    assert len(fontes) == 1 and fontes[0]["etapas"] == [1, 2]
    buscar.assert_called_once_with("falhas", top_k=1)
    prompt_cartoes = chamadas[-1].args[0]
    assert "3 flashcards" in prompt_cartoes[-1]["content"]
    assert "Resumo das falhas" in prompt_cartoes[-2]["content"]


def testar_validacao_antes_de_executar():
    for acoes in [
        [],
        [{"acao": "resumo"}] * (MAX_ACOES + 1),
        [{"acao": "resumo"}, {"acao": "nao_cadastrada"}],
        [{"acao": "questoes", "quantidade": 11}],
        [{"acao": "resumo", "dias": 1}],
        [{"acao": "plano_estudo", "minutos_por_dia": 3}],
        [{"acao": "plano_estudo", "dias": 999}],
    ]:
        with patch("src.agent.executar_acao") as executar:
            invalido = json.dumps({"acoes": acoes})
            resposta, chamadas, _ = executar_pedido([invalido, invalido])
            assert len(chamadas) == 2 and resposta[0] == "esclarecimento"
            assert "6 ações" not in resposta[1]
            executar.assert_not_called()

    resposta, chamadas, _ = executar_pedido([
        "sem JSON", '{"acoes":[{"acao":"resumo"},{"acao":"flashcards"}]}',
        "Resumo recuperado", "Cartões recuperados",
    ])
    assert resposta[0] == "multiplas" and "Resumo recuperado" in resposta[1]
    assert len(chamadas) == 4


def plano_de_teste(dia, minutos):
    return json.dumps({
        "objetivo": "Preparar prova",
        "etapas": [
            {"dia": dia, "tema": "Falhas", "duracao_minutos": duracao, "atividade": "Revisar"}
            for duracao in minutos
        ],
    })


def testar_limites_e_nova_tentativa():
    pedido = {"acao": "plano_estudo", "dias": 2, "minutos_por_dia": 15}
    for invalido, motivo in [
        (plano_de_teste(3, [15]), "prazo"),
        (plano_de_teste(1, [10, 10]), "soma 20"),
    ]:
        resultado, chamadas, _ = executar_pedido([
            json.dumps(pedido), invalido, plano_de_teste(2, [10, 5])
        ])
        assert resultado[0] == "plano_estudo" and "Dia 2" in resultado[1]
        assert len(chamadas) == 3 and motivo in chamadas[-1].args[0][-1]["content"]


def testar_falha_parcial():
    roteiro = {"acoes": [
        {"acao": "resumo"},
        {"acao": "plano_estudo", "dias": 2, "minutos_por_dia": 15},
        {"acao": "flashcards"},
    ]}
    invalido = plano_de_teste(3, [90])
    resultado, _, _ = executar_pedido([
        json.dumps(roteiro), "Primeira resposta", invalido, invalido, "Última resposta"
    ])
    texto = resultado[1]
    assert "Primeira resposta" in texto and "Última resposta" in texto
    assert "Não consegui validar o plano" in texto and "90 min" not in texto
    assert resultado[2][0]["etapas"] == [1, 3]


def main():
    testar_campos_nulos_e_invalidos()
    testar_identificacao_de_visao_geral()
    testar_visao_geral_amostra_o_documento()
    testar_configuracao_de_acoes_e_estilos()
    testar_questoes_no_chat_sem_gabarito()
    testar_pedido_composto()
    testar_validacao_antes_de_executar()
    testar_limites_e_nova_tentativa()
    testar_falha_parcial()
    print("[OK] roteamento, pedidos compostos, limites diários e falhas parciais")


if __name__ == "__main__":
    main()
