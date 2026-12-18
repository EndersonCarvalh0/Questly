import sys
from unittest.mock import patch

sys.path.insert(0, ".")

from src.agent import _pedido_de_visao_geral, carregar_configuracao, processar_mensagem
from src.chunking import Chunk
from src.schemas_agent import Intencao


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


def main():
    testar_campos_nulos_e_invalidos()
    testar_identificacao_de_visao_geral()
    testar_visao_geral_amostra_o_documento()
    testar_configuracao_de_acoes_e_estilos()
    print("[OK] roteamento, memória de intenção e visão geral do agente")


if __name__ == "__main__":
    main()
